"""AVID-FL SDN controller app (os-ken, OpenFlow 1.3): closed-loop, graduated response.

Base forwarding: every switch gets a table-miss rule -> NORMAL (MAC learning in OVS).
Actions requested by the FL server (lines appended to <log_dir>/actions.jsonl):
  ratelimit: OpenFlow meter (drop band, RATE_KBPS) on all traffic from the device's MAC
  isolate:   drop rule (priority 1000) on all traffic from the device's MAC
  restore:   remove the rate-limit rule and meter
Each action is confirmed with an OpenFlow barrier on every switch; the audit log
(<log_dir>/audit.jsonl) records request, read, sent and installed times.
Every second, flow statistics of the AVID-FL rules are logged (<log_dir>/stats.jsonl),
which shows how many packets a quarantined device still tried to send.
"""
import json, os, time
from os_ken.base import app_manager
from os_ken.controller import ofp_event
from os_ken.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, DEAD_DISPATCHER, set_ev_cls
from os_ken.lib import hub
from os_ken.ofproto import ofproto_v1_3

RATE_KBPS = int(os.environ.get("AVID_RATE_KBPS", "1000"))
POLL_S = 0.005
COOKIE_RL, COOKIE_ISO, MASK = 0xA0000000, 0xB0000000, 0xF0000000


class AvidController(app_manager.OSKenApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_dir = os.environ.get("AVID_LOG_DIR", ".")
        self.actions_path = os.path.join(self.log_dir, "actions.jsonl")
        self.audit = open(os.path.join(self.log_dir, "audit.jsonl"), "a", buffering=1)
        self.stats = open(os.path.join(self.log_dir, "stats.jsonl"), "a", buffering=1)
        self.dps, self.pending, self.offset = {}, {}, 0
        hub.spawn(self._poll_actions)
        hub.spawn(self._poll_stats)

    # ------------------------------------------------------------ switches
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def features(self, ev):
        dp = ev.msg.datapath; p = dp.ofproto_parser; o = dp.ofproto
        self.dps[dp.id] = dp
        dp.send_msg(p.OFPFlowMod(datapath=dp, priority=0, match=p.OFPMatch(),
                                 instructions=[p.OFPInstructionActions(o.OFPIT_APPLY_ACTIONS,
                                                                       [p.OFPActionOutput(o.OFPP_NORMAL)])]))
        self.logger.info("switch %s connected", dp.id)
        with open(os.path.join(self.log_dir, "switches.txt"), "a") as f:
            f.write(f"{dp.id}\n")

    @set_ev_cls(ofp_event.EventOFPStateChange, DEAD_DISPATCHER)
    def gone(self, ev):
        self.dps.pop(ev.datapath.id, None)

    # ------------------------------------------------------------ actions
    def _poll_actions(self):
        while True:
            hub.sleep(POLL_S)
            if not os.path.exists(self.actions_path):
                continue
            with open(self.actions_path) as f:
                f.seek(self.offset)
                lines = f.readlines()
                self.offset = f.tell()
            for line in lines:
                if line.strip():
                    self._apply(json.loads(line), time.time())

    def _apply(self, req, t_read):
        mac, dev, kind = req["mac"], int(req["device"]), req["action"]
        meter_id = 1 + dev
        rec = dict(req, t_read=t_read, dpids=sorted(self.dps), acks={})
        for dpid, dp in self.dps.items():
            p = dp.ofproto_parser; o = dp.ofproto
            match = p.OFPMatch(eth_src=mac)
            if kind == "ratelimit":
                dp.send_msg(p.OFPMeterMod(datapath=dp, command=o.OFPMC_ADD, flags=o.OFPMF_KBPS | o.OFPMF_BURST,
                                          meter_id=meter_id,
                                          bands=[p.OFPMeterBandDrop(rate=RATE_KBPS, burst_size=max(RATE_KBPS // 10, 1))]))
                dp.send_msg(p.OFPFlowMod(datapath=dp, priority=900, cookie=COOKIE_RL | dev, match=match,
                                         instructions=[p.OFPInstructionMeter(meter_id),
                                                       p.OFPInstructionActions(o.OFPIT_APPLY_ACTIONS,
                                                                               [p.OFPActionOutput(o.OFPP_NORMAL)])]))
            elif kind == "isolate":
                dp.send_msg(p.OFPFlowMod(datapath=dp, priority=1000, cookie=COOKIE_ISO | dev, match=match,
                                         instructions=[]))
                self._delete_ratelimit(dp, dev, meter_id)
            elif kind == "restore":
                self._delete_ratelimit(dp, dev, meter_id)
            barrier = p.OFPBarrierRequest(dp)
            dp.set_xid(barrier)
            self.pending[(dpid, barrier.xid)] = rec
            dp.send_msg(barrier)
        rec["t_sent"] = time.time()
        if not self.dps:
            rec["t_installed"] = None
            self.audit.write(json.dumps(rec) + "\n")

    def _delete_ratelimit(self, dp, dev, meter_id):
        p = dp.ofproto_parser; o = dp.ofproto
        dp.send_msg(p.OFPFlowMod(datapath=dp, command=o.OFPFC_DELETE, cookie=COOKIE_RL | dev,
                                 cookie_mask=0xFFFFFFFFFFFFFFFF, out_port=o.OFPP_ANY, out_group=o.OFPG_ANY,
                                 table_id=o.OFPTT_ALL, match=p.OFPMatch()))
        dp.send_msg(p.OFPMeterMod(datapath=dp, command=o.OFPMC_DELETE, flags=0, meter_id=meter_id, bands=[]))

    @set_ev_cls(ofp_event.EventOFPBarrierReply, MAIN_DISPATCHER)
    def barrier(self, ev):
        rec = self.pending.pop((ev.msg.datapath.id, ev.msg.xid), None)
        if rec is None:
            return
        rec["acks"][str(ev.msg.datapath.id)] = time.time()
        if len(rec["acks"]) == len(rec["dpids"]):
            rec["t_installed"] = max(rec["acks"].values())
            self.audit.write(json.dumps(rec) + "\n")

    @set_ev_cls(ofp_event.EventOFPErrorMsg, MAIN_DISPATCHER)
    def error(self, ev):
        m = ev.msg
        self.logger.warning("OpenFlow error from %s: type=%s code=%s", m.datapath.id, m.type, m.code)
        with open(os.path.join(self.log_dir, "of_errors.txt"), "a") as f:
            f.write(f"{time.time()} dp={m.datapath.id} type={m.type} code={m.code}\n")

    # ------------------------------------------------------------ statistics
    def _poll_stats(self):
        while True:
            hub.sleep(1.0)
            for dp in list(self.dps.values()):
                p = dp.ofproto_parser; o = dp.ofproto
                dp.send_msg(p.OFPFlowStatsRequest(dp, 0, o.OFPTT_ALL, o.OFPP_ANY, o.OFPG_ANY,
                                                  0x80000000, 0x80000000, p.OFPMatch()))

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats(self, ev):
        t = time.time()
        for s in ev.msg.body:
            kind = {COOKIE_RL: "ratelimit", COOKIE_ISO: "isolate"}.get(s.cookie & MASK)
            if kind:
                self.stats.write(json.dumps(dict(t=t, dpid=ev.msg.datapath.id, kind=kind,
                                                 device=s.cookie & 0xFFFF, packets=s.packet_count,
                                                 bytes=s.byte_count)) + "\n")
