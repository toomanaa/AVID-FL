"""Emulated SD-IoT network for AVID-FL (run with sudo on Linux, e.g. a Raspberry Pi).

  sudo python3 sdn/topo.py --osken-python ~/sdnenv/bin/python3 --scenario alie_onoff
  sudo python3 sdn/topo.py --osken-python ~/sdnenv/bin/python3 --scenario paper --seeds 3

Topology: 30 IoT devices on 3 edge switches (10 each), a core switch, and the FL server,
all Open vSwitch (OpenFlow 1.3) controlled by the AVID-FL controller (os-ken).
Device links: --bw Mbit/s and --delay; uplinks and server link: 100 Mbit/s.
Results: results/sdn/<scenario>_s<seed>/ (summary.json, rounds.jsonl, audit.jsonl,
stats.jsonl, actions.jsonl, heartbeats.json). Analyse with: python3 sdn/analyze_sdn.py
"""
import argparse, json, os, shutil, socket, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENARIOS = {
    "none":            ("none", "persistent", 0.0),
    "alie_onoff":      ("alie", "onoff", 0.3),
    "scaling_onoff":   ("scaling", "onoff", 0.3),
    "label_flip_onoff": ("label_flip", "onoff", 0.3),
    "noise":           ("noise", "persistent", 0.3),
    "sign_flip":       ("sign_flip", "persistent", 0.3),
    "scaling":         ("scaling", "persistent", 0.3),
}
PAPER = ["none", "alie_onoff", "scaling_onoff", "label_flip_onoff", "noise", "sign_flip"]
N, PER_EDGE = 30, 10


def kernel_ovs_available():
    if os.path.exists("/sys/module/openvswitch"):
        return True
    return subprocess.run(["modprobe", "openvswitch"], capture_output=True).returncode == 0


def wait_port(port, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close(); return True
        except OSError:
            time.sleep(0.3)
    return False


def run_one(args, name, attack, timing, frac, seed):
    from mininet.net import Mininet
    from mininet.node import RemoteController, OVSSwitch
    from mininet.link import TCLink
    from mininet.clean import cleanup
    log = os.path.abspath(os.path.join(ROOT, args.out, f"{name}_s{seed}"))
    if os.path.exists(log):
        if os.path.exists(os.path.join(log, "summary.json")) and not args.force:
            print(f"== {name} seed {seed}: already done ({log}), skipping (use --force to redo)"); return
        shutil.rmtree(log)
    os.makedirs(log)
    cleanup()
    env = dict(os.environ, AVID_RATE_KBPS=str(args.rate_kbps))
    ctl = subprocess.Popen([args.osken_python, os.path.join(HERE, "launcher.py"), "--log-dir", log, "--port", str(args.port)],
                           stdout=open(os.path.join(log, "controller.out"), "w"), stderr=subprocess.STDOUT, env=env)
    if not wait_port(args.port):
        ctl.terminate(); raise SystemExit("controller did not start; see " + os.path.join(log, "controller.out"))
    dp = args.datapath if args.datapath != "auto" else ("kernel" if kernel_ovs_available() else "user")
    print(f"== {name} seed {seed}: attack={attack} timing={timing} frac={frac}  (OVS datapath: {dp})", flush=True)

    net = Mininet(switch=lambda n, **k: OVSSwitch(n, datapath=dp, protocols="OpenFlow13", **k),
                  controller=lambda n: RemoteController(n, ip="127.0.0.1", port=args.port),
                  link=TCLink, autoSetMacs=False, waitConnected=False)
    net.addController("c0")
    core = net.addSwitch("s1", dpid="%016x" % 1)
    srv = net.addHost("srv", ip="10.0.0.100/24", mac="00:00:00:00:00:64")
    net.addLink(srv, core, bw=100)
    devices = []
    for e in range(N // PER_EDGE):
        edge = net.addSwitch(f"s{e + 2}", dpid="%016x" % (e + 2))
        net.addLink(edge, core, bw=100)
        for j in range(PER_EDGE):
            k = e * PER_EDGE + j
            h = net.addHost(f"d{k + 1}", ip=f"10.0.0.{k + 1}/24", mac=f"00:00:00:00:00:{k + 1:02x}")
            net.addLink(h, edge, bw=args.bw, delay=args.delay)
            devices.append(h)
    net.start()
    t0 = time.time()
    while time.time() - t0 < 30:                       # wait until every switch is connected
        if os.path.exists(os.path.join(log, "switches.txt")) and \
                len(open(os.path.join(log, "switches.txt")).read().split()) >= 1 + N // PER_EDGE:
            break
        time.sleep(0.5)
    for h in net.hosts:                                # needed by the userspace datapath, harmless otherwise
        for i in h.intfList():
            h.cmd(f"ethtool -K {i} tx off rx off >/dev/null 2>&1")
    print(srv.cmd("ping -c 1 -W 2 10.0.0.1 | grep -o '[0-9]* received'").strip(), "(connectivity check)", flush=True)

    agents = [h.popen([sys.executable, os.path.join(HERE, "device_agent.py"), "--id", str(k)],
                      stdout=subprocess.DEVNULL, stderr=open(os.path.join(log, f"agent{k}.err"), "w"))
              for k, h in enumerate(devices)]
    out = open(os.path.join(log, "server.out"), "w")
    server = srv.popen([args.python, os.path.join(HERE, "fl_server.py"), "--attack", attack, "--timing", timing,
                        "--frac", str(frac), "--seed", str(seed), "--rounds", str(args.rounds),
                        "--deadline", str(args.deadline), "--log-dir", log], stdout=out, stderr=subprocess.STDOUT)
    t0 = time.time()
    while server.poll() is None:
        time.sleep(2)
        if time.time() - t0 > args.timeout:
            print("timeout, stopping", flush=True); server.terminate(); break
    for a in agents:
        a.terminate()
    time.sleep(1.5)                                    # last flow statistics
    net.stop(); ctl.terminate(); cleanup()
    for k in range(N):                                 # remove empty agent error files
        f = os.path.join(log, f"agent{k}.err")
        if os.path.exists(f) and os.path.getsize(f) == 0: os.remove(f)
    s = os.path.join(log, "summary.json")
    if os.path.exists(s):
        r = json.load(open(s))
        print(f"   done in {time.time() - t0:.0f}s: TPR {r['tpr']:.2f}, false accusations {r['false_accusations']}, "
              f"honest rate-limited {r['honest_ratelimited']}, actions {r['counts']}, acc {r['final_acc']:.3f}", flush=True)
    else:
        print("   no summary: see", os.path.join(log, "server.out"), flush=True)


if __name__ == "__main__":
    if os.geteuid() != 0:
        raise SystemExit("run with sudo (Mininet needs root)")
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="alie_onoff", help="one of %s, or 'paper' (all of %s)" % (list(SCENARIOS), PAPER))
    p.add_argument("--seeds", type=int, default=1); p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--osken-python", default=sys.executable, help="python of the venv where os-ken is installed")
    p.add_argument("--python", default=sys.executable, help="python with numpy for the FL server")
    p.add_argument("--datapath", default="auto", choices=["auto", "kernel", "user"])
    p.add_argument("--bw", type=float, default=20.0, help="device link Mbit/s")
    p.add_argument("--delay", default="2ms")
    p.add_argument("--rate-kbps", type=int, default=1000, help="rate limit for suspicious devices")
    p.add_argument("--deadline", type=float, default=20.0)
    p.add_argument("--port", type=int, default=6653)
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--out", default="results/sdn")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    names = PAPER if a.scenario == "paper" else [a.scenario]
    for seed in range(a.seed_offset, a.seed_offset + a.seeds):
        for name in names:
            run_one(a, name, *SCENARIOS[name], seed)
