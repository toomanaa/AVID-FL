"""FL server with AVID-FL in the loop of an SDN controller (runs on the 'srv' host).

Each round: (1) local updates are computed by the same simulation as run.py (local
training is simulated here so that all 30 devices fit on one Raspberry Pi and attacks
such as colluding ALIE can be reproduced); (2) every non-isolated device receives its
update and uploads it back over the emulated SDN network, and the server aggregates only
what actually arrived by the deadline; (3) AVID-FL scores the received updates; (4) the
server asks the controller for a graduated response:
    evidence >= 1/alpha  (20)   -> rate-limit (soft, reversible)
    evidence <  1/alpha         -> restore, if rate-limited
    evidence >= N/alpha  (600)  -> isolate (permanent)
Requests are appended to <log-dir>/actions.jsonl, which the controller reads.
"""
import argparse, json, os, socket, struct, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import attacks as A
from data import load_har, make_clients
from model import MLP
from run import make_detector

STOP = 0xFFFFFFFF


def mac_of(k):
    return f"00:00:00:00:00:{k + 1:02x}"


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


class Network:
    """TCP connections to the device agents plus a UDP heartbeat listener."""

    def __init__(self, n, port, hb_port, wait_s=120):
        self.socks, self.hb = {}, {k: [] for k in range(n)}
        self.srv = socket.socket(); self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("", port)); self.srv.listen(64)
        self.lock = threading.Lock()
        threading.Thread(target=self._accept, daemon=True).start()
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(("", hb_port))
        threading.Thread(target=self._hb, args=(u,), daemon=True).start()
        t0 = time.time()
        while len(self.socks) < n and time.time() - t0 < wait_s:
            time.sleep(0.2)
        print(f"{len(self.socks)}/{n} devices connected", flush=True)

    def _accept(self):
        while True:
            c, _ = self.srv.accept()
            try:
                c.settimeout(5); k = struct.unpack("!I", recv_exact(c, 4))[0]; c.settimeout(None)
                with self.lock:
                    old = self.socks.get(k)
                    self.socks[k] = c
                if old: old.close()
            except (OSError, ConnectionError):
                c.close()

    def _hb(self, u):
        while True:
            data, _ = u.recvfrom(64)
            if len(data) >= 16:
                k, seq, ts = struct.unpack("!IId", data[:16])
                if k in self.hb:
                    self.hb[k].append(time.time())

    def exchange(self, k, rnd, payload, deadline):
        """send the update to device k and wait for its upload; returns (bytes|None, seconds)"""
        t0 = time.time()
        with self.lock:
            s = self.socks.get(k)
        if s is None:
            return None, None
        try:
            s.settimeout(max(deadline - time.time(), 0.01))
            s.sendall(struct.pack("!II", rnd, len(payload)) + payload)
            r, n = struct.unpack("!II", recv_exact(s, 8))
            data = recv_exact(s, n)
            return (data if r == rnd else None), time.time() - t0
        except (OSError, ConnectionError):
            with self.lock:
                if self.socks.get(k) is s:
                    self.socks.pop(k, None)
            try: s.close()
            except OSError: pass
            return None, None

    def drop(self, k):
        with self.lock:
            s = self.socks.pop(k, None)
        if s:
            s.close()

    def stop_all(self):
        with self.lock:
            socks = list(self.socks.values())
        for s in socks:
            try:
                s.settimeout(1); s.sendall(struct.pack("!II", STOP, 0))
            except OSError:
                pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attack", default="alie"); p.add_argument("--timing", default="onoff")
    p.add_argument("--frac", type=float, default=0.3); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=100); p.add_argument("--pretrain", type=int, default=20)
    p.add_argument("--deadline", type=float, default=20.0, help="seconds per round")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--port", type=int, default=5000); p.add_argument("--hb-port", type=int, default=5001)
    p.add_argument("--log-dir", required=True)
    a = p.parse_args()
    os.chdir(os.path.dirname(HERE))                      # repo root (data/, cache/)
    os.makedirs(a.log_dir, exist_ok=True)
    act_f = open(os.path.join(a.log_dir, "actions.jsonl"), "a", buffering=1)
    rnd_f = open(os.path.join(a.log_dir, "rounds.jsonl"), "w", buffering=1)

    # --------------------------------------------------------- FL set-up (as run.py)
    clients, (Xt, yt) = make_clients(*load_har(), seed=0)
    N = len(clients)
    rng = np.random.default_rng(a.seed)
    mal = set(rng.choice(N, int(round(a.frac * N)), replace=False).tolist()) if a.attack != "none" else set()
    model = MLP(d_in=Xt.shape[1], seed=a.seed)
    w = model.init.copy()
    cache = os.path.join("cache", f"pretrain_har_s{a.seed}_r{a.pretrain}_e1_lr0.05.npy")
    if a.pretrain and os.path.exists(cache):
        w = np.load(cache)
    else:
        for t in range(a.pretrain):
            U = [model.train(w, X, y, 1, lr=0.05, rng=np.random.default_rng([a.seed, 10**6 + t, k])) - w
                 for k, (X, y) in enumerate(clients)]
            nk = np.array([len(y) for _, y in clients], float)
            w = w + (nk[:, None] * np.stack(U)).sum(0) / nk.sum()
    det = make_detector("evalue_fw", N, a.seed, 0.3, model.sizes)
    SOFT, HARD = 1.0 / a.alpha, det.thr

    net = Network(N, a.port, a.hb_port)
    isolated, limited, accused_at = set(), set(), {}
    counts = dict(ratelimit=0, restore=0, isolate=0)
    soft_flagged = set()

    def request(k, action, ev, t):
        act_f.write(json.dumps(dict(device=k, mac=mac_of(k), action=action, evidence=float(ev), round=t,
                                    malicious=k in mal, t_request=time.time())) + "\n")
        counts[action] += 1

    t_start = time.time()
    for t in range(a.rounds):
        t_round = time.time()
        ids = [k for k in range(N) if k not in isolated]
        U = {}
        for k in ids:
            X, y = clients[k]
            if k in mal and a.attack == "label_flip" and A.active(t, a.timing):
                y = 5 - y
            U[k] = (model.train(w, X, y, 1, lr=0.05, rng=np.random.default_rng([a.seed, t, k])) - w).astype(np.float32)
        act = [k for k in ids if k in mal and A.active(t, a.timing)]
        if act and a.attack not in ("label_flip", "none"):
            M = A.apply(a.attack, np.stack([U[k] for k in act]), rng)
            for k, u in zip(act, M): U[k] = u.astype(np.float32)
        t_comp = time.time()
        # ---- network phase: real transfers over the SDN data plane
        deadline = time.time() + a.deadline
        with ThreadPoolExecutor(len(ids)) as ex:
            res = dict(zip(ids, ex.map(lambda k: net.exchange(k, t, U[k].tobytes(), deadline), ids)))
        got = [k for k in ids if res[k][0] is not None]
        up_time = {k: res[k][1] for k in got}
        R = np.stack([np.frombuffer(res[k][0], dtype=np.float32) for k in got]) if got else None
        t_net = time.time()
        # ---- AVID-FL + graduated response
        flagged = det.step(t, got, R) if got else set()
        actions = []
        for k in got:
            ev = det.evidence(k)
            if k in flagged or ev >= HARD:
                if k not in isolated:
                    isolated.add(k); accused_at.setdefault(k, t); limited.discard(k)
                    request(k, "isolate", ev, t); actions.append((k, "isolate")); net.drop(k)
            elif ev >= SOFT and k not in limited:
                limited.add(k); soft_flagged.add(k); request(k, "ratelimit", ev, t); actions.append((k, "ratelimit"))
            elif ev < SOFT and k in limited:
                limited.discard(k); request(k, "restore", ev, t); actions.append((k, "restore"))
        keep = [i for i, k in enumerate(got) if k not in flagged]
        if keep:
            nk = np.array([len(clients[got[i]][1]) for i in keep], float)
            w = w + (nk[:, None] * R[keep]).sum(0) / nk.sum()
        acc = model.accuracy(w, Xt, yt)
        rnd_f.write(json.dumps(dict(round=t, t_round=t_round, compute_s=t_comp - t_round, network_s=t_net - t_comp,
                                    delivered=got, missing=[k for k in ids if k not in got], upload_s=up_time,
                                    limited=sorted(limited), isolated=sorted(isolated), actions=actions,
                                    evidence={k: float(det.evidence(k)) for k in got}, acc=acc)) + "\n")
        if t % 10 == 0 or t == a.rounds - 1:
            print(f"round {t:3d} acc {acc:.3f} net {t_net - t_comp:5.2f}s limited {sorted(limited)} isolated {sorted(isolated)}",
                  flush=True)
    time.sleep(3.0)                                        # let late heartbeats arrive
    net.stop_all()
    honest = set(range(N)) - mal
    start = {"persistent": 5, "onoff": 5, "late": 40}.get(a.timing, 0)
    summary = dict(attack=a.attack, timing=a.timing, frac=a.frac, seed=a.seed, rounds=a.rounds, malicious=sorted(mal),
                   tpr=len(mal & set(accused_at)) / max(len(mal), 1),
                   false_accusations=len(honest & set(accused_at)),
                   honest_ratelimited=len(honest & soft_flagged), malicious_ratelimited=len(mal & soft_flagged),
                   honest_still_limited=len(honest & limited), counts=counts, final_acc=acc,
                   accused_at={str(k): v for k, v in accused_at.items()}, wall_s=time.time() - t_start)
    json.dump(summary, open(os.path.join(a.log_dir, "summary.json"), "w"), indent=1)
    json.dump({str(k): v for k, v in net.hb.items()}, open(os.path.join(a.log_dir, "heartbeats.json"), "w"))
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "accused_at"}), flush=True)


if __name__ == "__main__":
    main()
