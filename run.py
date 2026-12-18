"""One FL run: 30 HAR clients, a fraction of them malicious, one detector.

  python3 run.py --attack sign_flip --timing persistent --detector evalue
  python3 run.py --synthetic ...      (no download; same shape as HAR, for testing)
"""
import argparse, json, os, time
import numpy as np
import attacks as A
from data import load_har, load_synthetic, make_clients
from detectors import EValueDetector, EValueDetectorV4, NoBettingDetector, PerRoundRobust, RahmanDetector, NoDefense, FLDetector
from model import MLP

DETECTORS = {"evalue": EValueDetector, "evalue_fw": EValueDetector, "rahman": RahmanDetector,
             "evalue_v4": EValueDetectorV4, "nobet": NoBettingDetector, "perround": PerRoundRobust, "fldetector": FLDetector, "none": NoDefense}


def make_detector(name, n_clients, seed, max_frac=0.3, layer_sizes=None):
    if name == "evalue":
        return EValueDetector(seed=seed, max_frac=max_frac, n_total=n_clients, layer_sizes=layer_sizes)
    if name == "evalue_v4":
        return EValueDetectorV4(familywise_n=n_clients, seed=seed, max_frac=max_frac, n_total=n_clients)
    if name == "evalue_fw":
        d = EValueDetector(familywise_n=n_clients, seed=seed, max_frac=max_frac, n_total=n_clients,
                           layer_sizes=layer_sizes)
        d.name = "E-value, family-wise"
        return d
    if name == "nobet":
        return NoBettingDetector(familywise_n=n_clients, seed=seed, max_frac=max_frac, n_total=n_clients,
                                 layer_sizes=layer_sizes)
    if name == "fldetector":
        return FLDetector(seed=seed)
    return DETECTORS[name]()


def run(attack="sign_flip", timing="persistent", detector="evalue", frac=0.2, rounds=100,
        epochs=1, lr=0.05, seed=0, pretrain=20, max_frac=0.3, synthetic=False, data_root="./data", verbose=False, _data={}):
    key = ("syn" if synthetic else "har")
    if key not in _data:
        _data[key] = load_synthetic() if synthetic else load_har(data_root)
    clients, (Xt, yt) = make_clients(*_data[key], seed=0)
    N = len(clients)
    rng = np.random.default_rng(seed)
    mal = set(rng.choice(N, int(round(frac * N)), replace=False).tolist()) if attack != "none" else set()
    model = MLP(d_in=Xt.shape[1], seed=seed)
    w = model.init.copy()
    # Federation starts from a pre-trained model (honest, unmonitored rounds). It is
    # identical for every attack and detector with the same seed, so it is cached.
    cache = os.path.join("cache", f"pretrain_{key}_s{seed}_r{pretrain}_e{epochs}_lr{lr}.npy")
    if pretrain and os.path.exists(cache):
        w = np.load(cache)
    else:
        for t in range(pretrain):
            U = [model.train(w, X, y, epochs, lr=lr, rng=np.random.default_rng([seed, 10**6 + t, k])) - w
                 for k, (X, y) in enumerate(clients)]
            nk = np.array([len(y) for _, y in clients], float)
            w = w + (nk[:, None] * np.stack(U)).sum(0) / nk.sum()
        if pretrain:
            os.makedirs("cache", exist_ok=True)
            tmp = f"{cache}.{os.getpid()}.tmp.npy"
            np.save(tmp, w)
            os.replace(tmp, cache)
    det = make_detector(detector, N, seed, max_frac, model.sizes)
    quarantined, accused_at = set(), {}
    acc_curve, mal_in_agg = [], 0
    t0 = time.time()
    for t in range(rounds):
        ids = [k for k in range(N) if k not in quarantined]
        U, nk = [], []
        for k in ids:
            X, y = clients[k]
            if k in mal and attack == "label_flip" and A.active(t, timing):
                y = 5 - y
            U.append(model.train(w, X, y, epochs, lr=lr, rng=np.random.default_rng([seed, t, k])) - w)
            nk.append(len(y))
        U, nk = np.stack(U), np.array(nk, float)
        act = [i for i, k in enumerate(ids) if k in mal and A.active(t, timing)]
        if act and attack not in ("label_flip", "none"):
            U[act] = A.apply(attack, U[act], rng)
        if hasattr(det, "observe_model"):
            det.observe_model(w)
        flagged = det.step(t, ids, U)
        for k in flagged:
            quarantined.add(k); accused_at.setdefault(k, t)
        keep = [i for i, k in enumerate(ids) if k not in flagged]
        mal_in_agg += sum(1 for i in keep if i in act)
        if keep:
            w = w + (nk[keep, None] * U[keep]).sum(0) / nk[keep].sum()
        acc_curve.append(model.accuracy(w, Xt, yt))
        if verbose and (t % 10 == 0 or t == rounds - 1):
            print(f"t={t:3d} acc={acc_curve[-1]:.3f} quarantined={sorted(quarantined)}")
    honest = set(range(N)) - mal
    start = {"persistent": 5, "onoff": 5, "late": 40}.get(timing, 0)
    tp = [k for k in mal if k in accused_at]
    # An attacker accused before its attack starts was still honest at that time: it is counted
    # as an early accusation, not as a detection, and is left out of the delay.
    tp_post = [k for k in tp if accused_at[k] >= start]
    delays = [accused_at[k] - start for k in tp_post]
    return dict(attack=attack, timing=timing, detector=getattr(det, "name", detector), seed=seed,
                n_mal=len(mal), tpr=len(tp_post) / max(len(mal), 1), tpr_any=len(tp) / max(len(mal), 1),
                false_accusations=sum(1 for k in honest if k in accused_at),
                fpr=sum(1 for k in honest if k in accused_at) / len(honest),
                early_accusations=sum(1 for k in tp if accused_at[k] < start),
                delay=float(np.mean(delays)) if delays else None,
                final_acc=float(np.mean(acc_curve[-5:])), mal_updates_aggregated=mal_in_agg,
                acc_curve=acc_curve, seconds=time.time() - t0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--attack", default="sign_flip", choices=A.ATTACKS + ["none"])
    p.add_argument("--timing", default="persistent", choices=A.TIMINGS)
    p.add_argument("--detector", default="evalue", choices=list(DETECTORS))
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain", type=int, default=20)
    p.add_argument("--max-frac", type=float, default=0.3)
    p.add_argument("--synthetic", action="store_true")
    a = p.parse_args()
    r = run(a.attack, a.timing, a.detector, a.frac, a.rounds, seed=a.seed, synthetic=a.synthetic, pretrain=a.pretrain, max_frac=a.max_frac, verbose=True)
    r.pop("acc_curve")
    print(json.dumps(r, indent=1))
