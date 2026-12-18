"""Detector overhead: time per round on the server (30 devices, this paper's model size).

  python3 benchmark.py          -> prints a table and writes figures/tab_overhead.tex
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single core, like one worker of the sweep
import time
import numpy as np
from model import MLP
from run import make_detector

DETS = [("evalue_fw", "AVID-FL (strict)"), ("evalue_v4", "Shared yardstick (v4)"),
        ("rahman", "Rahman et al."), ("fldetector", "FLDetector")]


def bench(det_id, n=30, rounds=60, warm=25, seed=0):
    m = MLP(); d = int(sum(m.sizes)); rng = np.random.default_rng(seed)
    det = make_detector(det_id, n, seed, 0.3, m.sizes)
    w = m.init.copy(); times = []
    for t in range(rounds):
        U = (rng.normal(size=(n, d)) * 1e-3).astype(np.float32)
        if hasattr(det, "observe_model"):
            det.observe_model(w)
        t0 = time.perf_counter(); det.step(t, list(range(n)), U); dt = time.perf_counter() - t0
        if hasattr(det, "done"):
            det.done = False                # FLDetector stops after one detection; keep timing it
        if t >= warm: times.append(dt)
        w = w + U.mean(0)
    return 1e3 * np.median(times), 1e3 * np.percentile(times, 95)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    rows = []
    print(f"{'detector':24s} {'median ms/round':>16s} {'p95 ms/round':>13s}")
    for d, lab in DETS:
        med, p95 = bench(d)
        rows.append((lab, med, p95)); print(f"{lab:24s} {med:16.1f} {p95:13.1f}")
    L = ["\\begin{tabularx}{\\textwidth}{lCC}\n\\toprule",
         "\\textbf{Detector} & \\textbf{Median (ms/round)} & \\textbf{95th pct. (ms/round)}\\\\\n\\midrule"]
    L += [f"{lab} & {med:.1f} & {p95:.1f}\\\\" for lab, med, p95 in rows]
    L.append("\\bottomrule\n\\end{tabularx}")
    open("figures/tab_overhead.tex", "w").write("\n".join(L) + "\n")
    print("wrote figures/tab_overhead.tex")
