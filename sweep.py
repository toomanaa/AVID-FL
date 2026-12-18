"""Run the experiment grid in parallel -> results/results.jsonl + summary table.

  caffeinate -i python3 sweep.py              # full grid (Mac: keeps it awake)
  python3 sweep.py --quick                    # small grid, a few minutes
  python3 sweep.py --detectors evalue_fw,fldetector --attacks sign_flip --fracs 0.3
  python3 sweep.py --table                    # only print the table of saved results
  python3 sweep.py --seed-offset 5 --out results/validation.jsonl   # fresh seeds 5..9

It is safe to stop (Ctrl+C) and start again: runs already saved are skipped.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")       # one thread per worker: much faster in parallel
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import attacks as A

ALL_DETS = ["evalue_fw", "evalue", "evalue_v4", "nobet", "rahman", "fldetector", "perround", "none"]
OUT = "results/results.jsonl"


def key(r):
    return (r["attack"], r["timing"], float(r["frac"]), r["det_id"], int(r["seed"]))


def job(cfg):
    from run import run
    r = run(cfg["attack"], cfg["timing"], cfg["det_id"], cfg["frac"], cfg["rounds"],
            seed=cfg["seed"], synthetic=cfg["synthetic"])
    r.update(frac=cfg["frac"], det_id=cfg["det_id"], rounds=cfg["rounds"])
    return r


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def table(res):
    rows = {}
    for r in res:
        rows.setdefault((r["attack"], r["timing"], r["frac"], r["detector"]), []).append(r)
    print(f"\n{'attack':10s} {'timing':10s} {'frac':>4s} {'detector':26s} {'runs':>4s} {'TPR':>5s} "
          f"{'falseAcc':>8s} {'anyFA':>6s} {'delay':>6s} {'acc':>6s}")
    for (a, t, f, d), rs in sorted(rows.items()):
        dl = [r["delay"] for r in rs if r["delay"] is not None]
        print(f"{a:10s} {t:10s} {f:4.1f} {d:26s} {len(rs):4d} {np.mean([r['tpr'] for r in rs]):5.2f} "
              f"{np.mean([r['false_accusations'] for r in rs]):8.2f} "
              f"{np.mean([r['false_accusations'] > 0 for r in rs]):6.2f} "
              f"{(np.mean(dl) if dl else float('nan')):6.1f} {np.mean([r['final_acc'] for r in rs]):6.3f}")
    print("\nTPR = share of attackers caught; falseAcc = honest devices wrongly accused (mean per run);"
          "\nanyFA = share of runs with at least one false accusation; delay = rounds to catch; acc = final accuracy.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--table", action="store_true", help="only print the table of saved results")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-offset", type=int, default=0, help="e.g. 5 -> seeds 5..9 (fresh validation seeds)")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--attacks", default=",".join(A.ATTACKS))
    p.add_argument("--timings", default=",".join(A.TIMINGS))
    p.add_argument("--fracs", default="0.2,0.3")
    p.add_argument("--detectors", default=",".join(ALL_DETS))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.table:
        table(load(a.out)); raise SystemExit
    attacks, timings = a.attacks.split(","), a.timings.split(",")
    fracs, dets, seeds = [float(x) for x in a.fracs.split(",")], a.detectors.split(","), range(a.seed_offset, a.seed_offset + a.seeds)
    if a.quick:
        attacks, timings, fracs, seeds = ["sign_flip", "alie"], ["persistent"], [0.2], range(1)
    if not a.synthetic:
        from data import load_har
        load_har()                                   # download / cache once before the workers start
    grid = [dict(attack="none", timing="persistent", frac=0.0, det_id=d, seed=s) for d in dets if d != "none" for s in seeds]
    grid += [dict(attack=at, timing=tm, frac=f, det_id=d, seed=s)
             for at in attacks for tm in timings for f in fracs for d in dets for s in seeds]
    for g in grid:
        g.update(rounds=a.rounds, synthetic=a.synthetic)
    done = {key(r) for r in load(a.out) if r.get("rounds") == a.rounds}
    todo = [g for g in grid if key(g) not in done]
    # the same seed shares a cached pre-training: run seed 0 first, then the rest
    todo.sort(key=lambda g: (g["seed"], g["det_id"] == "fldetector"))
    print(f"{len(grid)} runs in the grid, {len(grid) - len(todo)} already saved, {len(todo)} to run "
          f"on {a.workers} workers")
    t0, n = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        futs = {ex.submit(job, g): g for g in todo}
        for fu in as_completed(futs):
            r = fu.result()
            f.write(json.dumps(r) + "\n"); f.flush()
            n += 1
            eta = (time.time() - t0) / n * (len(todo) - n)
            print(f"[{n}/{len(todo)}] {r['attack']:10s} {r['timing']:10s} {r['frac']:.1f} {r['det_id']:10s} "
                  f"seed {r['seed']}: TPR {r['tpr']:.2f} falseAcc {r['false_accusations']}  "
                  f"(ETA {eta / 60:.0f} min)", flush=True)
    table([r for r in load(a.out) if r.get("rounds") == a.rounds])
