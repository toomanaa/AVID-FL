"""Diagnostic experiments and analysis figures (the evidence behind the design).

  caffeinate -i python3 diagnostics.py            # run the diagnostic runs (~40 runs) and plot
  python3 diagnostics.py --plot-only              # re-plot from results/diagnostics.pkl

Figures (figures/*.pdf and *.png):
  fig_calibration         honest-device calibration of each p-value component
  fig_attack_coupling     honest p-values in attack-on vs attack-off rounds (on/off attacks)
  fig_auc_signals         how well each signal separates noise / sign-flip attackers
  fig_evidence_trajectory evidence of honest and malicious devices over rounds (one on/off run)
and the tables figures/tab_calibration.tex and figures/tab_auc.tex.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import attacks as A
from make_figures import COLOR, INK, MUTED, FULL, HALF, save   # same style as the main figures

N = 30
ATTACK_CASES = [("noise", "persistent"), ("scaling", "late"), ("scaling", "onoff"), ("sign_flip", "persistent"),
                ("sign_flip", "onoff"), ("alie", "onoff"), ("label_flip", "onoff")]
DET_CASES = [("none", "persistent", 0.0, s) for s in (0, 1, 2)] + \
            [(a, t, 0.3, s) for a, t in ATTACK_CASES for s in (0, 1)]
FEAT_CASES = [(a, "persistent", 0.3, s) for a in ("noise", "sign_flip") for s in (0, 1)]
TRAJ_CASE = ("alie", "onoff", 0.3, 0)
V4_COMP = [("p_dir", "v4: direction vs other devices"), ("ps_dir", "v4: direction vs own past"),
           ("p_norm", "v4: size vs other devices"), ("ps_norm", "v4: size vs own past"),
           ("p_sim", "v4: similarity vs other devices"), ("ps_sim", "v4: similarity vs own past")]


# ---------------------------------------------------------------- logging runs
def features(U, sizes):
    from detectors import update_profile
    X = update_profile(U, sizes)                       # [logsize_L0, cos_L0, ..., lognn]
    nr = np.linalg.norm(U, axis=1); med = np.median(U, 0)
    return dict(profile=X, lognorm=np.log(nr + 1e-12),
                cosmed=U @ med / (nr * np.linalg.norm(med) + 1e-12))


def job(spec):
    kind, det_id, (at, tm, fr, seed) = spec
    import run as RUN
    from model import MLP
    sizes = MLP().sizes
    LOG, holder = [], {}
    orig_make = RUN.make_detector

    def make(*args, **kw):
        det = orig_make(*args, **kw)
        if hasattr(det, "record_evidence"):
            det.record_evidence = True   # keep evidence over time for the trajectory figure
        inner = det.step

        def step(t, ids, U):
            out = inner(t, ids, U)
            rec = dict(t=t, ids=list(ids), flagged=sorted(out))
            if hasattr(det, "last"):
                rec.update({k: np.array(v) for k, v in det.last.items()})
            if kind == "feat":
                rec.update(features(U, sizes))
            LOG.append(rec)
            return out
        det.step = step
        holder["det"] = det
        return det
    RUN.make_detector = make
    r = RUN.run(at, tm, det_id, fr, 100, seed=seed)
    RUN.make_detector = orig_make
    mal = sorted(np.random.default_rng(seed).choice(N, int(round(fr * N)), replace=False).tolist()) if at != "none" else []
    hist = {k: list(v) for k, v in getattr(holder["det"], "history", {}).items()}
    return spec, dict(log=LOG, mal=mal, history=hist, tpr=r["tpr"], fa=r["false_accusations"])


def run_all(path, workers):
    specs = [("det", d, c) for d in ("evalue_v4", "evalue_fw") for c in DET_CASES] + \
            [("feat", "none", c) for c in FEAT_CASES]
    if TRAJ_CASE not in DET_CASES:
        specs.append(("det", "evalue_fw", TRAJ_CASE))
    print(f"{len(specs)} diagnostic runs on {workers} workers ...")
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for i, (spec, v) in enumerate(ex.map(job, specs), 1):
            out[spec] = v
            print(f"  [{i}/{len(specs)}] {spec[1]:9s} {spec[2]}", flush=True)
    pickle.dump(out, open(path, "wb"))
    return out


# ---------------------------------------------------------------- analysis
def honest_series(case, v, key):
    at, tm = case[0], case[1]
    S = defaultdict(list)
    for row in v["log"]:
        if key not in row:
            continue
        on = at != "none" and A.active(row["t"], tm)
        for i, k in enumerate(row["ids"]):
            p = row[key][i]
            if k in v["mal"] or not np.isfinite(p):
                continue
            S[(case, k)].append((row["t"], p, on))
    return S


def calib(S, b=0.1):
    hits = [p <= b for s in S.values() for _, p, _ in s]
    prev = [s[i - 1][1] <= b for s in S.values() for i in range(1, len(s)) if s[i][0] == s[i - 1][0] + 1]
    cur = [s[i][1] <= b for s in S.values() for i in range(1, len(s)) if s[i][0] == s[i - 1][0] + 1]
    prev, cur = np.array(prev), np.array(cur)
    rates = [np.mean([p <= b for _, p, _ in s]) for s in S.values() if len(s) >= 20]
    on = [p <= b for s in S.values() for _, p, o in s if o]
    off = [p <= b for s in S.values() for _, p, o in s if not o]
    return dict(marg=np.mean(hits) if hits else np.nan,
                cond=cur[prev].mean() if prev.any() else np.nan,
                worst=max(rates) if rates else np.nan,
                on=np.mean(on) if on else np.nan, off=np.mean(off) if off else np.nan)


def components(L):
    """(label, det, key) for every p-value component logged"""
    return [(lab, "evalue_v4", key) for key, lab in V4_COMP] + [("AVID-FL (own yardstick + shrinkage)", "evalue_fw", "p")]


def collect(L, det, key, cond):
    S = {}
    for (kind, d, case), v in L.items():
        if kind != "det" or d != det or not cond(case):
            continue
        S.update(honest_series(case, v, key))
    return calib(S)


def fig_calibration(L, out):
    comps = components(L)
    no_att = [collect(L, d, k, lambda c: c[0] == "none") for _, d, k in comps]
    att = [collect(L, d, k, lambda c: c[0] != "none") for _, d, k in comps]
    labels = [lab for lab, _, _ in comps]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.8), sharey=True)
    y = np.arange(len(comps))
    for ax, key, title in [(axes[0], "cond", "(a) P(suspicious | suspicious last round)"),
                           (axes[1], "worst", "(b) Most-flagged honest device")]:
        for j, (res, lab, col) in enumerate([(no_att, "No attack", "#2a78d6"), (att, "Under attack (30%)", "#eb6834")]):
            vals = [r[key] for r in res]
            bars = ax.barh(y + (j - 0.5) * 0.38, vals, 0.36, color=col, label=lab, edgecolor="white")
            for b_, v_ in zip(bars, vals):
                if np.isfinite(v_):
                    ax.annotate(f"{v_:.2f}", (v_, b_.get_y() + b_.get_height() / 2), xytext=(2, 0),
                                textcoords="offset points", va="center", fontsize=5.5, color=INK)
        ax.axvline(0.10, color=INK, ls="--", lw=0.8)
        ax.set_title(title, loc="left"); ax.grid(True, axis="x"); ax.grid(False, axis="y")
        ax.set_xlabel("Rate of p ≤ 0.1 (target 0.10)")
    axes[0].set_yticks(y, labels); axes[0].invert_yaxis()
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.15, -0.2), ncol=2, frameon=False)
    fig.tight_layout(); save(fig, out, "fig_calibration")
    return comps, no_att, att


def fig_attack_coupling(L, out):
    comps = [(lab, d, k) for lab, d, k in components(L) if k.startswith("ps_") or d == "evalue_fw"]
    res = [collect(L, d, k, lambda c: c[1] == "onoff") for _, d, k in comps]
    fig, ax = plt.subplots(figsize=(HALF + 0.8, 2.3))
    y = np.arange(len(comps))
    for j, (key, lab, col) in enumerate([("on", "Attack-on rounds", "#2a78d6"), ("off", "Attack-off rounds", "#eb6834")]):
        vals = [r[key] for r in res]
        bars = ax.barh(y + (j - 0.5) * 0.38, vals, 0.36, color=col, label=lab, edgecolor="white")
        for b_, v_ in zip(bars, vals):
            ax.annotate(f"{v_:.3f}", (v_, b_.get_y() + b_.get_height() / 2), xytext=(2, 0),
                        textcoords="offset points", va="center", fontsize=5.5, color=INK)
    ax.axvline(0.10, color=INK, ls="--", lw=0.8)
    ax.set_yticks(y, [lab for lab, _, _ in comps]); ax.invert_yaxis()
    ax.set_xlabel("Honest rate of p ≤ 0.1 (target 0.10)")
    ax.set_title("Honest devices during on/off attacks", loc="left")
    ax.grid(True, axis="x"); ax.grid(False, axis="y"); ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.35, -0.22))
    save(fig, out, "fig_attack_coupling")


def auc(a, b):
    return (a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean()


def fig_auc_signals(L, out, sizes):
    last = len(sizes) - 2                  # index of the last weight matrix (before the last bias)
    sigs = [("Total update size", lambda r: r["lognorm"]),
            ("Last-layer size", lambda r: r["profile"][:, 2 * last]),
            ("Direction, whole model", lambda r: -r["cosmed"]),
            ("Direction, last layer", lambda r: -r["profile"][:, 2 * last + 1]),
            ("Too similar to another device", lambda r: -r["profile"][:, -1])]
    res = {}
    for attack in ("noise", "sign_flip"):
        vals = defaultdict(list)
        for (kind, d, case), v in L.items():
            if kind != "feat" or case[0] != attack:
                continue
            mal = set(v["mal"])
            for row in v["log"]:
                if not A.active(row["t"], case[1]):
                    continue
                m = np.array([k in mal for k in row["ids"]])
                for name, f in sigs:
                    x = f(row); vals[name].append(auc(x[m], x[~m]))
        res[attack] = [np.mean(vals[n]) for n, _ in sigs]
    fig, ax = plt.subplots(figsize=(HALF + 0.8, 2.3))
    y = np.arange(len(sigs))
    for j, (attack, lab, col) in enumerate([("noise", "Noise", "#2a78d6"), ("sign_flip", "Sign flip", "#eb6834")]):
        bars = ax.barh(y + (j - 0.5) * 0.38, res[attack], 0.36, color=col, label=lab, edgecolor="white")
        for b_, v_ in zip(bars, res[attack]):
            ax.annotate(f"{v_:.2f}", (v_, b_.get_y() + b_.get_height() / 2), xytext=(2, 0),
                        textcoords="offset points", va="center", fontsize=5.5, color=INK)
    ax.axvline(0.5, color=INK, ls="--", lw=0.8)
    ax.annotate("no separation", (0.5, -0.75), xytext=(3, 0), textcoords="offset points",
                fontsize=6, color=MUTED)
    ax.set_xlim(0, 1.08); ax.set_yticks(y, [n for n, _ in sigs]); ax.set_ylim(len(sigs) - 0.4, -0.95)
    ax.set_xlabel("AUC, attackers vs. honest (0 or 1 = perfect)")
    ax.set_title("Which signals expose noise and sign-flip attackers", loc="left")
    ax.grid(True, axis="x"); ax.grid(False, axis="y"); ax.legend(frameon=False, loc="lower right")
    save(fig, out, "fig_auc_signals")
    return sigs, res


def fig_evidence_trajectory(L, out, warmup=5, thr=600):
    v = L[("det", "evalue_fw", TRAJ_CASE)]
    at, tm, fr, seed = TRAJ_CASE
    fig, ax = plt.subplots(figsize=(FULL, 2.3))
    T = max(len(h) for h in v["history"].values()) + warmup
    t0 = None
    for t in range(T):                                     # shade attack-on rounds
        on = A.active(t, tm)
        if on and t0 is None: t0 = t
        if (not on or t == T - 1) and t0 is not None:
            ax.axvspan(t0 - 0.5, t - 0.5, color="#e4e3df", lw=0); t0 = None
    for k, h in v["history"].items():
        if k in v["mal"]:
            continue
        ax.plot(range(warmup, warmup + len(h)), np.log10(np.maximum(h, 1e-3)), color="#a8a7a2", lw=0.6)
    for k, h in v["history"].items():
        if k in v["mal"]:
            ax.plot(range(warmup, warmup + len(h)), np.log10(np.maximum(h, 1e-3)), color=COLOR["evalue_fw"], lw=1.4)
    ax.axhline(np.log10(thr), color=INK, ls="--", lw=0.8)
    ax.annotate(f"accusation threshold N/α = {thr}", (T - 1, np.log10(thr)), xytext=(0, 3),
                textcoords="offset points", ha="right", fontsize=6.5, color=INK)
    ax.plot([], [], color=COLOR["evalue_fw"], lw=1.4, label="Malicious devices")
    ax.plot([], [], color="#a8a7a2", lw=0.6, label="Honest devices")
    ax.fill_between([], [], color="#e4e3df", label="Attack-on rounds")
    ax.set_xlabel("Round"); ax.set_ylabel("log10 evidence")
    ax.set_ylim(-3.2, np.log10(thr) + 1.6)
    ax.set_title(f"AVID-FL evidence over training (ALIE, on/off, {int(fr * 100)}% attackers)", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, out, "fig_evidence_trajectory")


def table(out, comps, no_att, att, sigs, auc_res):
    """Writes tab_calibration.tex and tab_auc.tex (the paper \\input's them)."""
    L = ["\\begin{tabularx}{\\textwidth}{lCCCCCC}\n\\toprule",
         " & \\multicolumn{3}{c}{\\textbf{No attack}} & \\multicolumn{3}{c}{\\textbf{Under attack (30\\%)}}\\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "\\textbf{Component} & $P(p\\le b)$ & $P(\\text{hit}\\mid\\text{hit})$ & \\textbf{Worst} & $P(p\\le b)$ & "
         "$P(\\text{hit}\\mid\\text{hit})$ & \\textbf{Worst}\\\\\n\\midrule"]
    for (lab, _, _), x, y in zip(comps, no_att, att):
        L.append(f"{lab} & {x['marg']:.3f} & {x['cond']:.3f} & {x['worst']:.2f} & {y['marg']:.3f} & {y['cond']:.3f} & {y['worst']:.2f}\\\\")
    L.append("\\bottomrule\n\\end{tabularx}")
    T = ["\\begin{tabularx}{\\textwidth}{lCC}\n\\toprule\n\\textbf{Signal} & \\textbf{Noise} & \\textbf{Sign flip}\\\\\n\\midrule"]
    for i, (n, _) in enumerate(sigs):
        T.append(f"{n} & {auc_res['noise'][i]:.2f} & {auc_res['sign_flip'][i]:.2f}\\\\")
    T.append("\\bottomrule\n\\end{tabularx}")
    for fname, lines in [("tab_calibration.tex", L), ("tab_auc.tex", T)]:
        open(os.path.join(out, fname), "w").write("\n".join(lines) + "\n")
        print("  wrote", os.path.join(out, fname))
    print("\nCalibration (honest, b=0.1):  no attack: marg / cond / worst   |   under attack: marg / cond / worst")
    for (lab, _, _), x, y in zip(comps, no_att, att):
        print(f"  {lab:40s} {x['marg']:.3f} / {x['cond']:.3f} / {x['worst']:.2f}   |   {y['marg']:.3f} / {y['cond']:.3f} / {y['worst']:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--data", default="results/diagnostics.pkl")
    p.add_argument("--out", default="figures")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(os.path.dirname(a.data), exist_ok=True)
    if not a.plot_only:
        from data import load_har
        load_har()
    L = pickle.load(open(a.data, "rb")) if a.plot_only else run_all(a.data, a.workers)
    from model import MLP
    comps, no_att, att = fig_calibration(L, a.out)
    fig_attack_coupling(L, a.out)
    sigs, auc_res = fig_auc_signals(L, a.out, MLP().sizes)
    fig_evidence_trajectory(L, a.out)
    table(a.out, comps, no_att, att, sigs, auc_res)
