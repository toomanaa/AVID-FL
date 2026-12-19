"""Figures and LaTeX tables for the paper, from a results file written by sweep.py.

  python3 make_figures.py                                   # uses results/v6_validation.jsonl
  python3 make_figures.py --results results/other.jsonl --out figures

Writes figures/*.pdf (for Overleaf) and figures/*.png (to look at), plus the tables
figures/tab_main.tex, tab_timing.tex, tab_attack.tex (the paper includes them), and prints a summary.
Upload the whole figures/ folder to the Overleaf project.
"""
import argparse, json, math, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- style
# Fixed colour per method (validated categorical palette, light mode); the same
# method has the same colour in every figure.
METHODS = [  # (det_id, label, colour)
    ("evalue_fw", "AVID-FL (strict)", "#2a78d6"),
    ("rahman", "Rahman et al.", "#eb6834"),
    ("fldetector", "FLDetector", "#1baf7a"),
    ("evalue_v4", "Shared yardstick (v4)", "#eda100"),
    ("evalue", "AVID-FL (per-device)", "#e87ba4"),
    ("nobet", "No betting", "#8a5a2b"),
    ("perround", "Simple per-round rule", "#008300"),
    ("none", "No defence", "#6250d6"),
]
LABEL = {d: l for d, l, _ in METHODS}
COLOR = {d: c for d, _, c in METHODS}
ATTACKS = [("label_flip", "Label flip"), ("sign_flip", "Sign flip"), ("scaling", "Scaling"),
           ("noise", "Noise"), ("alie", "ALIE")]
TIMINGS = [("persistent", "Persistent"), ("late", "Late"), ("onoff", "On/off")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
FULL, HALF = 7.0, 3.4          # figure widths in inches (full and half page width)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("  wrote", os.path.join(out, name + ".pdf"))


# ---------------------------------------------------------------- data helpers
def load(path):
    R = [json.loads(l) for l in open(path) if l.strip()]
    for r in R:
        # Results written before run.py separated early accusations: an attacker accused before its
        # attack started is not counted as identified. The delay of such a run mixes early and later
        # accusations and cannot be separated, so it is left out.
        if "tpr_any" not in r:
            r["tpr_any"] = r["tpr"]
            e = r.get("early_accusations", 0)
            r["tpr"] = (round(r["tpr"] * r["n_mal"]) - e) / max(r["n_mal"], 1) if r["n_mal"] else 0.0
            if e > 0:
                r["delay"] = None
    return R


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


class Data:
    def __init__(self, R):
        self.R = R
        self.dets = [d for d, _, _ in METHODS if any(r["det_id"] == d for r in R)]

    def sel(self, det=None, attack=None, timing=None, frac=None, attacked=None):
        out = []
        for r in self.R:
            if det is not None and r["det_id"] != det: continue
            if attack is not None and r["attack"] != attack: continue
            if timing is not None and r["timing"] != timing: continue
            if frac is not None and abs(r["frac"] - frac) > 1e-9: continue
            if attacked is True and r["attack"] == "none": continue
            if attacked is False and r["attack"] != "none": continue
            out.append(r)
        return out

    @staticmethod
    def mean(rs, key):
        return float(np.mean([r[key] for r in rs])) if rs else math.nan

    @staticmethod
    def any_fa(rs):
        k = sum(r["false_accusations"] > 0 for r in rs)
        return k, len(rs)

    @staticmethod
    def honest_fpr(rs):
        hon = sum(30 - r["n_mal"] for r in rs)
        return sum(r["false_accusations"] for r in rs) / hon if hon else math.nan

    @staticmethod
    def delays(rs):
        return [r["delay"] for r in rs if r["delay"] is not None and r["tpr"] > 0]


def label_bars(ax, bars, fmt="{:.0%}", min_h=0.0, rotation=0):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h) and h >= min_h:
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=5.5, color=INK,
                        rotation=rotation)


def grouped_bars(ax, groups, dets, value, ylabel, fmt="{:.0%}", ylim=(0, 1.08), rotation=0):
    """groups: list of (key, label); value(det, key) -> number"""
    n = len(dets); w = 0.8 / n; x = np.arange(len(groups))
    for i, d in enumerate(dets):
        vals = [value(d, g) for g, _ in groups]
        bars = ax.bar(x - 0.4 + w * (i + 0.5), vals, w * 0.92, color=COLOR[d], label=LABEL[d],
                      edgecolor="white", linewidth=0.6)
        label_bars(ax, bars, fmt, rotation=rotation)
    ax.set_xticks(x, [l for _, l in groups])
    ax.set_ylabel(ylabel)
    if ylim: ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0) if "%" in fmt else
                                 matplotlib.ticker.FormatStrFormatter("%.2f"))


# ---------------------------------------------------------------- figures
def fig_false_accusations(D, out):
    dets = [d for d in D.dets if d != "none"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.4))
    # (a) share of attack runs with >= 1 false accusation, Wilson 95% CI, target alpha
    ax = axes[0]
    vals, lo, hi = [], [], []
    for d in dets:
        k, n = D.any_fa(D.sel(det=d, attacked=True)); vals.append(k / n)
        a, b = wilson(k, n); lo.append(k / n - a); hi.append(b - k / n)
    x = np.arange(len(dets))
    bars = ax.bar(x, vals, 0.65, color=[COLOR[d] for d in dets], edgecolor="white", linewidth=0.6)
    ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax.axhline(0.05, color=INK, ls="--", lw=0.8)
    for xi, v, h in zip(x, vals, hi):            # value above the upper confidence bound
        ax.annotate(f"{v:.0%}", (xi, v + h), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(x, [LABEL[d] for d in dets], rotation=30, ha="right")
    ax.set_ylim(0, 1.1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Share of attack runs")
    ax.annotate("α=5%", (0.36, 0.05), xytext=(0, 1.5), textcoords="offset points",
                ha="left", va="bottom", fontsize=5.5, color=INK)
    ax.set_title("(a) Runs with ≥1 false accusation", loc="left")
    # (b) share of honest devices wrongly accused (log scale)
    ax = axes[1]
    vals = [max(D.honest_fpr(D.sel(det=d, attacked=True)), 1e-4) for d in dets]
    bars = ax.bar(x, vals, 0.65, color=[COLOR[d] for d in dets], edgecolor="white", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.1%}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=5.5, color=INK)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.set_xticks(x, [LABEL[d] for d in dets], rotation=30, ha="right")
    ax.set_ylabel("Share of honest devices (log)")
    ax.set_title("(b) Honest devices wrongly accused", loc="left")
    fig.tight_layout(); save(fig, out, "fig_false_accusations")


def fig_tpr_by(D, out, by, groups, name, title):
    dets = [d for d in ["evalue_fw", "rahman", "fldetector", "evalue_v4", "evalue"] if d in D.dets]
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    grouped_bars(ax, groups, dets, lambda d, g: D.mean(D.sel(det=d, attacked=True, **{by: g}), "tpr"),
                 "Attackers identified")
    ax.set_title(title, loc="left")
    ax.legend(ncol=len(dets), loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    save(fig, out, name)


def fig_accuracy_by_attack(D, out):
    dets = [d for d in ["evalue_fw", "rahman", "fldetector", "evalue_v4", "evalue", "none"] if d in D.dets]
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    grouped_bars(ax, ATTACKS, dets, lambda d, g: D.mean(D.sel(det=d, attack=g), "final_acc"),
                 "Accuracy (mean, last 5 rounds)", fmt="{:.2f}", ylim=(0, 1.12), rotation=90)
    ax.set_title("Model accuracy by attack (all timings and fractions)", loc="left")
    ax.legend(ncol=len(dets), loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    save(fig, out, "fig_accuracy_by_attack")


def fig_tradeoff(D, out):
    dets = [d for d in D.dets if d != "none"]
    markers = {"evalue_fw": "o", "evalue": "s", "evalue_v4": "D", "nobet": "X", "rahman": "^", "fldetector": "v", "perround": "P"}
    fig, ax = plt.subplots(figsize=(HALF, 2.6))
    for d in dets:
        rs = D.sel(det=d, attacked=True)
        x, y = max(D.mean(rs, "false_accusations"), 0.01), D.mean(rs, "tpr")
        ax.scatter(x, y, s=42, marker=markers.get(d, "o"), color=COLOR[d], edgecolor="white",
                   linewidth=1.5, zorder=3)
        off, ha = {"rahman": ((0, -11), "center"), "evalue_v4": ((0, -11), "center"),
                   "fldetector": ((0, 6), "center"), "perround": ((0, 6), "center")}.get(d, ((5, -3), "left"))
        text = "Simple\nper-round rule" if d == "perround" else LABEL[d]
        ax.annotate(text, (x, y), xytext=off, textcoords="offset points", fontsize=6.5, color=INK, ha=ha,
                    multialignment="center")
    ax.set_xscale("log"); ax.set_xlim(0.03, 80); ax.set_ylim(0, 1.05)
    ax.grid(True, axis="both")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("False accusations per run (log)"); ax.set_ylabel("Attackers identified")
    ax.set_title("Detection vs. false accusations", loc="left")
    save(fig, out, "fig_tradeoff")


def fig_delay(D, out):
    dets = [d for d in ["evalue_fw", "evalue", "evalue_v4", "nobet", "rahman", "fldetector"] if d in D.dets]
    data = [D.delays(D.sel(det=d, attacked=True)) for d in dets]
    fig, ax = plt.subplots(figsize=(HALF, 2.4))
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1))
    for patch, d in zip(bp["boxes"], dets):
        patch.set_facecolor(COLOR[d]); patch.set_edgecolor(MUTED); patch.set_alpha(0.9)
    ax.set_xticks(range(1, len(dets) + 1), [LABEL[d] for d in dets], rotation=30, ha="right")
    ax.set_ylabel("Rounds from attack start to accusation")
    ax.set_title("Detection delay (caught attackers)", loc="left")
    save(fig, out, "fig_delay")


def fig_heatmap(D, out, det="evalue_fw"):
    cols = [(t, f) for t, _ in TIMINGS for f in (0.2, 0.3)]
    M = np.array([[D.mean(D.sel(det=det, attack=a, timing=t, frac=f), "tpr") for t, f in cols] for a, _ in ATTACKS])
    fig, ax = plt.subplots(figsize=(HALF + 1.0, 2.3))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.6 else INK)
    short = {"persistent": "Persist.", "late": "Late", "onoff": "On/off"}
    ax.set_xticks(range(len(cols)), [f"{short[t]}\n{int(f * 100)}%" for t, f in cols])
    ax.set_yticks(range(len(ATTACKS)), [l for _, l in ATTACKS])
    ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, format=matplotlib.ticker.PercentFormatter(1.0))
    cb.outline.set_visible(False)
    ax.set_title(f"{LABEL[det]}: attackers identified", loc="left")
    save(fig, out, "fig_heatmap_avid")


def fig_fa_by_seed(D, out, det="evalue_fw"):
    seeds = sorted({r["seed"] for r in D.R})
    k = [sum(r["false_accusations"] > 0 for r in D.sel(det=det) if r["seed"] == s) for s in seeds]
    n = [len([r for r in D.sel(det=det) if r["seed"] == s]) for s in seeds]
    fig, ax = plt.subplots(figsize=(HALF, 2.0))
    bars = ax.bar([str(s) for s in seeds], k, 0.6, color=COLOR[det], edgecolor="white")
    for b, ki, ni in zip(bars, k, n):
        ax.annotate(f"{ki}/{ni}", (b.get_x() + b.get_width() / 2, ki), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.set_xlabel("Seed"); ax.set_ylabel("Runs with ≥1 false accusation")
    ax.set_title(f"{LABEL[det]}: false accusations by seed", loc="left")
    save(fig, out, "fig_fa_by_seed")


# ---------------------------------------------------------------- tables
def pct(x): return "--" if not np.isfinite(x) else f"{100 * x:.0f}\\%"


def tables(D, out):
    """Writes tab_main.tex, tab_timing.tex, tab_attack.tex (the paper \\input's them)."""
    L = ["\\begin{tabularx}{\\textwidth}{lCCCCCCCC}\n\\toprule",
         " & \\multicolumn{2}{c}{\\textbf{No attack}} & \\multicolumn{6}{c}{\\textbf{Attack runs}}\\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-9}",
         "\\textbf{Method} & \\textbf{FA/run} & \\textbf{Runs w/ FA} & \\textbf{TPR} & \\textbf{Early/run} & \\textbf{FA/run} & "
         "\\textbf{Runs w/ FA (95\\% CI)} & \\textbf{Delay} & \\textbf{Acc.}\\\\\n\\midrule"]
    for d in D.dets:
        n0 = D.sel(det=d, attacked=False); ra = D.sel(det=d, attacked=True)
        k0, m0 = D.any_fa(n0); k, m = D.any_fa(ra); lo, hi = wilson(k, m)
        dl = D.delays(ra)
        nat = f"{D.mean(n0, 'false_accusations'):.2f} & {k0}/{m0}" if n0 else "-- & --"
        L.append(f"{LABEL[d]} & {nat} & {pct(D.mean(ra, 'tpr'))} & {D.mean(ra, 'early_accusations'):.2f} & {D.mean(ra, 'false_accusations'):.2f} & "
                 f"{pct(k / m)} ({pct(lo)}--{pct(hi)}) & {f'{np.mean(dl):.1f}' if dl else '--'} & "
                 f"{D.mean(ra, 'final_acc'):.3f}\\\\")
    L.append("\\bottomrule\n\\end{tabularx}")
    files = {"tab_main.tex": L}
    for by, groups, fname in [("timing", TIMINGS, "tab_timing.tex"), ("attack", ATTACKS, "tab_attack.tex")]:
        T = ["\\begin{tabularx}{\\textwidth}{l" + "C" * len(groups) + "}\n\\toprule",
             "\\textbf{Method} & " + " & ".join(f"\\textbf{{{l}}}" for _, l in groups) + "\\\\\n\\midrule"]
        for d in D.dets:
            if d == "none": continue
            T.append(LABEL[d] + " & " + " & ".join(pct(D.mean(D.sel(det=d, attacked=True, **{by: g}), "tpr"))
                                                   for g, _ in groups) + "\\\\")
        T.append("\\bottomrule\n\\end{tabularx}")
        files[fname] = T
    for fname, lines in files.items():
        open(os.path.join(out, fname), "w").write("\n".join(lines) + "\n")
        print("  wrote", os.path.join(out, fname))


def summary(D):
    print("\nSummary (attack runs):")
    for d in D.dets:
        ra = D.sel(det=d, attacked=True); k, m = D.any_fa(ra); lo, hi = wilson(k, m)
        print(f"  {LABEL[d]:24s} TPR {D.mean(ra, 'tpr'):5.1%} (incl. early {D.mean(ra, 'tpr_any'):5.1%}, early/run {D.mean(ra, 'early_accusations'):.2f})  FA/run {D.mean(ra, 'false_accusations'):5.2f}  "
              f"runs with FA {k}/{m} = {k / m:5.1%} (95% CI {lo:.0%}-{hi:.0%})  honest FPR {D.honest_fpr(ra):5.1%}  "
              f"acc {D.mean(ra, 'final_acc'):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/v6_validation.jsonl")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = Data(load(a.results))
    print(f"{len(D.R)} runs, detectors: {', '.join(LABEL[d] for d in D.dets)}")
    fig_false_accusations(D, a.out)
    fig_tpr_by(D, a.out, "timing", TIMINGS, "fig_tpr_by_timing", "Attackers identified by attack timing")
    fig_tpr_by(D, a.out, "attack", ATTACKS, "fig_tpr_by_attack", "Attackers identified by attack type")
    fig_accuracy_by_attack(D, a.out)
    fig_tradeoff(D, a.out)
    fig_delay(D, a.out)
    fig_heatmap(D, a.out)
    fig_fa_by_seed(D, a.out)
    tables(D, a.out)
    summary(D)
