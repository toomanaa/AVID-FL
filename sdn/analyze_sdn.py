"""Tables and figures from the SDN experiments (results/sdn/*/).

  python3 sdn/analyze_sdn.py [--runs results/sdn] [--out figures]

Writes figures/tab_sdn.tex, figures/fig_sdn_latency.pdf, figures/fig_sdn_upload.pdf,
figures/fig_sdn_timeline.pdf (+ .png) and prints a summary.
"""
import argparse, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from make_figures import INK, MUTED, FULL, HALF, save          # same style as the other figures

ACT_COL = {"ratelimit": "#eda100", "restore": "#1baf7a", "isolate": "#e34948"}
NAMES = {"none": "No attack", "alie_onoff": "ALIE on/off", "scaling_onoff": "Scaling on/off",
         "label_flip_onoff": "Label flip on/off", "noise": "Noise", "sign_flip": "Sign flip", "scaling": "Scaling"}


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def load_run(d):
    r = dict(dir=d, name=os.path.basename(d).rsplit("_s", 1)[0], summary=json.load(open(os.path.join(d, "summary.json"))),
             audit=jl(os.path.join(d, "audit.jsonl")), stats=jl(os.path.join(d, "stats.jsonl")),
             rounds=jl(os.path.join(d, "rounds.jsonl")))
    hb = os.path.join(d, "heartbeats.json")
    r["hb"] = {int(k): v for k, v in json.load(open(hb)).items()} if os.path.exists(hb) else {}
    return r


def metrics(r):
    m = dict(lat_total=[], lat_read=[], lat_install=[], leak=[], cut=[], dropped=[], up_norm=[], up_lim=[],
             net_lim=[], net_free=[])
    for a in r["audit"]:
        if a.get("t_installed"):
            m["lat_total"].append(1e3 * (a["t_installed"] - a["t_request"]))
            m["lat_read"].append(1e3 * (a["t_read"] - a["t_request"]))
            m["lat_install"].append(1e3 * (a["t_installed"] - a["t_read"]))
        if a["action"] == "isolate" and a.get("t_installed"):
            k, ti = a["device"], a["t_installed"]
            hb = np.array(r["hb"].get(k, []))
            m["leak"].append(int((hb > ti + 0.05).sum()))          # heartbeats received after the rule (50 ms in flight)
            m["cut"].append(1e3 * (hb[hb <= ti + 0.05].max() - a["t_request"]) if (hb <= ti + 0.05).any() else np.nan)
            pk = [s["packets"] for s in r["stats"] if s["kind"] == "isolate" and s["device"] == k]
            m["dropped"].append(max(pk) if pk else 0)
    prev = set()
    for row in r["rounds"]:
        for k, s in row["upload_s"].items():
            (m["up_lim"] if int(k) in prev else m["up_norm"]).append(s)
        (m["net_lim"] if prev else m["net_free"]).append(row["network_s"])
        prev = set(row["limited"])
    return m


def table(runs, out):
    L = ["\\begin{tabularx}{\\textwidth}{lCCCCCCC}\n\\toprule",
         "\\textbf{Scenario} & \\textbf{TPR} & \\textbf{Honest isolated} & \\textbf{Honest rate-limited} & "
         "\\textbf{Actions (RL/RS/ISO)} & \\textbf{Install latency (ms)} & \\textbf{Leaked packets} & \\textbf{Acc.}\\\\\n\\midrule"]
    by = {}
    for r in runs: by.setdefault(r["name"], []).append(r)
    for name, rs in by.items():
        S = [r["summary"] for r in rs]; M = [metrics(r) for r in rs]
        lat = [x for m in M for x in m["lat_total"]]; leak = [x for m in M for x in m["leak"]]
        c = {k: sum(s["counts"][k] for s in S) for k in ("ratelimit", "restore", "isolate")}
        tpr = "--" if S[0]["attack"] == "none" else f"{100 * np.mean([s['tpr'] for s in S]):.0f}\\%"
        L.append(f"{NAMES.get(name, name)} & {tpr} & {sum(s['false_accusations'] for s in S)} & "
                 f"{sum(s['honest_ratelimited'] for s in S)} & {c['ratelimit']}/{c['restore']}/{c['isolate']} & "
                 f"{np.median(lat) if lat else float('nan'):.1f} & {sum(leak)} & {np.mean([s['final_acc'] for s in S]):.3f}\\\\")
    L.append("\\bottomrule\n\\end{tabularx}")
    open(os.path.join(out, "tab_sdn.tex"), "w").write("\n".join(L) + "\n")
    print("  wrote", os.path.join(out, "tab_sdn.tex"))


def fig_latency(runs, out):
    data = {k: [] for k in ACT_COL}
    for r in runs:
        for a in r["audit"]:
            if a.get("t_installed"):
                data[a["action"]].append(1e3 * (a["t_installed"] - a["t_request"]))
    keys = [k for k in ACT_COL if data[k]]
    fig, ax = plt.subplots(figsize=(HALF, 2.2))
    bp = ax.boxplot([data[k] for k in keys], widths=0.5, patch_artist=True, showfliers=True,
                    medianprops=dict(color=INK), flierprops=dict(markersize=3, markeredgecolor=MUTED))
    for b, k in zip(bp["boxes"], keys):
        b.set_facecolor(ACT_COL[k]); b.set_edgecolor(MUTED)
    ax.set_xticks(range(1, len(keys) + 1), [f"{k}\n(n={len(data[k])})" for k in keys])
    ax.set_ylabel("Request → rule installed (ms)")
    ax.set_title("Controller reaction time", loc="left")
    save(fig, out, "fig_sdn_latency")


def fig_upload(runs, out):
    norm = [x for r in runs for x in metrics(r)["up_norm"]]
    lim = [x for r in runs for x in metrics(r)["up_lim"]]
    if not lim:
        print("  (no rate-limited uploads: fig_sdn_upload skipped)"); return
    fig, ax = plt.subplots(figsize=(HALF, 2.2))
    bp = ax.boxplot([norm, lim], widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
    for b, c in zip(bp["boxes"], ["#2a78d6", ACT_COL["ratelimit"]]):
        b.set_facecolor(c); b.set_edgecolor(MUTED)
    ax.set_yscale("log")
    ax.set_xticks([1, 2], [f"Normal\n(n={len(norm)})", f"Rate-limited\n(n={len(lim)})"])
    ax.set_ylabel("Model upload time (s, log)")
    ax.set_title("Rate limiting enforced in the data plane", loc="left")
    save(fig, out, "fig_sdn_upload")


def fig_timeline(runs, out, prefer="alie_onoff"):
    cand = [r for r in runs if r["name"] == prefer] or [r for r in runs if r["summary"]["attack"] != "none"]
    if not cand:
        return
    r = cand[0]; mal = set(r["summary"]["malicious"])
    t0 = r["rounds"][0]["t_round"]
    fig, axes = plt.subplots(2, 1, figsize=(FULL, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax = axes[0]
    ev = {}
    for row in r["rounds"]:
        for k, e in row["evidence"].items():
            ev.setdefault(int(k), []).append((row["t_round"] - t0, e))
    for k, s in ev.items():
        x, y = zip(*s)
        ax.plot(x, np.log10(np.maximum(y, 1e-3)), color="#2a78d6" if k in mal else "#a8a7a2", lw=1.2 if k in mal else 0.5)
    for lvl, lab in [(20, "rate-limit level 1/α"), (600, "isolation level N/α")]:
        ax.axhline(np.log10(lvl), color=INK, ls="--", lw=0.7)
        ax.annotate(lab, (0, np.log10(lvl)), xytext=(2, 2), textcoords="offset points", fontsize=6, color=INK)
    for a in r["audit"]:
        if a.get("t_installed"):
            ax.axvline(a["t_installed"] - t0, color=ACT_COL[a["action"]], lw=0.8, alpha=0.8)
    for k, c in ACT_COL.items():
        ax.plot([], [], color=c, lw=1, label=f"{k} installed")
    ax.plot([], [], color="#2a78d6", lw=1.2, label="malicious device"); ax.plot([], [], color="#a8a7a2", lw=0.5, label="honest device")
    ax.set_ylabel("log10 evidence"); ax.set_ylim(-3.2, 4)
    fig.suptitle(f"Closed loop in the SDN emulation ({NAMES.get(r['name'], r['name'])}, 30% attackers)",
                 x=0.01, ha="left", y=0.995, fontsize=9)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 0.95))
    ax = axes[1]                                       # heartbeats per second from isolated devices
    iso = [a for a in r["audit"] if a["action"] == "isolate" and a.get("t_installed")]
    T = r["rounds"][-1]["t_round"] - t0 + 5
    bins = np.arange(0, T + 1, 1.0)
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
    for a, c in zip(iso[:4], cols):
        hb = np.array(r["hb"].get(a["device"], [])) - t0
        h, _ = np.histogram(hb, bins)
        ax.step(bins[:-1], h, where="post", lw=1, color=c, label=f"device {a['device']}")
        ax.axvline(a["t_installed"] - t0, color=c, lw=0.8, ls=":")
    ax.set_ylabel("Heartbeats/s\nreceived"); ax.set_xlabel("Time since start of monitoring (s)")
    if iso: ax.legend(frameon=False, fontsize=6, ncol=4, loc="center right")
    ax.annotate("dotted: isolation rule installed", (0, 0), xytext=(2, 2), textcoords="offset points",
                fontsize=6, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, out, "fig_sdn_timeline")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="results/sdn")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [load_run(os.path.dirname(f)) for f in sorted(glob.glob(os.path.join(a.runs, "*", "summary.json")))]
    if not runs:
        raise SystemExit("no finished runs in " + a.runs)
    print(f"{len(runs)} SDN runs")
    for r in runs:
        m, s = metrics(r), r["summary"]
        print(f"  {os.path.basename(r['dir']):22s} TPR {s['tpr']:.2f}  honest isolated {s['false_accusations']}  "
              f"honest rate-limited {s['honest_ratelimited']}  actions {s['counts']}  "
              f"latency median {np.median(m['lat_total']) if m['lat_total'] else float('nan'):.1f} ms "
              f"(read {np.median(m['lat_read']) if m['lat_read'] else float('nan'):.1f}, install {np.median(m['lat_install']) if m['lat_install'] else float('nan'):.1f})  "
              f"leaked {sum(m['leak'])}  dropped at switch {sum(m['dropped'])}  "
              f"upload normal {np.median(m['up_norm']) if m['up_norm'] else float('nan'):.2f}s / limited {np.median(m['up_lim']) if m['up_lim'] else float('nan'):.2f}s  "
              f"acc {s['final_acc']:.3f}")
    table(runs, a.out)
    fig_latency(runs, a.out)
    fig_upload(runs, a.out)
    fig_timeline(runs, a.out)
