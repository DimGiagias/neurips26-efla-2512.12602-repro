"""Analysis of the EFLA vs DeltaNet sequential-MNIST runs.

Reads the JSON files written by mnist.py and
  1. prints a paper-vs-measured table (clean, intensity x3, x10, noise 0.2),
  2. applies the verdict rule registered in README.md / results.json to the matched-seeds runs,
  3. saves plots/figure1_top_row.png (Figure 1 top row with seed bands) and plots/gap_per_seed.png.

Usage: python analyze.py [--runs runs] [--plots plots]
"""
import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = [0, 1, 2, 3, 4]
METHODS = {"efla": "EFLA", "deltanet": "DeltaNet"}
PAPER = {  # approximate values from the claim, read from Figure 1
    "efla": {"clean": 92, "x3": 58, "x10": 45, "noise0.2": 59},
    "deltanet": {"clean": 92, "x3": 23, "x10": 20, "noise0.2": 19},
}
REPORTED_POINTS = [("clean", "ood", 1.0, "clean"), ("x3", "ood", 3.0, "intensity ×3"),
                   ("x10", "ood", 10.0, "intensity ×10"), ("noise0.2", "noise", 0.2, "noise std 0.2")]
DECISION_POINTS = [(f"x{k}", "ood", float(k), f"intensity ×{k}") for k in range(3, 11)] + \
                  [("noise0.2", "noise", 0.2, "noise std 0.2")]
MIN_GAP, SD_MULT = 15.0, 2.0  # registered rule

# Chart styling: reference palette slots 1-2 (validated light-mode pair) + recessive chrome.
COLOR = {"efla": "#257de0", "deltanet": "#f47230"}
LINE = {"efla": dict(ls="-", marker="o", ms=4), "deltanet": dict(ls="--", marker="x", ms=5)}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(run_dir, method, seed):
    return json.loads((run_dir / f"{method}_seed{seed}.json").read_text())


def acc(run, kind, param):
    t = run["tests"][kind]
    return t["acc"][t["param"].index(param)]


def smooth(points, factor=0.85):  # same exponential smoothing as upstream's smooth_curve()
    out = []
    for p in points:
        out.append(out[-1] * factor + p * (1 - factor) if out else p)
    return out


def summarize(runs_dir):
    ms = {m: {s: load(runs_dir / "matched-seeds", m, s) for s in SEEDS} for m in METHODS}
    authors = {"deltanet": load(runs_dir / "authors-seeds", "deltanet", 43),
               "efla": load(runs_dir / "authors-seeds", "efla", 44)}

    reported = {}
    for m in METHODS:
        for key, kind, p, _ in REPORTED_POINTS:
            v = [acc(ms[m][s], kind, p) for s in SEEDS]
            mu, sd = st.mean(v), st.stdev(v)
            tol = max(5.0, 2 * sd)
            reported.setdefault(m, {})[key] = {
                "paper": PAPER[m][key], "authors_seeds": acc(authors[m], kind, p),
                "per_seed": v, "mean": round(mu, 2), "sd": round(sd, 2),
                "consistent_with_paper": abs(mu - PAPER[m][key]) <= tol, "tolerance": round(tol, 2)}

    decision = {}
    for key, kind, p, _ in DECISION_POINTS:
        e = [acc(ms["efla"][s], kind, p) for s in SEEDS]
        d = [acc(ms["deltanet"][s], kind, p) for s in SEEDS]
        gaps = [a - b for a, b in zip(e, d)]
        mg, spread = st.mean(gaps), SD_MULT * max(st.stdev(e), st.stdev(d))
        decision[key] = {"efla_mean": round(st.mean(e), 2), "efla_sd": round(st.stdev(e), 2),
                         "deltanet_mean": round(st.mean(d), 2), "deltanet_sd": round(st.stdev(d), 2),
                         "gap_per_seed": [round(g, 2) for g in gaps], "mean_gap": round(mg, 2),
                         "two_max_sd": round(spread, 2), "efla_ahead_seeds": sum(g > 0 for g in gaps),
                         "gap_ge_15": mg >= MIN_GAP, "gap_gt_spread": mg > spread,
                         "passes": mg >= MIN_GAP and mg > spread}
    failed = [k for k, v in decision.items() if not v["passes"]]
    verdict = "supported" if not failed else "falsified"

    smoke = runs_dir / "smoke" / "efla_seed0.json"
    determinism = None
    if smoke.exists():
        a, b = json.loads(smoke.read_text()), ms["efla"][0]
        determinism = a["loss"] == b["loss"] and all(a["tests"][k]["acc"] == b["tests"][k]["acc"] for k in a["tests"])
    return ms, reported, decision, verdict, failed, determinism


def print_tables(reported, decision, verdict, failed, determinism):
    print("## Paper vs measured (test accuracy, %)\n")
    print("| Method | Point | Paper (≈) | authors-seeds (1 run) | matched-seeds mean ± SD (5 seeds) | per seed 0–4 | consistent |")
    print("|---|---|---|---|---|---|---|")
    for m, label in METHODS.items():
        for key, _, _, name in REPORTED_POINTS:
            r = reported[m][key]
            print(f"| {label} | {name} | {r['paper']} | {r['authors_seeds']:.1f} | {r['mean']:.1f} ± {r['sd']:.1f} | "
                  f"{' / '.join(f'{v:.1f}' for v in r['per_seed'])} | {'yes' if r['consistent_with_paper'] else 'no'} (±{r['tolerance']:.1f}) |")

    print("\n## Verdict rule on matched-seeds (gap = EFLA − DeltaNet, percentage points)\n")
    print("| Point | EFLA mean ± SD | DeltaNet mean ± SD | mean gap | 2 × max SD | EFLA ahead | gap ≥ 15 | gap > 2 × max SD | passes |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, _, _, name in DECISION_POINTS:
        d = decision[key]
        yn = lambda b: "yes" if b else "no"
        print(f"| {name} | {d['efla_mean']:.1f} ± {d['efla_sd']:.1f} | {d['deltanet_mean']:.1f} ± {d['deltanet_sd']:.1f} | "
              f"{d['mean_gap']:.1f} | {d['two_max_sd']:.1f} | {d['efla_ahead_seeds']}/5 | {yn(d['gap_ge_15'])} | "
              f"{yn(d['gap_gt_spread'])} | **{yn(d['passes'])}** |")
    print(f"\nVerdict: **{verdict}**" + (f" (failing points: {', '.join(failed)})" if failed else ""))
    if determinism is not None:
        print(f"Determinism (EFLA seed 0, smoke vs matched-seeds): {'identical' if determinism else 'DIFFERENT'}")


def style_axis(ax, xlabel, ylabel=None):
    ax.set_xlabel(xlabel, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


def plot_figure1(ms, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    panels = [("ood", "Intensity scale", axes[1], "Input intensity scaling"),
              ("noise", "Gaussian noise std", axes[2], "Additive Gaussian noise"),
              ("dropout", "Pixel drop probability", axes[3], "Pixel dropout")]
    paper_x = {"ood": {"clean": 1.0, "x3": 3.0, "x10": 10.0}, "noise": {"clean": 0.0, "noise0.2": 0.2}}

    ax = axes[0]
    for m, label in METHODS.items():
        curves = np.array([smooth(ms[m][s]["loss"]) for s in SEEDS])
        x = np.arange(1, curves.shape[1] + 1)
        mu, sd = curves.mean(0), curves.std(0, ddof=1)
        ax.fill_between(x, mu - sd, mu + sd, color=COLOR[m], alpha=0.18, lw=0)
        ax.plot(x, mu, color=COLOR[m], lw=2, ls=LINE[m]["ls"], label=f"{label} (mean ± SD, 5 seeds)")
    ax.set_title("Training loss (smoothed)", color=INK, fontsize=11, loc="left")
    style_axis(ax, "Training step", "Cross-entropy loss")

    for kind, xlabel, ax, title in panels:
        for m, label in METHODS.items():
            params = ms[m][0]["tests"][kind]["param"]
            accs = np.array([ms[m][s]["tests"][kind]["acc"] for s in SEEDS])
            mu, sd = accs.mean(0), accs.std(0, ddof=1)
            for row in accs:  # individual seeds, faint
                ax.plot(params, row, color=COLOR[m], lw=0.7, alpha=0.3, ls=LINE[m]["ls"])
            ax.fill_between(params, mu - sd, mu + sd, color=COLOR[m], alpha=0.18, lw=0)
            ax.plot(params, mu, color=COLOR[m], lw=2, **LINE[m])
            for key, px in paper_x.get(kind, {}).items():
                ax.plot(px, PAPER[m][key], ls="none", marker="D", ms=8, mfc="white", mec=COLOR[m], mew=2, zorder=5)
            if kind == "ood":  # direct labels at the right end (relief for the low-contrast orange)
                ax.annotate(label, (params[-1], mu[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK)
        ax.set_ylim(0, 100)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        style_axis(ax, xlabel, "Test accuracy (%)" if kind == "ood" else None)
    axes[1].set_xlim(0.7, 11.3)

    handles = [plt.Line2D([], [], color=COLOR[m], lw=2, **LINE[m], label=f"{METHODS[m]}: mean ± SD over seeds 0–4 (thin lines: single seeds)")
               for m in METHODS]
    handles.append(plt.Line2D([], [], ls="none", marker="D", ms=7, mfc="white", mec=INK2, mew=1.5,
                              label="Paper, Figure 1 (approximate values from the claim)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_gaps(decision, out_path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    names = [name.replace("intensity ", "").replace("noise std ", "noise ") for _, _, _, name in DECISION_POINTS]
    x = np.arange(len(DECISION_POINTS))
    for i, (key, *_rest) in enumerate(DECISION_POINTS):
        d = decision[key]
        ax.scatter(np.full(5, i) + np.linspace(-0.12, 0.12, 5), d["gap_per_seed"], s=22, color=INK2, zorder=3,
                   label="single seed" if i == 0 else None)
        ax.plot([i - 0.25, i + 0.25], [d["mean_gap"]] * 2, color=INK, lw=2.5, zorder=4,
                label="mean over seeds 0–4" if i == 0 else None)
    ax.axhline(MIN_GAP, color=COLOR["efla"], lw=1.5, ls="--", label="15-point threshold")
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(x, names)
    ax.set_title("EFLA − DeltaNet accuracy gap per matched seed (percentage points)", color=INK, fontsize=11,
                 loc="left", pad=22)
    style_axis(ax, "Decision point")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, labelcolor=INK)
    ymin, ymax = ax.get_ylim()
    ymin -= 0.08 * (ymax - ymin)  # room for the pass/fail row
    ax.set_ylim(ymin, ymax)
    for i, (key, *_rest) in enumerate(DECISION_POINTS):
        ax.annotate("pass" if decision[key]["passes"] else "fail", (i, ymin), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--plots", default="plots")
    args = ap.parse_args()
    runs_dir, plots_dir = Path(args.runs), Path(args.plots)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ms, reported, decision, verdict, failed, determinism = summarize(runs_dir)
    print_tables(reported, decision, verdict, failed, determinism)
    plot_figure1(ms, plots_dir / "figure1_top_row.png")
    plot_gaps(decision, plots_dir / "gap_per_seed.png")
    print(f"\nSaved {plots_dir / 'figure1_top_row.png'} and {plots_dir / 'gap_per_seed.png'}")
