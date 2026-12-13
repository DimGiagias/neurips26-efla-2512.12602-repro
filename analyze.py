"""Analysis of the EFLA vs DeltaNet sequential-MNIST runs.

Reads the JSON files written by mnist.py and prints markdown tables:
  1. paper vs measured (clean, intensity x3, x10, noise 0.2),
  2. the verdict rule registered in README.md / results.json, applied to matched-seeds (seeds 0-4),
  3. sensitivity: the same data under other readings of the official criterion (does not change the verdict),
  4. the post-hoc extension registered in README.md: seeds 5-9 alone, seeds 0-9 pooled, and same-seed pairs at
     the authors' seeds 43 and 44 (does not change the verdict),
  5. the swapped-keys ablation, seeds 0-2 (does not change the verdict),
  6. if <runs>/quick-check exists (written by `run.sh quick`), its comparison with <runs>/authors-seeds.
Then writes "measured" and "verdict" into the results file and saves three plots:
figure1_top_row.png, gap_per_seed.png and ablation_keys.png.

Usage: python analyze.py [--runs runs] [--plots plots] [--results results.json]
If the results file does not exist yet, the repository's results.json is used as the template.
"""
import argparse
import json
import math
import re
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = [0, 1, 2, 3, 4]            # matched-seeds: decides the verdict
POSTHOC_SEEDS = [5, 6, 7, 8, 9]    # matched-seeds-posthoc: post hoc, does not change the verdict
ABLATION_SEEDS = [0, 1, 2]         # swapped-keys
METHODS = {"efla": "EFLA", "deltanet": "DeltaNet"}
PAPER = {  # approximate values from the claim, read from Figure 1
    "efla": {"clean": 92, "x3": 58, "x10": 45, "noise0.2": 59},
    "deltanet": {"clean": 92, "x3": 23, "x10": 20, "noise0.2": 19},
}
REPORTED_POINTS = [("clean", "ood", 1.0, "clean"), ("x3", "ood", 3.0, "intensity ×3"),
                   ("x10", "ood", 10.0, "intensity ×10"), ("noise0.2", "noise", 0.2, "noise std 0.2")]
DECISION_POINTS = [(f"x{k}", "ood", float(k), f"intensity ×{k}") for k in range(3, 11)] + \
                  [("noise0.2", "noise", 0.2, "noise std 0.2")]
SHORT = {"clean": "clean", "noise0.2": "noise 0.2", **{f"x{k}": f"×{k}" for k in range(1, 11)}}
JSON_KEY = {"clean": "clean", "noise0.2": "noise_0.2", **{f"x{k}": f"intensity_x{k}" for k in range(3, 11)}}
MIN_GAP, SD_MULT = 15.0, 2.0       # registered rule
T975 = {4: 2.7764, 9: 2.2622}      # two-sided 95% Student-t quantiles for df = n - 1 (paired t-test)

# Chart styling: reference palette slots 1-2 (validated light-mode pair) + recessive chrome.
COLOR = {"efla": "#257de0", "deltanet": "#f47230"}
LINE = {"efla": dict(ls="-", marker="o", ms=4), "deltanet": dict(ls="--", marker="x", ms=5)}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(path):
    return json.loads(Path(path).read_text())


def acc(run, kind, param):
    t = run["tests"][kind]
    return t["acc"][t["param"].index(param)]


def r2(x):
    return round(x, 2)


def yn(b):
    return "yes" if b else "no"


def names(keys):
    """['x3', ..., 'x10', 'noise0.2'] -> '×3–×10, noise 0.2' (contiguous intensity scales are compressed)."""
    xs = sorted(int(k[1:]) for k in keys if k.startswith("x"))
    parts, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        parts.append(f"×{xs[i]}" if i == j else f"×{xs[i]}–×{xs[j]}")
        i = j + 1
    return ", ".join(parts + [SHORT[k] for k in keys if not k.startswith("x")])


def smooth(points, factor=0.85):  # same exponential smoothing as upstream's smooth_curve()
    out = []
    for p in points:
        out.append(out[-1] * factor + p * (1 - factor) if out else p)
    return out


# ---------------------------------------------------------------------------------------------------- statistics

def point_stats(e, d):
    """Registered-rule statistics at one decision point; e, d = per-seed accuracies, same seed order."""
    gaps = [a - b for a, b in zip(e, d)]
    n, mg = len(gaps), st.mean(gaps)
    sd_e, sd_d = st.stdev(e), st.stdev(d)
    max_sd = max(sd_e, sd_d)
    half = T975[n - 1] * st.stdev(gaps) / math.sqrt(n)
    return {"n": n, "efla_mean": r2(st.mean(e)), "efla_sd": r2(sd_e), "deltanet_mean": r2(st.mean(d)),
            "deltanet_sd": r2(sd_d), "gap_per_seed": [r2(g) for g in gaps], "mean_gap": r2(mg),
            "max_sd": r2(max_sd), "two_max_sd": r2(SD_MULT * max_sd),
            "gap_ci95_paired_t": [r2(mg - half), r2(mg + half)], "efla_ahead_seeds": sum(g > 0 for g in gaps),
            "gap_ge_15": mg >= MIN_GAP, "gap_gt_spread": mg > SD_MULT * max_sd,
            "passes": mg >= MIN_GAP and mg > SD_MULT * max_sd}


def decision_table(matched, seeds):
    dec = {}
    for key, kind, p, _ in DECISION_POINTS:
        dec[key] = point_stats([acc(matched["efla", s], kind, p) for s in seeds],
                               [acc(matched["deltanet", s], kind, p) for s in seeds])
    return dec, [k for k, v in dec.items() if not v["passes"]]


ALL_POINTS = [k for k, *_ in DECISION_POINTS]
# Other readings of the official criterion. Each keeps a minimum mean gap and replaces how "within seed-to-seed
# spread" is read. (id, label, points used, test, cell detail)
READINGS = [
    ("registered", "**Registered:** gap ≥ 15 and gap > 2 × larger SD, at ×3–×10 and noise 0.2", ALL_POINTS,
     lambda d: d["mean_gap"] >= 15 and d["mean_gap"] > 2 * d["max_sd"],
     lambda d: f"gap {d['mean_gap']:.1f}, 2 × SD {2 * d['max_sd']:.1f}"),
    ("one_sd", "Spread = 1 × larger SD instead of 2", ALL_POINTS,
     lambda d: d["mean_gap"] >= 15 and d["mean_gap"] > d["max_sd"],
     lambda d: f"gap {d['mean_gap']:.1f}, SD {d['max_sd']:.1f}"),
    ("paired_t", "Spread = paired t-test: gap ≥ 15 and the 95% CI of the mean gap excludes 0", ALL_POINTS,
     lambda d: d["mean_gap"] >= 15 and d["gap_ci95_paired_t"][0] > 0,
     lambda d: f"gap {d['mean_gap']:.1f}, CI {d['gap_ci95_paired_t'][0]:.1f} to {d['gap_ci95_paired_t'][1]:.1f}"),
    ("most_generous", "Most generous: 1 × SD, only ×3, ×10 and noise 0.2, \"~15\" read as ≥ 12",
     ["x3", "x10", "noise0.2"],
     lambda d: d["mean_gap"] >= 12 and d["mean_gap"] > d["max_sd"],
     lambda d: f"gap {d['mean_gap']:.1f}, SD {d['max_sd']:.1f}"),
]


def sensitivity(dec):
    rows = []
    for rid, label, pts, test, detail in READINGS:
        passes = {k: test(dec[k]) for k in pts}
        failing = [k for k in pts if not passes[k]]
        rows.append({"reading": rid, "label": label.replace("**", ""), "points_used": pts,
                     "passes": passes, "failing": failing, "result": "falsified" if failing else "supported",
                     "cells": {k: f"{'pass' if passes[k] else 'fail'} ({detail(dec[k])})" for k in pts}})
    return rows


# ---------------------------------------------------------------------------------------------------- loading

def load_matched(runs_dir):
    matched = {(m, s): load(runs_dir / "matched-seeds" / f"{m}_seed{s}.json") for m in METHODS for s in SEEDS}
    post = runs_dir / "matched-seeds-posthoc"
    have_post = all((post / f"{m}_seed{s}.json").exists() for m in METHODS for s in POSTHOC_SEEDS)
    if have_post:
        matched.update({(m, s): load(post / f"{m}_seed{s}.json") for m in METHODS for s in POSTHOC_SEEDS})
    return matched, have_post


def authors_pairs(runs_dir):
    """Same-seed pairs at the authors' seeds: authors-seeds has DeltaNet 43 / EFLA 44, authors-seeds-swap the rest."""
    a, b = runs_dir / "authors-seeds", runs_dir / "authors-seeds-swap"
    files = {43: (b / "efla_seed43.json", a / "deltanet_seed43.json"), 44: (a / "efla_seed44.json", b / "deltanet_seed44.json")}
    if not all(p.exists() for pair in files.values() for p in pair):
        return None
    out = {}
    for s, (fe, fd) in files.items():
        e, d = load(fe), load(fd)
        out[s] = {key: {"efla": acc(e, kind, p), "deltanet": acc(d, kind, p), "gap": r2(acc(e, kind, p) - acc(d, kind, p))}
                  for key, kind, p, _ in REPORTED_POINTS}
    return out


ABLATION_VARIANTS = [  # (id, label, run dir, file pattern, color key, line style, marker); style: solid = raw keys
    ("efla_raw", "EFLA, raw keys (default)", "matched-seeds", "efla_seed{s}.json", "efla", "-", "o"),
    ("efla_l2", "EFLA, L2-normalized keys", "swapped-keys", "efla_l2keys_seed{s}.json", "efla", "--", "o"),
    ("deltanet_l2", "DeltaNet, L2-normalized keys (default)", "matched-seeds", "deltanet_seed{s}.json", "deltanet", "--", "x"),
    ("deltanet_raw", "DeltaNet, raw keys", "swapped-keys", "deltanet_rawkeys_seed{s}.json", "deltanet", "-", "x"),
]
ABLATION_POINTS = [("clean", "ood", 1.0), ("x3", "ood", 3.0), ("x10", "ood", 10.0), ("noise0.2", "noise", 0.2),
                   ("dropout0.3", "dropout", 0.3), ("dropout0.5", "dropout", 0.5)]


def load_ablation(runs_dir):
    paths = {vid: [runs_dir / d / f.format(s=s) for s in ABLATION_SEEDS] for vid, _, d, f, *_ in ABLATION_VARIANTS}
    if not all(p.exists() for ps in paths.values() for p in ps):
        return None
    return {vid: [load(p) for p in ps] for vid, ps in paths.items()}


def quick_check(runs_dir):
    """run.sh quick retrains the authors' configuration (DeltaNet 43, EFLA 44) into <runs>/quick-check."""
    q, ref = runs_dir / "quick-check", runs_dir / "authors-seeds"
    pairs = {"deltanet": "deltanet_seed43.json", "efla": "efla_seed44.json"}
    if not all((q / f).exists() for f in pairs.values()):
        return None
    out = {}
    for m, f in pairs.items():
        a, b = load(q / f), load(ref / f)
        diffs = [abs(x - y) for k in b["tests"] for x, y in zip(a["tests"][k]["acc"], b["tests"][k]["acc"])]
        out[m] = {"file": f, "identical_to_authors_seeds": a["loss"] == b["loss"] and max(diffs) == 0,
                  "max_abs_acc_diff_pp": r2(max(diffs)), "device": a["device_name"], "torch": a["torch"],
                  "finished_at": a["finished_at"],
                  "values": {key: acc(a, kind, p) for key, kind, p, _ in REPORTED_POINTS}}
    return out


# ---------------------------------------------------------------------------------------------------- printing

def print_decision(dec, title, n):
    print(f"\n## {title}\n")
    print("| Point | EFLA mean ± SD | DeltaNet mean ± SD | mean gap | 2 × max SD | EFLA ahead | gap ≥ 15 | gap > 2 × max SD | passes |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, _, _, name in DECISION_POINTS:
        d = dec[key]
        print(f"| {name} | {d['efla_mean']:.1f} ± {d['efla_sd']:.1f} | {d['deltanet_mean']:.1f} ± {d['deltanet_sd']:.1f} | "
              f"{d['mean_gap']:.1f} | {d['two_max_sd']:.1f} | {d['efla_ahead_seeds']}/{n} | {yn(d['gap_ge_15'])} | "
              f"{yn(d['gap_gt_spread'])} | **{yn(d['passes'])}** |")


def print_sensitivity(rows, title):
    print(f"\n## {title}\n")
    print("| Reading | ×3 | ×10 | noise 0.2 | ×4–×9 | Result |")
    print("|---|---|---|---|---|---|")
    for (rid, label, *_), r in zip(READINGS, rows):
        mid = [k for k in r["points_used"] if k not in ("x3", "x10", "noise0.2")]
        mid_txt = "not used" if not mid else ("all pass" if not [k for k in mid if k in r["failing"]]
                                              else "fail at " + names([k for k in mid if k in r["failing"]]))
        res = f"**{r['result']}**" if rid != "registered" else r["result"]
        print(f"| {label} | {r['cells']['x3']} | {r['cells']['x10']} | {r['cells']['noise0.2']} | {mid_txt} | {res} |")


def print_reported(reported, authors):
    print("## Paper vs measured (test accuracy, %)\n")
    print("| Method | Point | Paper (≈) | authors-seeds (1 run) | matched-seeds mean ± SD (5 seeds) | per seed 0–4 | consistent |")
    print("|---|---|---|---|---|---|---|")
    for m, label in METHODS.items():
        for key, _, _, name in REPORTED_POINTS:
            r = reported[m][key]
            print(f"| {label} | {name} | {r['paper']} | {authors[m][key]:.1f} | {r['mean']:.1f} ± {r['sd']:.1f} | "
                  f"{' / '.join(f'{v:.1f}' for v in r['per_seed'])} | {yn(r['consistent_with_paper'])} (±{r['tolerance']:.1f}) |")


def print_pairs(pairs):
    print("\n## Post hoc: same-seed pairs at the authors' seeds (gap = EFLA − DeltaNet)\n")
    print("| Seed | EFLA clean / ×3 / ×10 / noise 0.2 | DeltaNet clean / ×3 / ×10 / noise 0.2 | gap ×3 | gap ×10 | gap noise 0.2 |")
    print("|---|---|---|---|---|---|")
    for s, v in pairs.items():
        e = " / ".join(f"{v[k]['efla']:.1f}" for k, *_ in REPORTED_POINTS)
        d = " / ".join(f"{v[k]['deltanet']:.1f}" for k, *_ in REPORTED_POINTS)
        print(f"| {s} | {e} | {d} | {v['x3']['gap']:+.1f} | {v['x10']['gap']:+.1f} | {v['noise0.2']['gap']:+.1f} |")
    print("\nThe paper's Figure 1 pairs DeltaNet seed 43 with EFLA seed 44 (upstream seed = 42 + GPU index).")


def print_ablation(abl):
    print(f"\n## Swapped-keys ablation (test accuracy %, mean ± SD over seeds {ABLATION_SEEDS[0]}–{ABLATION_SEEDS[-1]})\n")
    print("| Variant | clean | ×3 | ×10 | noise 0.2 | dropout 0.3 | dropout 0.5 |")
    print("|---|---|---|---|---|---|---|")
    for vid, label, *_ in ABLATION_VARIANTS:
        cells = []
        for _, kind, p in ABLATION_POINTS:
            v = [acc(r, kind, p) for r in abl[vid]]
            cells.append(f"{st.mean(v):.1f} ± {st.stdev(v):.1f}")
        print(f"| {label} | " + " | ".join(cells) + " |")


def print_quick(q):
    print("\n## Quick check (`run.sh quick`): the authors' configuration retrained\n")
    print("| Run | clean | ×3 | ×10 | noise 0.2 | paper (≈) | identical to `authors-seeds` | max |Δ accuracy| |")
    print("|---|---|---|---|---|---|---|---|")
    for m, label in [("deltanet", "DeltaNet seed 43"), ("efla", "EFLA seed 44")]:
        v = q[m]["values"]
        paper = " / ".join(str(PAPER[m][k]) for k, *_ in REPORTED_POINTS)
        print(f"| {label} | " + " | ".join(f"{v[k]:.2f}" for k, *_ in REPORTED_POINTS) +
              f" | {paper} | {yn(q[m]['identical_to_authors_seeds'])} | {q[m]['max_abs_acc_diff_pp']:.2f} pp |")
    print(f"\nRetrained on {q['efla']['device']} with torch {q['efla']['torch']}. Bit-identical results are only "
          "expected on the same GPU type and software stack.")


# ---------------------------------------------------------------------------------------------------- plots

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


def end_labels(ax, x, ys, labels, min_gap=5.5):
    """Direct labels at the right end of lines, nudged apart vertically so they don't overlap."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = []
    for i in order:
        y = ys[i] if not placed else max(ys[i], placed[-1] + min_gap)
        placed.append(y)
        ax.annotate(labels[i], (x, ys[i]), xytext=(x + 0.25, y), textcoords="data", va="center", fontsize=9,
                    color=INK, arrowprops=None)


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


def plot_gaps(dec, pooled, out_path):
    """Per-seed gaps. Filled dots: seeds 0-4 (decide the verdict); open dots: seeds 5-9 (post hoc)."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    labels = [SHORT[k] for k, *_ in DECISION_POINTS]
    off = 0.13 if pooled else 0.0
    for i, (key, *_r) in enumerate(DECISION_POINTS):
        ax.scatter(i - off + np.linspace(-0.07, 0.07, 5), dec[key]["gap_per_seed"], s=22, color=INK2, zorder=3,
                   label="single seed, 0–4" if i == 0 else None)
        ax.plot([i - 0.3, i + 0.3], [dec[key]["mean_gap"]] * 2, color=INK, lw=2.5, zorder=4,
                label="mean, seeds 0–4 (decides the verdict)" if i == 0 else None)
        if pooled:
            ax.scatter(i + off + np.linspace(-0.07, 0.07, 5), pooled[key]["gap_per_seed"][5:], s=22, facecolors="white",
                       edgecolors=INK2, linewidths=1.2, zorder=3, label="single seed, 5–9 (post hoc)" if i == 0 else None)
            ax.plot([i - 0.3, i + 0.3], [pooled[key]["mean_gap"]] * 2, color=INK, lw=1.5, ls=":", zorder=4,
                    label="mean, seeds 0–9 (post hoc)" if i == 0 else None)
    ax.axhline(MIN_GAP, color=COLOR["efla"], lw=1.5, ls="--", label="15-point threshold")
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(np.arange(len(DECISION_POINTS)), labels)
    ax.set_title("EFLA − DeltaNet accuracy gap per matched seed (percentage points)", color=INK, fontsize=11,
                 loc="left", pad=40 if pooled else 22)
    style_axis(ax, "Decision point")
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, labelcolor=INK,
              handlelength=3)
    ymin, ymax = ax.get_ylim()
    ymin -= 0.08 * (ymax - ymin)  # room for the pass/fail row
    ax.set_ylim(ymin, ymax)
    for i, (key, *_r) in enumerate(DECISION_POINTS):
        ax.annotate("pass" if dec[key]["passes"] else "fail", (i, ymin), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_ablation(abl, out_path):
    """Mean over seeds 0-2. Colour + marker = update rule; line style = key normalization (solid = raw keys)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    panels = [("ood", "Intensity scale", "Input intensity scaling"), ("noise", "Gaussian noise std", "Additive Gaussian noise"),
              ("dropout", "Pixel drop probability", "Pixel dropout")]
    short = {"efla_raw": "EFLA, raw", "efla_l2": "EFLA, L2", "deltanet_l2": "DeltaNet, L2", "deltanet_raw": "DeltaNet, raw"}
    for ax, (kind, xlabel, title) in zip(axes, panels):
        ends = []
        for vid, label, _d, _f, ck, ls, mk in ABLATION_VARIANTS:
            params = abl[vid][0]["tests"][kind]["param"]
            mu = np.array([r["tests"][kind]["acc"] for r in abl[vid]]).mean(0)
            ax.plot(params, mu, color=COLOR[ck], ls=ls, marker=mk, ms=4 if mk == "o" else 5, lw=2)
            ends.append((params[-1], mu[-1], short[vid]))
        if kind == "ood":
            end_labels(ax, ends[0][0], [e[1] for e in ends], [e[2] for e in ends])
            ax.set_xlim(0.7, 12.6)
            ax.set_xticks([1, 2, 4, 6, 8, 10])
        ax.set_ylim(0, 100)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        style_axis(ax, xlabel, "Test accuracy (%)" if kind == "ood" else None)
    handles = [plt.Line2D([], [], color=COLOR[ck], ls=ls, marker=mk, ms=5, lw=2, label=label)
               for _v, label, _d, _f, ck, ls, mk in ABLATION_VARIANTS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=INK,
               handlelength=4, bbox_to_anchor=(0.5, 1.02), title=f"Mean over seeds {ABLATION_SEEDS[0]}–{ABLATION_SEEDS[-1]}. "
               "Colour = update rule, line style = keys (solid = raw, dashed = L2-normalized)",
               title_fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--plots", default="plots")
    ap.add_argument("--results", default="results.json")
    args = ap.parse_args()
    runs_dir, plots_dir, results_path = Path(args.runs), Path(args.plots), Path(args.results)
    plots_dir.mkdir(parents=True, exist_ok=True)

    matched, have_post = load_matched(runs_dir)
    ms = {m: {s: matched[m, s] for s in SEEDS} for m in METHODS}
    authors_runs = {"deltanet": load(runs_dir / "authors-seeds" / "deltanet_seed43.json"),
                    "efla": load(runs_dir / "authors-seeds" / "efla_seed44.json")}
    authors = {m: {key: acc(authors_runs[m], kind, p) for key, kind, p, _ in REPORTED_POINTS} for m in METHODS}

    # 1. paper vs measured
    reported = {}
    for m in METHODS:
        for key, kind, p, _ in REPORTED_POINTS:
            v = [acc(ms[m][s], kind, p) for s in SEEDS]
            mu, sd = st.mean(v), st.stdev(v)
            tol = max(5.0, 2 * sd)
            reported.setdefault(m, {})[key] = {"paper": PAPER[m][key], "per_seed": v, "mean": r2(mu), "sd": r2(sd),
                                               "consistent_with_paper": abs(mu - PAPER[m][key]) <= tol,
                                               "tolerance": r2(tol)}
    authors_within_5 = all(abs(authors[m][k] - PAPER[m][k]) <= 5 for m in METHODS for k in PAPER[m])
    print_reported(reported, authors)

    # 2. registered verdict
    dec, failed = decision_table(matched, SEEDS)
    verdict = "falsified" if failed else "supported"
    print_decision(dec, "Verdict rule on matched-seeds, seeds 0–4 (gap = EFLA − DeltaNet, percentage points)", len(SEEDS))
    print(f"\nVerdict: **{verdict}**" + (f" (failing points: {names(failed)})" if failed else ""))
    smoke = runs_dir / "smoke" / "efla_seed0.json"
    determinism = None
    if smoke.exists():
        a, b = load(smoke), ms["efla"][0]
        determinism = a["loss"] == b["loss"] and all(a["tests"][k]["acc"] == b["tests"][k]["acc"] for k in a["tests"])
        print(f"Determinism (EFLA seed 0, smoke vs matched-seeds): {'identical' if determinism else 'DIFFERENT'}")

    # 3. sensitivity (does not change the verdict)
    sens5 = sensitivity(dec)
    print_sensitivity(sens5, "Sensitivity: other readings of the criterion, seeds 0–4 (does not change the verdict)")

    # 4. post hoc (does not change the verdict)
    posthoc = None
    if have_post:
        dec_post, _ = decision_table(matched, POSTHOC_SEEDS)
        dec_pool, failed_pool = decision_table(matched, SEEDS + POSTHOC_SEEDS)
        disagree = [k for k in dec if dec[k]["passes"] != dec_pool[k]["passes"]]
        print_decision(dec_post, "Post hoc: seeds 5–9 alone (does not change the verdict)", len(POSTHOC_SEEDS))
        print_decision(dec_pool, "Post hoc: seeds 0–9 pooled (does not change the verdict)", len(SEEDS) + len(POSTHOC_SEEDS))
        print(f"\nPooled seeds 0–9 under the registered rule: {'falsified' if failed_pool else 'supported'}; "
              f"points where it disagrees with the registered result: {names(disagree) if disagree else 'none'}")
        sens10 = sensitivity(dec_pool)
        print_sensitivity(sens10, "Sensitivity, seeds 0–9 pooled (post hoc)")
        posthoc = {"note": "Registered 2026-12-11 after the matched-seeds results, amended to seeds 5-9 (see README). Does not change the verdict.",
                   "seeds_5_9": {JSON_KEY[k]: v for k, v in dec_post.items()},
                   "seeds_0_9_pooled": {JSON_KEY[k]: v for k, v in dec_pool.items()},
                   "seeds_0_9_pooled_result": "falsified" if failed_pool else "supported",
                   "points_disagreeing_with_registered_result": [JSON_KEY[k] for k in disagree],
                   "sensitivity_seeds_0_9": [{k: v for k, v in r.items() if k != "cells"} for r in sens10]}
    pairs = authors_pairs(runs_dir)
    if pairs:
        print_pairs(pairs)
        posthoc = posthoc or {}
        posthoc["authors_seed_pairs"] = {f"seed_{s}": {JSON_KEY[k]: v for k, v in pts.items()} for s, pts in pairs.items()}

    # 5. ablation (does not change the verdict)
    abl = load_ablation(runs_dir)
    ablation = None
    if abl:
        print_ablation(abl)
        ablation = {vid: {name: {"mean": r2(st.mean([acc(r, kind, p) for r in abl[vid]])),
                                 "sd": r2(st.stdev([acc(r, kind, p) for r in abl[vid]]))}
                          for name, kind, p in ABLATION_POINTS} for vid, *_ in ABLATION_VARIANTS}
        ablation["seeds"] = ABLATION_SEEDS

    # 6. quick check
    q = quick_check(runs_dir)
    if q:
        print_quick(q)

    # results file
    spread_fail = [k for k in failed if not dec[k]["gap_gt_spread"]]
    gap_fail = [k for k in failed if not dec[k]["gap_ge_15"]]
    reason = (f"Across {len(SEEDS)} matched seeds, {len(failed)} of {len(dec)} decision points fail. "
              + (f"The mean gap is within seed-to-seed spread (not above 2 × the larger SD) at {names(spread_fail)}"
                 if spread_fail else "")
              + (f", and below 15 points at {names(gap_fail)}" if gap_fail else "")
              + f". Mean gaps: {dec['x3']['mean_gap']:.1f} at ×3, {dec['x10']['mean_gap']:.1f} at ×10, "
                f"{dec['noise0.2']['mean_gap']:.1f} at noise 0.2. "
              + ("The authors' own seeds (DeltaNet 43, EFLA 44) reproduce the paper's Figure 1 values within 5 points."
                 if authors_within_5 else "The authors' own seeds do not reproduce all Figure 1 values within 5 points."))
    template = results_path if results_path.exists() else Path(__file__).with_name("results.json")
    res = load(template)
    res["measured"] = {
        "note": "Test accuracy (%). Decides the verdict: matched-seeds, seeds 0-4, mean and sample SD.",
        "device": ms["efla"][0]["device_name"], "torch": ms["efla"][0]["torch"],
        **{m: {JSON_KEY[k]: {"mean": v["mean"], "sd": v["sd"], "per_seed": v["per_seed"],
                             "consistent_with_reported": v["consistent_with_paper"], "tolerance": v["tolerance"]}
               for k, v in reported[m].items()} for m in METHODS},
        "authors_seeds": {"deltanet_seed43": {JSON_KEY[k]: v for k, v in authors["deltanet"].items()},
                          "efla_seed44": {JSON_KEY[k]: v for k, v in authors["efla"].items()},
                          "within_5pp_of_reported": authors_within_5},
        "decision_points": {JSON_KEY[k]: v for k, v in dec.items()},
        "determinism_smoke_vs_matched_efla_seed0": determinism,
        "sensitivity_seeds_0_4_not_deciding": [{k: v for k, v in r.items() if k != "cells"} for r in sens5],
        "posthoc_not_deciding": posthoc,
        "swapped_keys_ablation_not_deciding": ablation,
        "quick_check": q,
    }
    res["verdict"] = {"result": verdict, "failing_points": [JSON_KEY[k] for k in failed], "reason": reason,
                      "rule": "verdict_rule above, registered 2026-12-11 before the matched-seeds runs"}
    text = json.dumps(res, indent=2, ensure_ascii=False)
    # keep lists without nested objects on one line (per-seed values etc.)
    text = re.sub(r"\[\n\s+([^\[\]{}]*?)\n\s+\]", lambda m: "[" + ", ".join(p.strip() for p in m.group(1).split(",\n")) + "]", text)
    results_path.write_text(text + "\n")
    print(f"\nVerdict reason: {reason}")

    # plots
    plot_figure1(ms, plots_dir / "figure1_top_row.png")
    plot_gaps(dec, dec_pool if have_post else None, plots_dir / "gap_per_seed.png")
    saved = ["figure1_top_row.png", "gap_per_seed.png"]
    if abl:
        plot_ablation(abl, plots_dir / "ablation_keys.png")
        saved.append("ablation_keys.png")
    print(f"\nWrote {results_path}; saved " + ", ".join(str(plots_dir / f) for f in saved))


if __name__ == "__main__":
    main()
