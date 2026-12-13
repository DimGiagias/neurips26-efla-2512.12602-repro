"""Gradio app for the Space: explains the reproduction of claim 2512.12602/figure-1 using the saved results.

Read-only and CPU-only: it reads results.json, the per-run JSON files in runs/, logs/diagnose_keys.log and the
plots in plots/. Nothing is trained here. To rerun the experiments, see README.md (bash run.sh quick | analysis | full).
"""
import io
import json
import math
import statistics as st
from pathlib import Path

import gradio as gr
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image

import analyze as A  # same constants and helpers as the analysis that produced results.json

ROOT = Path(__file__).resolve().parent
RES = json.loads((ROOT / "results.json").read_text())
RUNS = ROOT / "runs"
PLOTS = ROOT / "plots"


def load(rel):
    return json.loads((RUNS / rel).read_text())


# (method, seed) -> run. Seeds 0-4 decide the verdict; 5-9 are post hoc; 43/44 are the authors' seeds.
RUN = {}
for s in A.SEEDS + A.POSTHOC_SEEDS:
    for m in A.METHODS:
        RUN[m, s] = load(f"{'matched-seeds' if s in A.SEEDS else 'matched-seeds-posthoc'}/{m}_seed{s}.json")
RUN["deltanet", 43] = load("authors-seeds/deltanet_seed43.json")
RUN["efla", 44] = load("authors-seeds/efla_seed44.json")
RUN["efla", 43] = load("authors-seeds-swap/efla_seed43.json")
RUN["deltanet", 44] = load("authors-seeds-swap/deltanet_seed44.json")


# ------------------------------------------------------------------------------------------------ data helpers

PT = {"clean": ("ood", 1.0), **{k: (kind, p) for k, kind, p, _ in A.DECISION_POINTS}}  # point key -> (test, param)
REGISTERED_POINTS = [k for k, *_ in A.DECISION_POINTS]  # ×3 ... ×10, noise 0.2
PAPER_POINTS = ["x3", "x10", "noise0.2"]
S10 = A.SEEDS + A.POSTHOC_SEEDS
AUTHORS = {"efla": 44, "deltanet": 43}  # the pairing behind the paper's Figure 1 (upstream seed = 42 + GPU index)
GROUP = {**{s: "verdict" for s in A.SEEDS}, **{s: "post hoc" for s in A.POSTHOC_SEEDS}, 43: "authors'", 44: "authors'"}
SEED_CHOICES = [str(s) for s in GROUP]
NAME = {"clean": "clean", "x3": "×3", "x10": "×10", "noise0.2": "noise 0.2"}


def acc(m, s, key):
    kind, p = PT[key]
    return A.acc(RUN[m, s], kind, p)


def accs(m, seeds, key):
    return [acc(m, s, key) for s in seeds]


def gaps(seeds, key):
    return [e - d for e, d in zip(accs("efla", seeds, key), accs("deltanet", seeds, key))]


def mean_sd(v):
    if not v:
        return "–"
    return f"{st.mean(v):.1f} ± {st.stdev(v):.1f}" if len(v) > 1 else f"{v[0]:.1f}"


def md_table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def fill(text, **kw):
    """Template filling that leaves TeX braces alone: <<name>> -> value."""
    for k, v in kw.items():
        text = text.replace(f"<<{k}>>", str(v))
    assert "<<" not in text, text
    return text


def run_decision(seeds):
    return A.decision_table({(m, s): RUN[m, s] for m in A.METHODS for s in seeds}, seeds)


DEC, FAILING = run_decision(A.SEEDS)
DEC10, FAILING10 = run_decision(S10)
AUTHORS_DIFF = max(abs(acc(m, s, k) - A.PAPER[m][k]) for m, s in AUTHORS.items() for k, *_ in A.REPORTED_POINTS)


def diagnostic():
    """Rows of logs/diagnose_keys.log (written by diagnose_keys.py)."""
    rows = []
    for line in (ROOT / "logs" / "diagnose_keys.log").read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 11 and cells[1].isdigit():
            rows.append(cells)
    return rows


DIAG = diagnostic()
DIAG_RAW = [r for r in DIAG if r[0].startswith("DeltaNet, raw")]
W2_STEPS = [float(r[9].rstrip("%")) for r in DIAG_RAW if r[2] != "×1"]
W_MAX = {r[2]: float(r[8]) for r in DIAG_RAW if r[1] == "0"}


# ------------------------------------------------------------------------------------------------ figures

def to_image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="white")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def fig_overview():
    """Start page: every training run (seeds 0-9) as a dot, our mean as a bar, the paper's single run as a diamond."""
    panels = [("clean", "Clean digits"), ("x3", "3× brighter"), ("x10", "10× brighter"), ("noise0.2", "Noise added")]
    jitter = np.linspace(-0.13, 0.13, len(S10))[[3, 7, 0, 9, 5, 1, 8, 2, 6, 4]]  # fixed, unrelated to seed order
    fig = Figure(figsize=(11, 4.3))
    axes = fig.subplots(1, len(panels), sharey=True)
    for i, (ax, (key, title)) in enumerate(zip(axes, panels)):
        for j, m in enumerate(A.METHODS):
            v = accs(m, S10, key)
            ax.scatter(j + jitter, v, s=48, color=A.COLOR[m], edgecolors="white", linewidths=0.8, zorder=3)
            ax.plot([j - 0.24, j + 0.24], [st.mean(v)] * 2, color=A.INK, lw=2.5, zorder=4, solid_capstyle="round")
            ax.scatter(j + 0.36, A.PAPER[m][key], marker="D", s=60, facecolors="white", edgecolors=A.COLOR[m],
                       linewidths=2, zorder=5)
        ax.axhline(10, color=A.INK2, lw=1, ls=":", zorder=1)
        if i == 0:
            ax.annotate("random guessing", (-0.45, 10), xytext=(0, 4), textcoords="offset points", fontsize=8,
                        color=A.INK2)
        ax.set_xticks([0, 1], list(A.METHODS.values()))
        ax.set_xlim(-0.5, 1.55)
        ax.set_ylim(0, 100)
        ax.set_title(title, color=A.INK, fontsize=11, loc="left")
        A.style_axis(ax, "", "Test accuracy (%)" if i == 0 else None)
        ax.tick_params(axis="x", labelsize=10, colors=A.INK)
        ax.grid(False, axis="x")
    handles = [Line2D([], [], ls="none", marker="o", ms=7, color=A.INK2, label="one of our trained models (10 seeds per method)"),
               Line2D([], [], color=A.INK, lw=2.5, label="our average"),
               Line2D([], [], ls="none", marker="D", ms=7, mfc="white", mec=A.INK2, mew=1.5, label="the paper's single model")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=A.INK,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return to_image(fig)


TEST_PANELS = [("ood", "Intensity scaling", r"Intensity scale $c$"), ("noise", "Gaussian noise", r"Noise std $\sigma$"),
               ("dropout", "Pixel dropout", r"Drop probability $p$")]
PAPER_X = {"ood": {"clean": 1.0, "x3": 3.0, "x10": 10.0}, "noise": {"clean": 0.0, "noise0.2": 0.2}}


def fig_results(seeds):
    """Figure 1 (top row) recreated for the selected seeds: training loss and the three test sweeps."""
    fig = Figure(figsize=(11, 7.8))
    axes = fig.subplots(2, 2).ravel()
    ax = axes[0]
    for m in A.METHODS:
        if not seeds:
            break
        curves = np.array([A.smooth(RUN[m, s]["loss"]) for s in seeds])
        x = np.arange(1, curves.shape[1] + 1)
        for row in curves:
            ax.plot(x, row, color=A.COLOR[m], lw=0.7, alpha=0.3, ls=A.LINE[m]["ls"])
        if len(seeds) > 1:
            mu, sd = curves.mean(0), curves.std(0, ddof=1)
            ax.fill_between(x, mu - sd, mu + sd, color=A.COLOR[m], alpha=0.15, lw=0)
        ax.plot(x, curves.mean(0), color=A.COLOR[m], lw=2, ls=A.LINE[m]["ls"])
    ax.set_title("Training loss (smoothed)", color=A.INK, fontsize=11, loc="left")
    A.style_axis(ax, "Training step", "Cross-entropy loss")

    for ax, (kind, title, xlabel) in zip(axes[1:], TEST_PANELS):
        for m, label in A.METHODS.items():
            if not seeds:
                break
            params = RUN[m, seeds[0]]["tests"][kind]["param"]
            a = np.array([RUN[m, s]["tests"][kind]["acc"] for s in seeds])
            for row in a:
                ax.plot(params, row, color=A.COLOR[m], lw=0.7, alpha=0.3, ls=A.LINE[m]["ls"])
            mu = a.mean(0)
            if len(seeds) > 1:
                sd = a.std(0, ddof=1)
                ax.fill_between(params, mu - sd, mu + sd, color=A.COLOR[m], alpha=0.15, lw=0)
            ax.plot(params, mu, color=A.COLOR[m], lw=2, **A.LINE[m])
            if kind == "ood":
                ax.annotate(label, (params[-1], mu[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                            fontsize=9, color=A.INK)
        for m in A.METHODS:
            for key, px in PAPER_X.get(kind, {}).items():
                ax.plot(px, A.PAPER[m][key], ls="none", marker="D", ms=8, mfc="white", mec=A.COLOR[m], mew=2, zorder=5)
        ax.set_ylim(0, 100)
        if kind == "ood":
            ax.set_xlim(0.7, 11.8)
        ax.set_title(title, color=A.INK, fontsize=11, loc="left")
        A.style_axis(ax, xlabel, "Test accuracy (%)")
    if not seeds:
        for ax in axes:
            ax.text(0.5, 0.5, "Select at least one seed", transform=ax.transAxes, ha="center", va="center",
                    color=A.INK2, fontsize=10)
    n = len(seeds)
    handles = [Line2D([], [], color=A.COLOR[m], lw=2, **A.LINE[m],
                      label=f"{label}: mean of {n} seed{'s' if n != 1 else ''}" + (" ± 1 SD" if n > 1 else ""))
               for m, label in A.METHODS.items()]
    handles.append(Line2D([], [], ls="none", marker="D", ms=7, mfc="white", mec=A.INK2, mew=1.5,
                          label="Paper, Figure 1 (approximate)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=A.INK,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.0)
    return to_image(fig)


# ------------------------------------------------------------------------------------------------ callbacks

def results_view(seed_labels):
    seeds = [s for s in GROUP if str(s) in seed_labels]
    rows = []
    for key, *_ in A.REPORTED_POINTS:
        rows.append([NAME[key], A.PAPER["efla"][key], A.PAPER["deltanet"][key],
                     f"{acc('efla', 44, key):.1f}", f"{acc('deltanet', 43, key):.1f}",
                     mean_sd(accs("efla", seeds, key)), mean_sd(accs("deltanet", seeds, key))])
    n = f"n = {len(seeds)}"
    paper = md_table(["Point", "Paper: EFLA", "Paper: DeltaNet", "Authors' seeds: EFLA 44", "Authors' seeds: DeltaNet 43",
                      f"Selected seeds: EFLA ({n})", f"Selected seeds: DeltaNet ({n})"], rows)
    per_seed = [[s, GROUP[s]] + [c for key in PAPER_POINTS for c in
                (f"{acc('efla', s, key):.1f}", f"{acc('deltanet', s, key):.1f}", f"{acc('efla', s, key) - acc('deltanet', s, key):+.1f}")]
                for s in seeds]
    header = ["Seed", "Group"] + [h for key in PAPER_POINTS for h in
                                  (f"EFLA {NAME[key]}", f"DeltaNet {NAME[key]}", f"Gap {NAME[key]}")]
    per_seed_md = md_table(header, per_seed, ["---:", "---"] + ["---:"] * 9) if seeds else "Select at least one seed."
    return fig_results(seeds), paper, per_seed_md


SEED_SETS = {"Seeds 0–4 (registered)": A.SEEDS, "Seeds 5–9 (post hoc)": A.POSTHOC_SEEDS,
             "Seeds 0–9 pooled (post hoc)": S10}
POINT_SETS = {"×3–×10 and noise 0.2 (registered)": REGISTERED_POINTS,
              "Only the paper's points: ×3, ×10, noise 0.2": PAPER_POINTS}
SPREAD = ["k × larger SD", "Paired t-test: 95% CI excludes 0"]
REG_SEEDS, REG_POINTS = next(iter(SEED_SETS)), next(iter(POINT_SETS))
PRESETS = {"Registered": (REG_POINTS, 15, SPREAD[0], 2), "Spread = 1 SD": (REG_POINTS, 15, SPREAD[0], 1),
           "Paired t-test": (REG_POINTS, 15, SPREAD[1], 2),
           "Most generous": ("Only the paper's points: ×3, ×10, noise 0.2", 12, SPREAD[0], 1)}


def explore(seed_set, point_set, min_gap, spread_rule, k):
    seeds, points = SEED_SETS[seed_set], POINT_SETS[point_set]
    use_k = spread_rule == SPREAD[0]
    rows, failing = [], []
    for key in points:
        e, d, g = accs("efla", seeds, key), accs("deltanet", seeds, key), gaps(seeds, key)
        n, mg = len(g), st.mean(g)
        if use_k:
            max_sd = max(st.stdev(e), st.stdev(d))
            spread_ok, spread_txt = mg > k * max_sd, f"{k * max_sd:.1f}"
        else:
            half = A.T975[n - 1] * st.stdev(g) / math.sqrt(n)
            spread_ok, spread_txt = mg - half > 0, f"{mg - half:.1f} to {mg + half:.1f}"
        ok = mg >= min_gap and spread_ok
        if not ok:
            failing.append(key)
        rows.append([A.SHORT[key], mean_sd(e), mean_sd(d), f"{mg:.1f}", A.yn(mg >= min_gap), spread_txt,
                     A.yn(spread_ok), f"{sum(x > 0 for x in g)}/{n}", "pass" if ok else "**fail**"])
    header = ["Point", "EFLA mean ± SD", "DeltaNet mean ± SD", r"Mean gap $\bar g$", rf"$\bar g \ge {min_gap:g}$",
              rf"Spread bar: ${k:g} \times$ larger SD" if use_k else r"95% CI of $\bar g$",
              r"$\bar g$ clears spread", "EFLA ahead", "Result"]
    registered = (seed_set == REG_SEEDS and point_set == REG_POINTS and min_gap == 15 and use_k and abs(k - 2) < 1e-9)
    result = "supported" if not failing else "falsified"
    where = "every point passes" if not failing else f"fails at {A.names(failing)}"
    note = ("These are the registered settings, so this is the official verdict." if registered else
            "This is **not** the registered reading. It is a sensitivity check and does not change the verdict.")
    return f"**Under this reading: {result}** ({where}). {note}", md_table(header, rows)


def preset(name):
    return PRESETS[name]


# ------------------------------------------------------------------------------------------------ text

V = RES["verdict"]
PAPER_TITLE, ARXIV = RES["paper"]["title"], RES["paper"]["arxiv_id"]

HEADER = fill("""
# Reproducing EFLA's sMNIST robustness claim

Claim `<<claim_id>>` from *<<title>>* ([arXiv <<arxiv>>](https://arxiv.org/abs/<<arxiv>>)).
Verdict: <span class="verdict-badge verdict-<<verdict>>"><<verdict>></span>
""", claim_id=RES["claim_id"], title=PAPER_TITLE, arxiv=ARXIV, verdict=V["result"])

START_HEAD = """
## Is EFLA really more robust than DeltaNet?

A plain-language summary of how we checked one result from a machine-learning paper. The other tabs have the details.
"""

START_1 = """
### The idea

Many AI models read their input one piece at a time, such as the words of a sentence or the pixels of an image, and
keep a small running **memory** of what they have seen so far. The rule that updates this memory at every step
matters a lot.

The paper proposes a new update rule, **EFLA**, and compares it with an established one, **DeltaNet**. Its Figure 1
claims that when the input is distorted in ways the model never saw during training, a model using EFLA keeps much
more of its accuracy than one using DeltaNet.

### The test

- **Task:** recognize handwritten digits (0 to 9). The model never sees the whole picture at once. It reads it
  **one pixel at a time**, 784 pixels in a row, and then names the digit.
- **Training:** both models learn from normal images, in exactly the same way.
- **Exam:** both are then shown distorted images: every pixel made **3 to 10 times brighter**, random **noise**
  added on top, or some pixels **blacked out**.

The paper trained one model of each kind and reported these accuracies (random guessing would score 10%):

| | Clean digits | 3× brighter | 10× brighter | Noise added |
|---|---:|---:|---:|---:|
| EFLA | 92% | 58% | 45% | 59% |
| DeltaNet | 92% | 23% | 20% | 19% |

### What we did

Training involves chance. The model's starting point and the order in which it sees the examples depend on a random
number, the **seed**, and different seeds give somewhat different models. The paper shows one seed per method, so we
checked whether its gap holds up across seeds:

1. We reran the authors' code with **their own seeds**, to see whether we get their numbers.
2. We trained both models with **5 new seeds**. Before looking at any results, we wrote down a pass mark: at every
   distortion level tested, EFLA must lead by **at least 15 points on average**, and by **more than twice the usual
   seed-to-seed variation**.
3. Afterwards we added **5 more seeds** as a cross-check.

### What we found
"""

START_CAPTION = """
Each dot is one trained model: 10 seeds per method (the 5 that decide the verdict and the 5 added later). Bars show
our average, diamonds the paper's single model.
"""

START_2 = fill("""
- **The paper's numbers are real.** With the authors' seeds we land within <<diff>> points of every value in the
  table above.
- **But the paper's DeltaNet model was a weak one.** On 3× brighter digits our DeltaNet models score anywhere from
  <<d3min>>% to <<d3max>>%, <<d3mean>>% on average, not 23%.
- **EFLA is ahead on average, but by less, and not dependably.** Across all 10 seeds its average lead is
  <<g3>> points on 3× brighter digits (paper: 35) and <<g10>> on 10× brighter ones (paper: 25). With noise the lead
  is larger (<<gn>> points, ahead for <<nahead>> of 10 seeds), but EFLA's own results swing widely there, from
  <<enmin>>% to <<enmax>>%.
""", diff=f"{AUTHORS_DIFF:.1f}", d3min=f"{min(accs('deltanet', S10, 'x3')):.0f}",
               d3max=f"{max(accs('deltanet', S10, 'x3')):.0f}", d3mean=f"{st.mean(accs('deltanet', S10, 'x3')):.0f}",
               g3=f"{st.mean(gaps(S10, 'x3')):.0f}", g10=f"{st.mean(gaps(S10, 'x10')):.0f}",
               gn=f"{st.mean(gaps(S10, 'noise0.2')):.0f}", nahead=sum(g > 0 for g in gaps(S10, "noise0.2")),
               enmin=f"{min(accs('efla', S10, 'noise0.2')):.0f}", enmax=f"{max(accs('efla', S10, 'noise0.2')):.0f}")

START_VERDICT = fill("""
**Verdict: <<verdict>>.** Under the pass mark fixed in advance, EFLA's lead does not stand out from the seed-to-seed
variation at any of the <<n>> distortion levels tested, and the 5 extra seeds agree. EFLA tends to do better,
especially with noise, but not by the large, dependable margin that Figure 1 suggests.
""", verdict=V["result"], n=len(DEC))

START_3 = """
### Why EFLA helps when it does

The two methods differ in two ways: the new update rule, and a side detail. DeltaNet rescales the internal **keys**
that address its memory to a fixed length, while EFLA leaves them as they are. Swapping that detail between the two
shows that **EFLA's advantage with noise and blacked-out pixels comes from the unscaled keys**, not from the new rule.
The new rule matters for brightness: with unscaled keys, the old rule lets the memory blow up.

### Where to go next

| Tab | What you'll find |
|---|---|
| **Claim & results** | The exact claim, our setup, and Figure 1 recreated from every run |
| **Verdict** | The pass mark in full, the numbers at each distortion level, and what changes if you read the criterion differently |
| **Why it happens** | The two update rules side by side, and the key-swap experiment |
| **Limitations & reproduce** | What this reproduction does and doesn't show, and how to rerun it |
"""

CLAIM_HEAD = """
## The claim and our results

The exact claim, how we tested it, and the paper's Figure 1 recreated from our runs.
"""

CLAIM_1 = fill(r"""
### The claim

> <<claim>>

*<<title>>*, arXiv [<<arxiv>>](https://arxiv.org/abs/<<arxiv>>), <<source>>. Hackathon claim ID: `<<claim_id>>`.

### What we tested

- **Task:** pixel-level sequential MNIST. Each $28 \times 28$ image is read as a sequence of $T = 784$ pixel values
  $x_t \in [0, 1]$.
- **Model:** the authors' linear-attention classifier with a memory $S_t \in \mathbb{R}^{64 \times 64}$ ($d = 64$).
  EFLA and DeltaNet differ only in how the memory is updated (see *Why it happens*).
- **Training:** one epoch on clean images (469 steps of 128 images), AdamW, learning rate $10^{-3}$ for both methods.
- **Tests:**
  - intensity scaling, $x_t \mapsto c\,x_t$ with $c = 1, 2, \dots, 10$;
  - Gaussian noise, $x_t \mapsto x_t + \sigma\,\varepsilon_t$ with $\varepsilon_t \sim \mathcal{N}(0, 1)$ and
    $\sigma = 0, 0.1, \dots, 1$;
  - pixel dropout, $x_t \mapsto m_t\,x_t$ with $m_t \sim \mathrm{Bernoulli}(1 - p)$ and $p = 0, 0.1, \dots, 1$.
- **Code:** the authors' `mnist.py`, changed only to run one method and seed per process and to save the results
  (every change is listed in the README).
- **Runs:**
  - the authors' seeds: DeltaNet 43 and EFLA 44 (the pairing behind the paper's figure), plus the swapped pair;
  - seeds 0–4 for both methods, which decide the verdict;
  - seeds 5–9 for both methods, added post hoc.

  With the same seed, both methods start from the same weights and see the same batches.

### Figure 1, recreated

Pick any seeds; the figure and both tables update.
""", claim=RES["claim"], title=PAPER_TITLE, arxiv=ARXIV, source=RES["paper"]["source"], claim_id=RES["claim_id"])

CLAIM_CAPTION = """
Bold lines: mean of the selected seeds, with a band of ±1 SD; thin lines: single seeds. Diamonds: the paper's values,
read from its Figure 1. Seeds 0–4 decide the verdict, 5–9 were added post hoc, and 43 and 44 are the authors' seeds.
"""

CLAIM_2 = fill("""
At seed 44, the paper's EFLA seed, DeltaNet scores <<d3>>% at ×3 and <<d10>>% at ×10, ahead of EFLA's <<e3>>% and
<<e10>>%. The paper's figure pairs EFLA seed 44 with DeltaNet seed 43, a weak DeltaNet draw.
""", d3=f"{acc('deltanet', 44, 'x3'):.1f}", d10=f"{acc('deltanet', 44, 'x10'):.1f}",
               e3=f"{acc('efla', 44, 'x3'):.1f}", e10=f"{acc('efla', 44, 'x10'):.1f}")

below15 = [k for k in DEC if not DEC[k]["gap_ge_15"]]
within = [k for k in DEC if not DEC[k]["gap_gt_spread"]]
VERDICT_HEAD = fill(r"""
## Verdict: <<verdict>>

Under the rule we fixed before the deciding runs, <<nfail>> of <<n>> decision points fail. EFLA's mean lead over
seeds 0–4 is within the seed-to-seed spread at <<within>>, and below 15 points at <<below15>>. Pooled with the
5 seeds added afterwards, <<nfail10>> of <<n>> points fail.
""", verdict=V["result"], nfail=len(FAILING), n=len(DEC), within=A.names(within), below15=A.names(below15),
                    nfail10=len(FAILING10))

VERDICT_1 = fill(r"""
### The rule

The hackathon's falsification criterion for this claim:

> <<criterion>>

How we applied it, fixed on 2026-12-11 before the deciding runs. For each decision point (intensity $c = 3, 4,
\dots, 10$ and noise $\sigma = 0.2$) and each seed $s = 0, \dots, 4$:

$$g_s = \mathrm{acc}^{\mathrm{EFLA}}_s - \mathrm{acc}^{\mathrm{DeltaNet}}_s, \qquad \bar g = \frac{1}{5} \sum_{s=0}^{4} g_s .$$

The point passes if

$$\bar g \ge 15 \quad \text{and} \quad \bar g > 2 \max\left(\mathrm{SD}_{\mathrm{EFLA}},\, \mathrm{SD}_{\mathrm{DeltaNet}}\right),$$

where $\mathrm{SD}$ is the sample standard deviation of a method's accuracy across the 5 seeds. The claim is
supported only if every point passes.

### The gap for each seed
""", criterion=RES["falsification_criterion"])

VERDICT_CAPTION = """
EFLA − DeltaNet gap at each decision point, in percentage points. Filled dots: seeds 0–4, which decide the verdict;
open dots: seeds 5–9, added post hoc. Solid bars: mean over seeds 0–4; dotted bars: mean over seeds 0–9. The bottom
row gives the registered result for each point.
"""

VERDICT_2 = r"""
### Decision table, and other readings of the criterion

The criterion leaves room for interpretation: "~15 points", "several seeds" and "within seed-to-seed spread" can
be read in several ways. The table starts with the registered reading. Pick a preset or set your own reading; only
the registered one decides the verdict.

With the paired $t$-test, a point clears the spread if the 95% confidence interval of the mean gap excludes zero:
$\bar g - t_{0.975,\,n-1}\,\mathrm{SD}(g)/\sqrt{n} > 0$.
"""

WHY_HEAD = """
## Why it happens: raw keys and a bounded update

EFLA and DeltaNet differ in two ways. Swapping one of them shows which part gives which kind of robustness.
"""

WHY_1 = fill(r"""
### Two ways to update the memory

At every pixel $t = 1, \dots, 784$, both methods update the memory $S_t \in \mathbb{R}^{64 \times 64}$ with a key
$k_t$, a value $v_t$ and a learned gate $\beta_t \in (0, 1)$:

$$S_t = S_{t-1} - \alpha_t\, k_t \left(k_t^\top S_{t-1}\right) + \alpha_t\, k_t v_t^\top$$

| | DeltaNet | EFLA |
|---|---|---|
| Key $k_t$ | rescaled to unit length (L2-normalized), $\lVert k_t \rVert = 1$ | used as computed ("raw") |
| Step size $\alpha_t$ | $\beta_t$ | $\dfrac{1 - e^{-\beta_t \lVert k_t \rVert^2}}{\lVert k_t \rVert^2}$ |
| Write strength $w_t = \alpha_t \lVert k_t \rVert^2$ | $\beta_t < 1$ | $1 - e^{-\beta_t \lVert k_t \rVert^2} < 1$ |

Both updates come from the same continuous-time dynamics, $\dfrac{dS}{d\tau} = -k\left(k^\top S - v^\top\right)$,
run for a time $\beta_t$. DeltaNet takes a single Euler step; EFLA uses the exact solution, which is where its step
size comes from.

**Why the write strength matters.** Along the key direction $\hat k_t = k_t / \lVert k_t \rVert$, the update reads

$$\hat k_t^\top S_t = \left(1 - w_t\right) \hat k_t^\top S_{t-1} + \alpha_t \lVert k_t \rVert\, v_t^\top .$$

Old content is kept or shrunk while $0 \le w_t \le 2$, and amplified when $w_t > 2$. Brighter input makes raw keys
longer: for DeltaNet with raw keys, the largest $w_t$ on the test set grows from <<w1>> at ×1 to <<w10>> at ×10
(seed 0). EFLA's $w_t$ stays below 1 for any key length; DeltaNet's stays below 1 only because its keys are rescaled.

### Swapping the keys (ablation)

The `swapped-keys` runs give EFLA unit-length keys and DeltaNet raw keys, with seeds 0–2 and everything else
unchanged. They are reported separately and do not change the verdict.
""", w1=f"{W_MAX['×1']:.1f}", w10=f"{W_MAX['×10']:.0f}")

WHY_CAPTION = """
Mean over seeds 0–2. "L2-normalized" in the legend means unit-length keys.
"""

WHY_2 = fill(r"""
- **With unit-length keys, EFLA behaves like DeltaNet**, seed by seed. With $\lVert k_t \rVert = 1$, EFLA's step
  size $1 - e^{-\beta_t}$ is just a squashed version of DeltaNet's $\beta_t$.
- **The noise and dropout advantages come from the raw keys.** DeltaNet with raw keys matches or beats EFLA under
  noise and dropout, and EFLA with unit-length keys falls to DeltaNet's level.
- **Intensity robustness needs raw keys and EFLA's update together.** DeltaNet with raw keys trains normally but
  collapses at intensity ×2 and above. Its $w_t$ exceeds 2 in <<lo>>–<<hi>>% of steps, the memory overflows, the
  outputs become NaN, and every image is classified as "0" (9.8% accuracy, the share of zeros in the test set).
  EFLA's $w_t$ never exceeds 1.

#### Checkpoint diagnostic (seed 0, full test set)
""", lo=f"{min(W2_STEPS):.0f}", hi=f"{max(W2_STEPS):.0f}")

LIMITS_HEAD = """
## Limitations and how to reproduce

What this reproduction can and can't tell you, and how to rerun it.
"""

LIMITS = fill(r"""
### Limitations

- **Different hardware.** The authors' script uses two GPUs of a machine with at least three (`cuda:1`, `cuda:2`).
  We ran everything on one RTX 5060 Ti, two runs at a time. Sharing the GPU doesn't change results here (EFLA seed 0
  alone and next to DeltaNet is bit-identical), but other GPUs and software versions do, so the authors' runs can't
  be matched bit for bit. With their seeds we land within <<diff>> points of the paper.
- **Unknown software stack.** The authors don't document their PyTorch, CUDA or cuDNN versions.
- **Approximate reference values.** The paper's numbers are read from its figure, one run per method.
- **Few seeds.** 5 registered plus 5 post hoc. The spread is large, so even 10 seeds leave wide confidence intervals.
- **Our reading of the criterion.** It is one of several; the *Verdict* tab lets you try others.
- **Fixed test-time randomness** (every model sees the same noise and dropout masks) and **one-epoch training**,
  both as in the authors' code.
- **Small extra experiments.** The post-hoc seeds and the 3-seed ablation are exploratory.
- **Scope.** Only Figure 1, top row (sequential MNIST). The paper's language-model results are not tested.

### Reproduce

| Command | Time on an RTX 5060 Ti | What it does |
|---|---|---|
| `bash run.sh quick` | 21 min | Retrains the authors' seeds 43 and 44 and compares them with the saved runs (bit-identical here) |
| `bash run.sh analysis` | under 1 min, no GPU | All tables, the verdict, `results.json` and the plots from the saved runs |
| `bash run.sh full` | about 6 h | All 31 training runs from scratch into `rerun/` |
| `bash falsify/seed_swap.sh` | 21 min | Retrains the authors' two seeds swapped (EFLA 43, DeltaNet 44) and shows how EFLA's lead changes (bit-identical to the saved runs here) |
| `bash falsify/seed_swap.sh --no-train` | under 1 s, no GPU | The same seed-swap table from the saved runs, with Python's standard library only |

`run.sh` needs Linux x86_64 with uv, plus an NVIDIA GPU for everything but `analysis`. `seed_swap.sh` needs the same
for retraining, and only Python 3 with `--no-train`. On Windows, run them inside WSL2, e.g.
`wsl -d Ubuntu -- bash run.sh quick`.

### Sources

- Paper: *<<title>>*, [arXiv <<arxiv>>](https://arxiv.org/abs/<<arxiv>>).
- Authors' code: [declare-lab/EFLA](https://github.com/declare-lab/EFLA/tree/f188eae5133bb3aa37c441980db5a440db396f05),
  pinned commit `f188eae`, CC-BY-4.0. The `mnist.py` in this Space is a modified copy.
- Full write-up, logs and every run's results: `README.md` and the folders in the **Files** tab.
- Agent trace: the full Claude Code session behind this reproduction,
  [efla-2512-12602-smnist-repro-agent-trace](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/efla-2512-12602-smnist-repro-agent-trace).
""", diff=f"{AUTHORS_DIFF:.1f}", title=PAPER_TITLE, arxiv=ARXIV)


def ablation_table():  # computed from the run files (unrounded), like analyze.py
    abl = A.load_ablation(RUNS)
    label = {"efla_raw": "EFLA, raw keys (default)", "efla_l2": "EFLA, unit-length keys",
             "deltanet_l2": "DeltaNet, unit-length keys (default)", "deltanet_raw": "DeltaNet, raw keys"}
    rows = [[label[vid]] + [mean_sd([A.acc(r, kind, p) for r in abl[vid]]) for _n, kind, p in A.ABLATION_POINTS]
            for vid, *_ in A.ABLATION_VARIANTS]
    return md_table(["Variant", "clean", "×3", "×10", "noise 0.2", "dropout 0.3", "dropout 0.5"], rows)


def diagnostic_table():
    keep = [r for r in DIAG if r[1] == "0" and (r[0].startswith("DeltaNet, raw") or r[2] == "×10")]
    rows = [[r[0].replace("L2 keys", "unit-length keys"), r[2], r[3], r[5], r[6], r[8], r[9]] for r in keep]
    return md_table(["Variant", "Intensity", "Accuracy", "Finite outputs", 'Predicted "0"', r"Largest $w_t$",
                     r"Steps with $w_t > 2$"], rows) + (
        "\n\nSeeds 1 and 2 show the same pattern. All 36 accuracies in the diagnostic match the runs' own result "
        "files. Source: `diagnose_keys.py`, output in `logs/diagnose_keys.log`.")


# ------------------------------------------------------------------------------------------------ layout

LATEX = [{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}]

THEME = gr.themes.Default(primary_hue="blue", neutral_hue="slate")
CSS = """
.gradio-container { width: 100% !important; max-width: 1120px !important; margin: 0 auto !important; }
#app-head h1 { margin-bottom: 0.25rem; }
#app-head p { color: var(--body-text-color-subdued); margin-top: 0; }
.tab-head h2 { margin-top: 0.5rem; margin-bottom: 0.25rem; }
.tab-head p { font-size: var(--text-lg); color: var(--body-text-color-subdued); }
.block.callout { border-left: 4px solid var(--color-accent) !important; background: var(--background-fill-secondary);
                 border-radius: var(--radius-md); padding: 0.25rem 1rem !important; }
.caption p { font-size: var(--text-sm); color: var(--body-text-color-subdued); margin-top: 0; }
.figure img { background: #fff; border-radius: var(--radius-md); }
.block.md { overflow: visible !important; }  /* inline TeX can be 1px taller than the line box */
.gradio-container .prose li > ul, .gradio-container .prose li > ol { font-size: inherit !important; }
.gradio-container table { font-variant-numeric: tabular-nums; }
.gradio-container td[align="right"], .gradio-container th[align="right"] { text-align: right !important; }
.verdict-badge { display: inline-block; padding: 0 0.6em; border-radius: 999px; font-weight: 700; border: 1px solid; }
.verdict-falsified { color: #b91c1c; background: #fef2f2; border-color: #f87171; }
.dark .verdict-falsified { color: #fca5a5; background: rgba(239, 68, 68, 0.16); border-color: #ef4444; }
.verdict-supported { color: #15803d; background: #f0fdf4; border-color: #4ade80; }
.dark .verdict-supported { color: #86efac; background: rgba(34, 197, 94, 0.16); border-color: #22c55e; }
.nav-row { flex-direction: row !important; flex-wrap: nowrap !important; justify-content: space-between;
           gap: 0.75rem; margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid var(--border-color-primary); }
.nav-row button { flex: 0 1 auto !important; width: auto !important; min-width: 0 !important; white-space: nowrap;
                  overflow: hidden; text-overflow: ellipsis; }
.nav-row .nav-next { margin-left: auto; }
/* Narrow screens: anything wider than the screen scrolls sideways inside its own box, not the whole page. The width:
   100% above and min-width: 0 here stop the layout from growing to the tab bar's width, so Gradio's "..." menu for
   tabs that don't fit can work. */
.gradio-container, .gradio-container > .main, .gradio-container > .main > .wrap, .gradio-container > .main > .wrap > .contain,
.gradio-container .tabs, .gradio-container .tab-container { min-width: 0 !important; }
.gradio-container .katex-display { max-width: 100%; overflow-x: auto; overflow-y: hidden; padding: 0.15em 0; }
.nav-short { display: none !important; }
/* Gradio prefixes custom rules with ".gradio-container ... .contain" and, inside @media, keeps only the prefixed copy,
   so selectors in these blocks must not start with .gradio-container. */
@media (max-width: 820px) {
  .prose table { display: block; width: max-content; max-width: 100%; overflow-x: auto; }
  .prose th, .prose td { word-break: normal !important; overflow-wrap: normal !important; }
}
@media (max-width: 560px) {  /* the long previous/next labels don't fit side by side */
  .nav-row .nav-long { display: none !important; }
  .nav-row .nav-short { display: inline-flex !important; padding-left: 0.75rem; padding-right: 0.75rem; }
}
@media (max-width: 400px) {  /* small phones */
  .nav-row { gap: 0.5rem; }
  .nav-row .nav-short { font-size: var(--text-sm) !important; padding-left: 0.5rem !important; padding-right: 0.5rem !important; }
}
"""

TAB_NAMES = ["Start here", "Claim & results", "Verdict", "Why it happens", "Limitations & reproduce"]
# After switching tabs, scroll back to the top. On Spaces the app runs in an iframe that is resized to its content
# (iframe-resizer), so the parent page has to be scrolled; locally the window itself scrolls.
SCROLL_TOP = """() => {
  try { if (window.parentIFrame) { window.parentIFrame.scrollToOffset(0, 0); } } catch (e) {}
  window.scrollTo({ top: 0, behavior: "smooth" });
}"""


def nav(tabs, i):
    """Previous / next buttons at the end of tab i. On narrow screens the short labels replace the long ones."""
    def go(j, long, short, variant, side):
        for label, size in ((long, "nav-long"), (short, "nav-short")):
            b = gr.Button(label, variant=variant, scale=0, elem_classes=[side, size])
            b.click(lambda: gr.Tabs(selected=j), None, tabs).then(None, None, None, js=SCROLL_TOP)

    with gr.Row(elem_classes="nav-row"):
        if i > 0:
            go(i - 1, f"← Previous: {TAB_NAMES[i - 1]}", f"← {TAB_NAMES[i - 1]}", "secondary", "nav-prev")
        if i < len(TAB_NAMES) - 1:
            go(i + 1, f"Next: {TAB_NAMES[i + 1]} →", f"{TAB_NAMES[i + 1]} →", "primary", "nav-next")


def md(text, elem_classes=None, **kw):
    return gr.Markdown(text, latex_delimiters=LATEX, elem_classes=["md"] + ([elem_classes] if elem_classes else []), **kw)


def figure(value, alt):
    return gr.Image(value, show_label=False, interactive=False, container=False, buttons=["download", "fullscreen"],
                    elem_classes="figure", alt_text=alt)


with gr.Blocks(title="Reproducing EFLA's sMNIST robustness claim") as demo:
    md(HEADER, elem_id="app-head")
    with gr.Tabs() as tabs:
        with gr.Tab(TAB_NAMES[0], id=0):
            md(START_HEAD, elem_classes="tab-head")
            md(START_1)
            figure(fig_overview(), "Accuracy of every trained EFLA and DeltaNet model on clean, 3× brighter, "
                                   "10× brighter and noisy digits, with the paper's values")
            md(START_CAPTION, elem_classes="caption")
            md(START_2)
            md(START_VERDICT, elem_classes="callout")
            md(START_3)
            nav(tabs, 0)

        with gr.Tab(TAB_NAMES[1], id=1):
            md(CLAIM_HEAD, elem_classes="tab-head")
            md(CLAIM_1)
            seeds = gr.CheckboxGroup(SEED_CHOICES, value=[str(s) for s in A.SEEDS], label="Seeds",
                                     info="0–4: decide the verdict · 5–9: post hoc · 43, 44: the authors' seeds")
            init_fig, init_paper, init_per_seed = results_view([str(s) for s in A.SEEDS])
            results_fig = figure(init_fig, "Training loss and test accuracy under intensity scaling, Gaussian noise "
                                           "and pixel dropout for the selected seeds")
            md(CLAIM_CAPTION, elem_classes="caption")
            md("### Paper vs our runs\n\nTest accuracy (%). Selected seeds: mean ± SD.")
            paper_md = md(init_paper)
            md(CLAIM_2)
            with gr.Accordion("Numbers for each selected seed", open=False):
                per_seed_md = md(init_per_seed)
            seeds.change(results_view, seeds, [results_fig, paper_md, per_seed_md])
            nav(tabs, 1)

        with gr.Tab(TAB_NAMES[2], id=2):
            md(VERDICT_HEAD, elem_classes="tab-head")
            md(VERDICT_1)
            figure(str(PLOTS / "gap_per_seed.png"), "EFLA minus DeltaNet accuracy gap per seed at each decision point")
            md(VERDICT_CAPTION, elem_classes="caption")
            md(VERDICT_2)
            with gr.Row():
                buttons = [gr.Button(name, size="sm", variant="secondary") for name in PRESETS]
            with gr.Row():
                seed_set = gr.Radio(list(SEED_SETS), value=REG_SEEDS, label="Seeds")
                point_set = gr.Radio(list(POINT_SETS), value=REG_POINTS, label="Decision points")
            with gr.Row():
                min_gap = gr.Slider(0, 30, value=15, step=0.5, label="Minimum mean gap (points)")
                spread_rule = gr.Radio(SPREAD, value=SPREAD[0], label="Gap must clear the seed-to-seed spread, read as")
                k = gr.Slider(0, 3, value=2, step=0.1, label="k", info="Used only with “k × larger SD”")
            init_banner, init_table = explore(REG_SEEDS, REG_POINTS, 15, SPREAD[0], 2)
            banner = md(init_banner, elem_classes="callout")
            decision = md(init_table)
            inputs = [seed_set, point_set, min_gap, spread_rule, k]
            for comp in inputs:
                comp.change(explore, inputs, [banner, decision])
            for b, name in zip(buttons, PRESETS):
                b.click(lambda n=name: preset(n), None, [point_set, min_gap, spread_rule, k])
            nav(tabs, 2)

        with gr.Tab(TAB_NAMES[3], id=3):
            md(WHY_HEAD, elem_classes="tab-head")
            md(WHY_1)
            figure(str(PLOTS / "ablation_keys.png"), "Mean accuracy of EFLA and DeltaNet with raw and with "
                                                     "unit-length keys under the three distortions")
            md(WHY_CAPTION, elem_classes="caption")
            md("Test accuracy (%), mean ± SD over seeds 0–2.\n\n" + ablation_table())
            md(WHY_2)
            md(diagnostic_table())
            nav(tabs, 3)

        with gr.Tab(TAB_NAMES[4], id=4):
            md(LIMITS_HEAD, elem_classes="tab-head")
            md(LIMITS)
            nav(tabs, 4)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
