# Reproducing EFLA's sequential-MNIST robustness claim (arXiv 2512.12602)

Code, runs, logs and write-up behind the Hugging Face Space
[efla-2512-12602-smnist-repro](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/efla-2512-12602-smnist-repro),
an entry in the NeurIPS 2026 × ML Intern Repro Hackathon (Hugging Face + Gradio).

- **Verdict: falsified** (claim `2512.12602/figure-1`).
- **Interactive explainer:** the [Space's Gradio app](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/efla-2512-12602-smnist-repro).
- **Agent trace:** the full Claude Code session, as a [Hub dataset](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/efla-2512-12602-smnist-repro-agent-trace).
- **Paper:** [arXiv 2512.12602](https://arxiv.org/abs/2512.12602). **Authors' code:** [declare-lab/EFLA](https://github.com/declare-lab/EFLA).

The Space as submitted is commit `ca865fa`. Since then this repository only adds `LICENSE`, `.gitignore` entries and
this README's header and links; the code, runs, logs and results are unchanged.

## Overview

The paper proposes EFLA, a new rule for how a model updates its running memory as it reads its input one piece at a
time, and compares it with an existing rule, DeltaNet. In Figure 1, both read handwritten digits one pixel at a time
and are then tested on distorted digits: made 3 to 10 times brighter, or with noise added. EFLA keeps much more of
its accuracy: 58% vs 23% at 3× brightness, and 59% vs 19% with noise.

How well a training run turns out depends on a random seed, and the paper shows one run per method. With the
authors' seeds we get their numbers within 5 points. Across new seeds, though, DeltaNet varies a lot: at 3×
brightness it scores anywhere from 12% to 90% depending on the seed, and the paper's DeltaNet run was a weak one.
EFLA is still ahead on average, but by the pass mark we fixed before the deciding runs, its lead doesn't stand out
from this seed-to-seed variation at any distortion level. So the claim as stated is **falsified**. EFLA's edge under
noise comes mostly from leaving its keys unnormalized, not from the new update rule. The
[Space's app](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/efla-2512-12602-smnist-repro) walks through
all of this step by step.

Claim `2512.12602/figure-1`, from the NeurIPS 2026 ML Intern Reproductions list:

> On pixel-level sequential MNIST with a d=64 linear-attention classifier and matched learning rate 1e-3, EFLA and
> DeltaNet both reach about 92% clean accuracy. Under input intensity scaling, EFLA keeps about 58% at scale 3 and
> 45% at scale 10, while DeltaNet drops to about 23% and 20%. Under additive Gaussian noise with std 0.2, EFLA keeps
> about 59% and DeltaNet about 19%.

## Verdict: falsified

We applied the hackathon's falsification criterion as [registered](#verdict-rule-registered-2026-12-11-before-the-matched-seeds-runs)
before the deciding runs. **With the authors' own seeds, Figure 1 reproduces within 5 points. Across 5 matched
seeds, however, EFLA's advantage over DeltaNet is within seed-to-seed spread at every decision point, and at
intensity ×7–×10 it is also below 15 points (12.1 at ×10).** Five more seeds, run post hoc, agree at every point.

- **What holds.** Both methods reach about 92% clean. EFLA's mean accuracies are close to the paper's (60.9, 41.3
  and 53.8 against 58, 45 and 59 at ×3, ×10 and noise 0.2). DeltaNet stays near 19% under noise (20.9 ± 3.1), and
  EFLA is ahead under noise in 9 of 10 seeds, by 34.5 points on average.
- **What doesn't hold.** DeltaNet's intensity numbers. It averages 37.6% at ×3 and 29.2% at ×10 (paper: 23 and 20),
  and it varies a lot from seed to seed: seed 7 keeps 90.4% at ×3. At the authors' seed 44, DeltaNet beats EFLA by
  14.7 points at ×3 and 27.7 at ×10. The paper's figure pairs DeltaNet seed 43 with EFLA seed 44, and seed 43 is a
  weak DeltaNet draw.
- **Where it depends on interpretation.** Only the most generous reading of the criterion (spread = 1 SD, only
  the paper's three points, "~15" read as ≥ 12) gives "supported" on seeds 0–4. With seeds 0–9 pooled, that
  reading fails too. See the [sensitivity table](#sensitivity-other-readings-of-the-criterion).
- **Why (ablation, 3 seeds).** EFLA's advantage depends on using raw, unnormalized keys. The noise and dropout
  advantages come from the raw keys alone. Robustness to intensity scaling needs raw keys *and* EFLA's bounded
  update. See [Ablation](#ablation-which-ingredient-gives-the-robustness).

## Falsification

**Problem type: the result depends on an unstated choice, the seed.** The authors' `mnist.py` sets the seed from
the GPU index (42 + rank), so Figure 1 shows a single DeltaNet run with seed 43 and a single EFLA run with seed 44.
The paper doesn't mention seeds. The seed fixes the initial weights and the order of the training batches; with the
same seed, both methods start from the same weights and see the same batches.

[`falsify/seed_swap.sh`](falsify/seed_swap.sh) swaps the two seeds, with the same code and settings. It prints
EFLA's lead at the claim's four points for the paper's pairing, the swapped pairing and the two same-seed pairs,
next to the paper's values, then a conclusion computed from those numbers.

| Command | Time | What it does |
|---|---|---|
| `bash falsify/seed_swap.sh` | 21 min on an RTX 5060 Ti (measured) | Retrains EFLA seed 43 and DeltaNet seed 44 into `runs/seed-swap-check/`, with logs in `logs/seed-swap-check/` in the same format as `run.sh`. Prints the table (also saved as `logs/seed-swap-check/report.log`) and checks whether the retrained runs are bit-identical to the saved `runs/authors-seeds-swap/`. It deletes and rewrites only those two folders. |
| `bash falsify/seed_swap.sh --no-train` | under 1 s, CPU only | The same table and conclusion from the saved runs, using only Python's standard library. Writes nothing. |

The GPU mode needs the same setup as `run.sh` (Linux x86_64, an NVIDIA GPU, uv); `--no-train` needs only Python 3.
On Windows, run either inside WSL2, e.g. `wsl -d Ubuntu -- bash falsify/seed_swap.sh --no-train`.

Expected output of the GPU mode (`logs/seed-swap-check/report.log`). `--no-train` prints the same table and
conclusion; only the line naming the source folder differs, and the bit-identity check at the end is left out.

```text
| Pairing                                 | clean               | ×3                   | ×10                  | noise 0.2            |
|-----------------------------------------|---------------------|----------------------|----------------------|----------------------|
| Paper, Figure 1 (≈, one run per method) | +0 (92 vs 92)       | +35 (58 vs 23)       | +25 (45 vs 20)       | +40 (59 vs 19)       |
| Paper's pairing: EFLA 44 vs DeltaNet 43 | +0.2 (91.7 vs 91.5) | +38.9 (57.7 vs 18.8) | +28.5 (44.9 vs 16.4) | +40.4 (58.7 vs 18.2) |
| Swapped: EFLA 43 vs DeltaNet 44         | +1.8 (92.7 vs 90.9) | -15.6 (56.8 vs 72.3) | -30.0 (42.6 vs 72.6) | +12.2 (35.5 vs 23.3) |
| Same seed 43: EFLA 43 vs DeltaNet 43    | +1.2 (92.7 vs 91.5) | +38.0 (56.8 vs 18.8) | +26.2 (42.6 vs 16.4) | +17.2 (35.5 vs 18.2) |
| Same seed 44: EFLA 44 vs DeltaNet 44    | +0.8 (91.7 vs 90.9) | -14.7 (57.7 vs 72.3) | -27.7 (44.9 vs 72.6) | +35.4 (58.7 vs 23.3) |

Conclusion: swapping only the seeds flips which method wins under brightness (×3: +38.9 → -15.6, ×10: +28.5 → -30.0)
and shrinks EFLA's lead at noise 0.2 (noise 0.2: +40.4 → +12.2); EFLA leads by 15+ points at 3 of 3 points with the
paper's seeds and at 0 of 3 with them swapped.

Retrained runs vs the saved runs/authors-seeds-swap/ (loss curve and all 32 sweep accuracies):
  EFLA seed 43: bit-identical (max |Δ accuracy| 0.00 pp, loss curve identical; ...)
  DeltaNet seed 44: bit-identical (max |Δ accuracy| 0.00 pp, loss curve identical; ...)
```

Each cell is EFLA's lead in points, with EFLA's and DeltaNet's accuracy (%) in brackets. The script also prints a
short header first; here the conclusion is wrapped (it is one line) and the GPU and torch details are cut.

**Tested on 2026-12-13.** GPU mode: 21 min wall clock (DeltaNet 18.3 min and EFLA 21.3 min, run in parallel), both
runs exited with code 0, and both retrained runs are bit-identical to the saved `authors-seeds-swap` runs. Logs are
in `logs/seed-swap-check/`. `--no-train` printed the same table and conclusion in 29 ms. The script runs Python with
`-I -S`, which loads no installed packages, so the table relies on the standard library alone.

The `authors-seeds-swap` runs were added post hoc, so they are not part of the registered verdict, which rests on
seeds 0–4 ([Verdict](#verdict-falsified)). The script is the shortest way to see why one run per method can't
carry the claim.

## Scope

This repository tests **one** claim from *Exact Flow Linear Attention: Exact Solution from Continuous-Time
Dynamics* (Lei, Zhang, Poria; arXiv [2512.12602](https://arxiv.org/abs/2512.12602), title as on arXiv v5,
2026-09-28). The claim is the pixel-level sequential-MNIST robustness comparison between EFLA and DeltaNet in
Figure 1, top row (page 7). **We do not test the paper's 340M and 1.3B language-model results.**

The authors' code repository uses a different title for the same paper, *Error-Free Linear Attention is a Free
Lunch: Exact Solution from Continuous-Time Dynamics*.

## Results

All numbers are test accuracy in %, from [`logs/analysis.log`](logs/analysis.log). Gap = EFLA − DeltaNet, in
percentage points. The same numbers are in machine-readable form in [`results.json`](results.json).

### Paper vs measured

| Method | Point | Paper (≈) | authors-seeds (1 run) | matched-seeds mean ± SD (5 seeds) | per seed 0–4 | consistent |
|---|---|---|---|---|---|---|
| EFLA | clean | 92 | 91.7 | 92.5 ± 0.8 | 92.7 / 91.7 / 92.1 / 92.0 / 93.8 | yes (±5.0) |
| EFLA | intensity ×3 | 58 | 57.7 | 60.9 ± 18.8 | 74.3 / 69.6 / 61.4 / 28.3 / 70.8 | yes (±37.7) |
| EFLA | intensity ×10 | 45 | 44.9 | 41.3 ± 11.3 | 51.6 / 32.0 / 53.2 / 28.1 / 41.6 | yes (±22.6) |
| EFLA | noise std 0.2 | 59 | 58.7 | 53.8 ± 23.0 | 79.8 / 67.7 / 42.4 / 20.6 / 58.5 | yes (±46.0) |
| DeltaNet | clean | 92 | 91.5 | 92.3 ± 0.7 | 92.3 / 92.4 / 92.5 / 91.3 / 93.1 | yes (±5.0) |
| DeltaNet | intensity ×3 | 23 | 18.8 | 37.6 ± 15.4 | 52.0 / 35.6 / 12.1 / 42.6 / 45.7 | yes (±30.8) |
| DeltaNet | intensity ×10 | 20 | 16.4 | 29.2 ± 9.4 | 31.9 / 34.2 / 13.0 / 36.7 / 30.3 | yes (±18.8) |
| DeltaNet | noise std 0.2 | 19 | 18.2 | 20.9 ± 3.1 | 18.7 / 22.1 / 22.2 / 24.7 / 17.0 | yes (±6.1) |

"Consistent" uses the registered tolerance max(5, 2 × SD). Because the spread is large, every paper value is
consistent with our seed average, including DeltaNet's, which our means exceed by 9–15 points.

![Figure 1 top row recreated: training loss, intensity scaling, Gaussian noise and pixel dropout, mean ± SD over seeds 0–4, with the paper's values as diamonds](plots/figure1_top_row.png)

### Registered verdict rule, seeds 0–4

| Point | EFLA mean ± SD | DeltaNet mean ± SD | mean gap | 2 × max SD | EFLA ahead | gap ≥ 15 | gap > 2 × max SD | passes |
|---|---|---|---|---|---|---|---|---|
| intensity ×3 | 60.9 ± 18.8 | 37.6 ± 15.4 | 23.3 | 37.7 | 4/5 | yes | no | **no** |
| intensity ×4 | 54.4 ± 15.1 | 34.1 ± 13.7 | 20.3 | 30.2 | 4/5 | yes | no | **no** |
| intensity ×5 | 50.1 ± 13.4 | 32.6 ± 12.5 | 17.4 | 26.8 | 4/5 | yes | no | **no** |
| intensity ×6 | 47.2 ± 12.7 | 31.7 ± 11.5 | 15.5 | 25.3 | 4/5 | yes | no | **no** |
| intensity ×7 | 45.0 ± 12.0 | 31.0 ± 10.7 | 14.0 | 24.0 | 4/5 | no | no | **no** |
| intensity ×8 | 43.4 ± 11.5 | 30.3 ± 10.0 | 13.1 | 23.0 | 4/5 | no | no | **no** |
| intensity ×9 | 42.2 ± 11.3 | 29.8 ± 9.6 | 12.4 | 22.5 | 3/5 | no | no | **no** |
| intensity ×10 | 41.3 ± 11.3 | 29.2 ± 9.4 | 12.1 | 22.6 | 3/5 | no | no | **no** |
| noise std 0.2 | 53.8 ± 23.0 | 20.9 ± 3.1 | 32.9 | 46.0 | 4/5 | yes | no | **no** |

**Verdict: falsified** (failing points: ×3–×10, noise 0.2). Determinism check: EFLA seed 0 run twice (`smoke` and
`matched-seeds`) gives bit-identical loss curves and accuracies.

![Per-seed EFLA − DeltaNet gap at each decision point: seeds 0–4 filled, post-hoc seeds 5–9 open, with means and the 15-point threshold](plots/gap_per_seed.png)

### Sensitivity: other readings of the criterion

This shows how the result depends on how the criterion's wording is read. **It does not change the verdict.**
Every reading keeps a minimum mean gap and changes how "within seed-to-seed spread" is read. The paired t-test uses
the per-seed gaps (same seed = same initial weights and batch order for both methods).

Seeds 0–4 (the registered data):

| Reading | ×3 | ×10 | noise 0.2 | ×4–×9 | Result |
|---|---|---|---|---|---|
| **Registered:** gap ≥ 15 and gap > 2 × larger SD, at ×3–×10 and noise 0.2 | fail (gap 23.3, 2 × SD 37.7) | fail (gap 12.1, 2 × SD 22.6) | fail (gap 32.9, 2 × SD 46.0) | fail at ×4–×9 | falsified |
| Spread = 1 × larger SD instead of 2 | pass (gap 23.3, SD 18.8) | fail (gap 12.1, SD 11.3) | pass (gap 32.9, SD 23.0) | fail at ×7–×9 | **falsified** |
| Spread = paired t-test: gap ≥ 15 and the 95% CI of the mean gap excludes 0 | fail (gap 23.3, CI -5.9 to 52.4) | fail (gap 12.1, CI -11.8 to 36.0) | pass (gap 32.9, CI 1.5 to 64.3) | fail at ×4–×9 | **falsified** |
| Most generous: 1 × SD, only ×3, ×10 and noise 0.2, "~15" read as ≥ 12 | pass (gap 23.3, SD 18.8) | pass (gap 12.1, SD 11.3) | pass (gap 32.9, SD 23.0) | not used | **supported** |

Seeds 0–9 pooled (post hoc):

| Reading | ×3 | ×10 | noise 0.2 | ×4–×9 | Result |
|---|---|---|---|---|---|
| **Registered:** gap ≥ 15 and gap > 2 × larger SD, at ×3–×10 and noise 0.2 | fail (gap 17.6, 2 × SD 41.0) | fail (gap 7.2, 2 × SD 39.5) | fail (gap 34.5, 2 × SD 39.4) | fail at ×4–×9 | falsified |
| Spread = 1 × larger SD instead of 2 | fail (gap 17.6, SD 20.5) | fail (gap 7.2, SD 19.8) | pass (gap 34.5, SD 19.7) | fail at ×4–×9 | **falsified** |
| Spread = paired t-test: gap ≥ 15 and the 95% CI of the mean gap excludes 0 | fail (gap 17.6, CI -0.1 to 35.4) | fail (gap 7.2, CI -12.3 to 26.6) | pass (gap 34.5, CI 21.2 to 47.7) | fail at ×4–×9 | **falsified** |
| Most generous: 1 × SD, only ×3, ×10 and noise 0.2, "~15" read as ≥ 12 | fail (gap 17.6, SD 20.5) | fail (gap 7.2, SD 19.8) | pass (gap 34.5, SD 19.7) | not used | **falsified** |

The noise point passes under every reading except the registered one. Its weakness is EFLA's own spread across
seeds (SD 19.7 to 23.0), not the direction of the gap. The intensity points fail under every reading once seeds
5–9 are added.

### Post-hoc runs

These follow the [post-hoc note](#post-hoc-extension-registered-2026-12-11-after-the-matched-seeds-and-swapped-keys-results-before-these-runs)
registered before the runs. Pooled over seeds 0–9, the registered rule gives **falsified**, and it agrees with the
registered result at every decision point.

| Point | Seeds 0–4: mean gap | Seeds 5–9: mean gap | Seeds 0–9: EFLA mean ± SD | Seeds 0–9: DeltaNet mean ± SD | Seeds 0–9: mean gap | 2 × max SD | EFLA ahead | passes |
|---|---|---|---|---|---|---|---|---|
| intensity ×3 | 23.3 | 12.0 | 64.2 ± 14.1 | 46.5 ± 20.5 | 17.6 | 41.0 | 8/10 | **no** |
| intensity ×4 | 20.3 | 10.2 | 56.4 ± 11.5 | 41.2 ± 20.1 | 15.2 | 40.2 | 8/10 | **no** |
| intensity ×5 | 17.4 | 7.4 | 51.2 ± 10.5 | 38.8 ± 19.9 | 12.4 | 39.7 | 8/10 | **no** |
| intensity ×6 | 15.5 | 5.4 | 47.7 ± 10.3 | 37.3 ± 19.7 | 10.4 | 39.5 | 8/10 | **no** |
| intensity ×7 | 14.0 | 3.8 | 45.1 ± 10.2 | 36.2 ± 19.6 | 8.9 | 39.2 | 8/10 | **no** |
| intensity ×8 | 13.1 | 2.8 | 43.2 ± 10.0 | 35.3 ± 19.6 | 8.0 | 39.2 | 8/10 | **no** |
| intensity ×9 | 12.4 | 2.4 | 41.9 ± 10.0 | 34.5 ± 19.7 | 7.4 | 39.4 | 7/10 | **no** |
| intensity ×10 | 12.1 | 2.2 | 40.9 ± 10.1 | 33.7 ± 19.8 | 7.2 | 39.5 | 7/10 | **no** |
| noise std 0.2 | 32.9 | 36.1 | 56.3 ± 19.7 | 21.9 ± 5.5 | 34.5 | 39.4 | 9/10 | **no** |

The full tables for seeds 5–9 alone are in [`logs/analysis.log`](logs/analysis.log).

Same-seed pairs at the authors' seeds:

| Seed | EFLA clean / ×3 / ×10 / noise 0.2 | DeltaNet clean / ×3 / ×10 / noise 0.2 | gap ×3 | gap ×10 | gap noise 0.2 |
|---|---|---|---|---|---|
| 43 | 92.7 / 56.8 / 42.6 / 35.5 | 91.5 / 18.8 / 16.4 / 18.2 | +38.0 | +26.2 | +17.2 |
| 44 | 91.7 / 57.7 / 44.9 / 58.7 | 90.9 / 72.3 / 72.6 / 23.3 | −14.7 | −27.7 | +35.4 |

The paper's Figure 1 pairs DeltaNet seed 43 with EFLA seed 44 (upstream seed = 42 + GPU index). Taken at the same
seed, the two methods trade places under intensity scaling.

### Ablation: which ingredient gives the robustness?

Upstream, EFLA uses raw keys while DeltaNet L2-normalizes them, so the two methods differ in two ways: the update
rule and the key normalization. The `swapped-keys` runs swap the normalization (EFLA with L2-normalized keys,
DeltaNet with raw keys, seeds 0–2), using the opt-in `--key-norm` switch. They are reported separately and do not
change the verdict. Default variants below are the `matched-seeds` runs with the same seeds.

| Variant | clean | ×3 | ×10 | noise 0.2 | dropout 0.3 | dropout 0.5 |
|---|---|---|---|---|---|---|
| EFLA, raw keys (default) | 92.2 ± 0.5 | 68.5 ± 6.5 | 45.6 ± 11.8 | 63.3 ± 19.0 | 85.4 ± 0.6 | 71.2 ± 0.7 |
| EFLA, L2-normalized keys | 92.1 ± 0.2 | 34.9 ± 19.4 | 28.1 ± 12.9 | 23.4 ± 4.9 | 77.2 ± 4.1 | 52.2 ± 7.5 |
| DeltaNet, L2-normalized keys (default) | 92.4 ± 0.1 | 33.3 ± 20.0 | 26.3 ± 11.6 | 21.0 ± 2.0 | 79.4 ± 4.5 | 56.6 ± 7.4 |
| DeltaNet, raw keys | 91.9 ± 0.2 | 9.8 ± 0.0 | 9.8 ± 0.0 | 69.6 ± 11.4 | 84.7 ± 1.7 | 71.6 ± 2.5 |

![Ablation: mean accuracy over seeds 0–2 under intensity scaling, Gaussian noise and pixel dropout for EFLA and DeltaNet, each with raw and with L2-normalized keys](plots/ablation_keys.png)

- **With L2-normalized keys, EFLA behaves like DeltaNet**, seed by seed. With unit-length keys, EFLA's step size
  1 − e<sup>−β</sup> is just a squashed version of DeltaNet's β.
- **The ablation shows that the noise advantage comes from the raw keys, and so does the dropout advantage.**
  DeltaNet with raw keys matches or beats EFLA under noise (69.6 vs 63.3 at std 0.2) and under dropout (84.7 vs
  85.4 at 0.3, 71.6 vs 71.2 at 0.5), and with L2-normalized keys EFLA falls to DeltaNet's level (noise: 23.4 vs
  21.0; dropout 0.5: 52.2 vs 56.6). The same holds across the whole dropout sweep.
- **Intensity robustness needs raw keys and EFLA's update together.** DeltaNet with raw keys trains normally (91.9%
  clean) but collapses at any intensity ×2 or more: 10–11% at ×2, and 9.8% from ×3 on, which is the share of zeros
  in the MNIST test set.

Why DeltaNet with raw keys collapses: each update multiplies the memory's component along the current key by
(1 − w), with write strength w = α‖k‖². The memory grows whenever w > 2. For DeltaNet α = β, so w = β‖k‖² is
unbounded when keys aren't normalized. For EFLA, w = 1 − e<sup>−β‖k‖²</sup> < 1 for any key length. The checkpoint
diagnostic ([`diagnose_keys.py`](diagnose_keys.py), full test set, output in
[`logs/diagnose_keys.log`](logs/diagnose_keys.log)) confirms this. Excerpt for seed 0:

| Variant | Seed | Scale | Accuracy | Same as run JSON | Finite logits | Predicted 0 | w median | w max | Steps with w > 2 | Images with a step w > 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| DeltaNet, raw keys (ablation) | 0 | ×1 | 91.87% | yes | 100.0% | 9.8% | 0.003 | 1.320 | 0.00% | 0.0% |
| DeltaNet, raw keys (ablation) | 0 | ×2 | 11.45% | yes | 18.9% | 81.9% | 0.003 | 6.391 | 11.61% | 100.0% |
| DeltaNet, raw keys (ablation) | 0 | ×3 | 9.85% | yes | 0.2% | 99.8% | 0.003 | 19.049 | 13.88% | 100.0% |
| DeltaNet, raw keys (ablation) | 0 | ×10 | 9.80% | yes | 0.0% | 100.0% | 0.003 | 559.510 | 17.10% | 100.0% |
| DeltaNet, L2 keys (default) | 0 | ×10 | 31.85% | yes | 100.0% | 0.2% | 0.143 | 0.935 | 0.00% | 0.0% |
| EFLA, raw keys (default) | 0 | ×10 | 51.64% | yes | 100.0% | 0.6% | 0.004 | 1.000 | 0.00% | 0.0% |

Seeds 1 and 2 show the same pattern. All 36 accuracies in the diagnostic match the runs' own JSON files exactly.
When every logit is NaN, `argmax` returns class 0, hence the 9.80%.

This matches the note in the upstream EFLA branch of the model, "k_t can be scaled freely": EFLA's exact update
keeps w below 1 for any key length. It also means that the noise and dropout part of Figure 1 mostly compares key
normalizations, not update rules. These are 3 seeds; we did not test this further.

## Limitations

- **Different hardware.** The upstream script trains DeltaNet on `cuda:1` and EFLA on `cuda:2`, one process per
  GPU, so the authors used a machine with at least three GPUs. Their GPU model is not documented. We ran
  everything on one RTX 5060 Ti, with two runs sharing it.
  - Sharing the GPU doesn't change results here: EFLA seed 0 run alone (`smoke`) and next to DeltaNet
    (`matched-seeds`) is bit-identical.
  - A different GPU type, driver or library version does change floating-point results, so we cannot reproduce
    the authors' runs bit for bit. With their seeds, our runs land within 4.2 points of the paper's values.
- **Unknown software stack.** The authors don't document their PyTorch, CUDA or cuDNN versions; we used the stack
  in [Environment](#environment). Another stack can move single runs by a few points. That is small next to the
  seed-to-seed spread we measured (per-method SD up to 23 points), but it means our single-run comparison with the
  figure is approximate.
- **Approximate reference values.** The paper's numbers come from the claim (read from Figure 1) and from one run
  per method, which is what the upstream script produces.
- **Few seeds.** 5 registered seeds plus 5 post hoc. An SD estimated from 5 values is itself uncertain, and the
  5-seed means move noticeably with single outlying seeds (EFLA seed 3, DeltaNet seed 2). Because the spread is
  large, even 10 seeds leave wide confidence intervals (for example −0.1 to 35.4 points for the gap at ×3).
- **Our reading of the criterion.** "~15 points", "several seeds" and "within seed-to-seed spread" are not
  defined precisely. We fixed our reading before the deciding runs: 2 × the larger SD, at every scale from 3 to
  10 and at noise 0.2. The [sensitivity table](#sensitivity-other-readings-of-the-criterion) shows that the most
  generous reading gives "supported" on seeds 0–4.
- **Fixed test-time randomness.** As upstream, the noise and dropout sweeps reseed with 42 before each sweep, so
  every model sees the same noise and the same dropout masks. This makes the comparisons paired, but the
  variation from the noise draw itself is not measured.
- **Training budget as upstream.** One epoch (469 steps at batch size 128), d = 64, lr 1e-3, as in the authors'
  script and the claim. We did not test longer training or other model sizes, which could change how robust
  either method is.
- **Post-hoc and ablation runs are small.** The post-hoc extension was cut from seeds 5–14 to 5–9 after launch
  (see the amendment). The ablation uses 3 seeds, and its explanation rests on one diagnostic. We did not
  investigate why DeltaNet with L2-normalized keys varies so much between seeds.
- **Scope.** Only Figure 1, top row (sequential MNIST). We do not test the language-model results or any other
  experiment in the paper.
- **Tooling tested on one machine.** `run.sh quick` and `run.sh analysis` were tested here, under WSL2 rather than
  native Linux. `run.sh full` was not run end to end: the runs in this repository were launched batch by batch by
  earlier scripts that ran the same `mnist.py` commands.

## Reproduce

`run.sh` is the single entry point. It sets up the locked environment with uv, checks for a GPU, and writes logs
the same way as the runs in this repository (one log per run, a driver log, GPU memory every 2 s, a failed run
retried once with the same seed).

| Command | Time on an RTX 5060 Ti | What it does |
|---|---|---|
| `bash run.sh quick` (default) | 21 min (measured) | Retrains the authors' configuration (DeltaNet seed 43, EFLA seed 44) into `runs/quick-check/`, compares it with the saved `runs/authors-seeds/`, then runs `analysis`. |
| `bash run.sh analysis` | under 1 min, no GPU | All tables, the verdict, `results.json` and the plots from the saved `runs/`. |
| `bash run.sh full` | about 6 h | All 31 training runs from scratch into `rerun/` (the saved `runs/` are not touched), then the checkpoint diagnostic and the analysis (`rerun/results.json`, `rerun/plots/`). |

- On Windows, run it inside WSL2 from the project folder: `wsl -d Ubuntu -- bash run.sh quick`.
- Each run needs about 5 GB of GPU memory; by default two run in parallel. Set `PARALLEL=1` to run one at a time.
- The "about 6 h" for `full` is the sum of the measured times of the batches as they were run here (smoke 14.5,
  authors-seeds 25.2, matched-seeds 106.7, swapped-keys 65.7, authors-seeds-swap 21.6, matched-seeds-posthoc
  105.1, diagnostic 7.5 min). `run.sh full` runs the same batches but was not itself run end to end.
- On this machine, repeated runs are bit-identical (EFLA seed 0 run twice, and the quick check below). On other GPUs
  or software versions, expect small differences; `quick` reports the largest one.

### Quick check

Tested with `bash run.sh quick` on 2026-12-11: 21 min, both runs exited with code 0, and both match the saved
`authors-seeds` runs bit for bit (same loss curve and all 32 sweep accuracies). Logs are in `logs/quick-check/`.

| Run | clean | ×3 | ×10 | noise 0.2 | paper (≈) | identical to `authors-seeds` | max \|Δ accuracy\| |
|---|---|---|---|---|---|---|---|
| DeltaNet seed 43 | 91.49 | 18.79 | 16.39 | 18.24 | 92 / 23 / 20 / 19 | yes | 0.00 pp |
| EFLA seed 44 | 91.65 | 57.70 | 44.88 | 58.67 | 92 / 58 / 45 / 59 | yes | 0.00 pp |

## Runs

| Name | Seeds | Purpose | Used for the verdict |
|---|---|---|---|
| `smoke` | EFLA 0 | Timing and GPU-memory check | No |
| `authors-seeds` | DeltaNet 43, EFLA 44 | The authors' own configuration (upstream seeds = 42 + GPU index) | No |
| `matched-seeds` | 0, 1, 2, 3, 4 for both methods | Decides the verdict | Yes |
| `swapped-keys` | 0, 1, 2: EFLA with L2-normalized keys, DeltaNet with raw keys | Ablation: is it the EFLA update or the raw keys that gives the robustness? | No, reported separately |
| `matched-seeds-posthoc` | 5–9 for both methods | Post-hoc check: are the 5-seed gaps and spreads representative? | No, post hoc (see below) |
| `authors-seeds-swap` | EFLA 43, DeltaNet 44 | With `authors-seeds`, gives same-seed pairs at the authors' two seeds | No, post hoc (see below) |
| `quick-check` | DeltaNet 43, EFLA 44 | Written by `run.sh quick`: retrains `authors-seeds` and compares | No |
| `seed-swap-check` | EFLA 43, DeltaNet 44 | Written by `falsify/seed_swap.sh`: retrains `authors-seeds-swap` and compares (see [Falsification](#falsification)) | No |

Both methods build the same parameters in the same order and differ only in the recurrent update. With the same
seed they therefore start from identical weights and see the same training batches.

All 31 training runs behind the results exited with code 0 on the first attempt, so `logs/` contains no failed or
retried runs. The only interrupted log is a first start of the seed-swap check that we stopped on purpose (see the
notes on the logs under [Files](#files)).

## Verdict rule (registered 2026-12-11, before the `matched-seeds` runs)

Official falsification criterion, from the hackathon claim list:

> With matched architecture, training and learning rate, EFLA's accuracy under intensity scaling (scale >= 3) or
> Gaussian noise (std 0.2) is not at least ~15 points higher than DeltaNet's when averaged over several seeds, or
> the gap is within seed-to-seed spread.

How we apply it:

1. **Data.** Only the 10 `matched-seeds` runs count: seeds 0–4, each with both methods. We don't add, drop or
   replace seeds after seeing results. A run that crashes is rerun once with the same seed, and both attempts stay
   in `logs/`.
2. **Decision points.** Intensity scales 3, 4, 5, 6, 7, 8, 9 and 10 (the criterion says "scale >= 3"), plus noise
   std 0.2. The paper gives numbers for three of them: scale 3, scale 10 and noise 0.2.
3. **Gap and spread.** At each decision point and for each seed *s*, gap(*s*) = EFLA accuracy − DeltaNet accuracy.
   The mean gap is the average over the 5 seeds. The spread is the sample standard deviation (n − 1) of accuracy
   across the 5 seeds, computed separately for each method.
4. **A point passes** if both hold:
   - mean gap ≥ 15.0 percentage points, and
   - mean gap > 2 × max(SD<sub>EFLA</sub>, SD<sub>DeltaNet</sub>), meaning the gap is larger than the seed-to-seed
     spread.
5. **Verdict.** The claim is **supported** if every decision point passes. It is **falsified** if any point
   fails, and we name the points that failed.

Also reported, but these do not change the verdict:

- **Consistency with the paper's numbers.** This covers clean, scale 3, scale 10 and noise 0.2, for both methods.
  A paper value counts as consistent if |paper − our mean| ≤ max(5, 2 × our SD). The paper's values are
  approximate, read from a figure, and come from one run per method.
- **Determinism.** EFLA seed 0 also ran as the `smoke` run. We report whether the two runs give identical
  accuracies.

The same rule is written in machine-readable form in [`results.json`](results.json).

## Post-hoc extension (registered 2026-12-11, after the `matched-seeds` and `swapped-keys` results, before these runs)

After seeing the `matched-seeds` results we decided to run more seeds. These runs are **post hoc** and **do not
change the verdict**, which stays tied to seeds 0–4 as registered above.

| Name | Seeds | Runs |
|---|---|---|
| `matched-seeds-posthoc` | 5–9, both methods, same settings as `matched-seeds` (amended, see below) | 10 |
| `authors-seeds-swap` | EFLA 43, DeltaNet 44 | 2 |

Why:

- The 5-seed result leans on two outlying seeds. EFLA seed 3 is not robust, and DeltaNet seed 2 collapses under
  intensity scaling. A standard deviation estimated from 5 values is itself uncertain, and the verdict rule's
  spread condition depends directly on it. More seeds show whether our mean gaps and spreads are representative.
- More seeds cannot make the spread smaller. The SD measures how much single runs differ from each other, and that
  does not shrink as the number of seeds grows. Only the uncertainty of the estimates shrinks.
- Together with `authors-seeds` (DeltaNet 43, EFLA 44), `authors-seeds-swap` gives same-seed EFLA-vs-DeltaNet pairs
  at the authors' own two seeds. This shows whether the paper's single run per method was a typical draw.

What we will report (fixed now, before the runs):

1. The verdict-rule statistics (mean gap, per-method SD, both pass conditions) at the same 9 decision points, for
   seeds 0–9 pooled (n = 10) and for seeds 5–9 alone (n = 5). The alternative readings of the criterion that
   we report next to the verdict are also computed for n = 10.
2. For seeds 43 and 44: EFLA and DeltaNet accuracy, and the gap, at clean, ×3, ×10 and noise 0.2.
3. If the pooled result disagrees with the registered verdict at any decision point, the verdict section says so
   and shows both. The registered verdict is not replaced.
4. Same run rules as `matched-seeds`. No seeds are added, dropped or replaced after seeing these results. A run
   that crashes is rerun once with the same seed, and both attempts stay in `logs/`.

**Amendment (2026-12-11, 14:20, after launch).** This note first said seeds 5–14 and counted them as 10 runs. That
was a counting mistake: seeds 5–14 for both methods is 20 runs, about 4 hours. Once we noticed, we cut the
extension to seeds 5–9, which is the 10 runs the table now shows. The decision was about run time only. At that
point `authors-seeds-swap` and seed 5 of both methods had finished, but no post-hoc accuracies had been looked at.
The job queue was paused at 15:13:51, right after DeltaNet seed 9 started, so no seed 10–14 run was started. The
runs already under way finished normally. Each of these steps is logged in `logs/matched-seeds-posthoc/driver.log`.

## Upstream code

- Repository: <https://github.com/declare-lab/EFLA>, pinned at commit
  [`f188eae5133bb3aa37c441980db5a440db396f05`](https://github.com/declare-lab/EFLA/tree/f188eae5133bb3aa37c441980db5a440db396f05)
  (2026-09-25).
- File used: [`mnist.py` at that commit](https://github.com/declare-lab/EFLA/blob/f188eae5133bb3aa37c441980db5a440db396f05/mnist.py)
  (sha256 `d81d7c00e3547070a10af84c6e503871f517106d51a8ac10eafad3cc4dc959cd`).
- License: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The `mnist.py` here is a modified copy of the
  authors' file. Every change is listed below and marked `# [patch]` in the code.
- Learning-rate history: in the first upstream version of `mnist.py` (commit `6d6590c`, 2025-12-14) EFLA trained at
  lr 3e-3 and DeltaNet at lr 1e-3. Commit `c7250f8` (2026-03-26, "delete the typo") set both to lr 1e-3. The
  pinned commit therefore uses the matched lr 1e-3 stated in the claim.

## Deviations from upstream (`mnist.py` changes)

The model (`LinearAttentionClassifier`), data pipeline, training loop (`train_phase`) and the 32 test sweeps
(`test_phases_all`) are unchanged, apart from the `download` flag and an opt-in key-normalization switch (change 8)
that is off by default.

| # | Upstream | This repo | Why |
|---|---|---|---|
| 1 | One spawned process per method, hard-coded to `cuda:1` (DeltaNet) and `cuda:2` (EFLA) | One process trains and tests one method on `cuda:0`. Pick the GPU with `CUDA_VISIBLE_DEVICES`. | Single-GPU machine |
| 2 | `download=False` for MNIST | `download=True` | Works on a fresh machine |
| 3 | Seed fixed to `42 + GPU index` (DeltaNet 43, EFLA 44) | Required `--seed` and `--method {efla,DeltaNet}` arguments | Several seeds, with the same seeds for both methods |
| 4 | Results saved only as PDF plots plus `checkpoints/{method}_gpu{rank}_final.pt` | One JSON per run with all 32 sweep accuracies, the per-step training loss, timings and peak GPU memory, plus a checkpoint `{method}_gpu0_seed{seed}.pt`, both written to `--out-dir` (default `runs/`) | Machine-readable results, and runs with different seeds don't overwrite each other |
| 5 | Paired DeltaNet-vs-EFLA plots (`parallel_*.pdf`) at the end of the script | Removed. Plots are made from the JSON files in the analysis step. | A single-method process has nothing to pair with |
| 6 | Worker exceptions are caught and printed, and the script exits with code 0 | Exceptions propagate and the script exits non-zero | Failed runs show up as failed in the logs |
| 7 | `./checkpoints/` created at import time | Created only when a run starts, as `--out-dir` | No stray folders |
| 8 | EFLA always uses raw keys and DeltaNet always uses L2-normalized keys | Optional `--key-norm {default,l2,raw}`. `default` keeps the upstream behaviour; we checked it bit for bit against upstream (same initial weights, logits and gradients). Non-default runs get a `_l2keys` / `_rawkeys` suffix in their file names. | Used only for the `swapped-keys` ablation, to see which ingredient drives the robustness |

Inside a run, the call order is the same as in the upstream worker:
`seed_everything(seed)` → data loaders → model initialisation (on CPU) → training → test sweeps → checkpoint.
So `--method DeltaNet --seed 43` and `--method efla --seed 44` reproduce the authors' run configuration (same
initial weights and same training-batch order). GPU arithmetic can still differ across hardware and PyTorch
versions, so results are not expected to match bit for bit.

Hardware and software also differ from the authors'; see [Limitations](#limitations).

## Environment

- [uv](https://docs.astral.sh/uv/) project: `pyproject.toml` plus a pinned `uv.lock`. Linux x86_64 only.
- Python packages: Python 3.12.16, torch 2.11.0+cu128 (CUDA runtime 12.8, cuDNN 9.19.0), torchvision 0.26.0+cu128,
  numpy 2.5.5, matplotlib 3.11.2, tqdm 4.70.1. All 35 run JSON files record the same torch, CUDA and GPU.
- The torch wheel has kernels for sm_75 up to sm_120, so Blackwell GPUs such as the RTX 5060 Ti (compute
  capability 12.0) run natively. NVIDIA's
  [release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) list driver ≥ 570.26 on Linux
  and ≥ 570.65 on Windows for CUDA 12.8. Under WSL2, the Windows driver is the one that counts.
- Machine, checked on 2026-12-11:

  | Component | Version |
  |---|---|
  | GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB |
  | NVIDIA driver | 610.88 (Windows driver 32.0.16.1088; supports CUDA up to 13.3) |
  | Windows | Windows 11 |
  | WSL | 3.0.5.0, kernel 6.18.58.1-microsoft-standard-WSL2 |
  | Linux | Ubuntu 26.04.1 LTS |
  | Tools used by `run.sh` | uv 0.13.13, bash 5.3.9, GNU xargs 4.10.0, flock (util-linux 2.41.3) |

  The driver was the same at setup on 2026-12-09, so all runs used it. Inside WSL, `nvidia-smi` prints its own
  version (610.57.01) next to the driver's ("KMD Version: 610.88").
- The virtual environment is kept on the Linux filesystem via `UV_PROJECT_ENVIRONMENT` (`run.sh` uses
  `~/.venvs/efla-2512.12602` unless it is already set).
- MNIST (about 64 MB) is downloaded into `data/` on the first run and is not part of this repository.

## Agent trace

This reproduction was done with Claude Code. The full session, with every prompt, tool call and output and with
personal data removed, is published as an agent trace:
[Neurips-2026-MLIntern-Repro/efla-2512-12602-smnist-repro-agent-trace](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/efla-2512-12602-smnist-repro-agent-trace).

## Files

| Path | Contents |
|---|---|
| [`mnist.py`](mnist.py) | The authors' script with the changes above |
| [`run.sh`](run.sh) | Single entry point (`quick`, `analysis`, `full`) |
| [`analyze.py`](analyze.py) | Tables, verdict, sensitivity, post-hoc and ablation results, `results.json`, plots |
| [`diagnose_keys.py`](diagnose_keys.py) | Checkpoint diagnostic for the ablation (read-only) |
| [`falsify/seed_swap.sh`](falsify/seed_swap.sh) | Falsification check: the authors' two seeds swapped, retrained on the GPU or read from the saved runs (`--no-train`); see [Falsification](#falsification) |
| [`results.json`](results.json) | Claim, reported values, registered rule, measured values, verdict, entry point, hardware, runtime |
| [`app.py`](app.py), `requirements.txt` | The [Space's](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/efla-2512-12602-smnist-repro) Gradio app: an explanation built from the saved results (read-only, CPU only, nothing is trained) |
| [`LICENSE`](LICENSE) | CC-BY-4.0, see [License](#license) |
| `pyproject.toml`, `uv.lock`, `.python-version` | Locked environment |
| `runs/<name>/` | One JSON per run (all sweep accuracies, loss curve, timings, peak memory) and its checkpoint |
| `logs/<name>/` | One log per run (command, full output, exit code, wall clock), `driver.log` (start, end and exit code of each run) and `nvidia-smi.csv` (GPU memory and utilisation every 2 s) |
| `logs/analysis.log`, `logs/diagnose_keys.log`, `logs/seed-swap-check/report.log` | Output of the analysis, the checkpoint diagnostic and the seed-swap check |
| `plots/` | `figure1_top_row.png`, `gap_per_seed.png`, `ablation_keys.png` |

Notes on the logs:

- In `logs/matched-seeds/driver.log`, two runs appended to the file at the same moment and one line was partly
  overwritten. The file is kept as produced; the per-run logs are complete. Later batches serialize these writes
  with `flock`.
- `logs/smoke/` and `logs/authors-seeds/` use a simpler driver-log format from before `run.sh` existed.
- `logs/matched-seeds-posthoc/driver.log` ends with `xargs_exit=137` because the job queue was stopped on purpose
  after seed 9 (see the amendment above). All 10 runs in it exited with code 0.
- `logs/seed-swap-check-stopped/` is a first start of `falsify/seed_swap.sh` on 2026-12-13. We stopped it after about
  35 s, before either run finished, to fix how the script rounds the gaps (it printed −14.6 for a gap of −14.65, which
  `analyze.py` shows as −14.7), then restarted it. `logs/seed-swap-check/` is from that complete run.

Loading a checkpoint (they store `torch.__version__`, so allow that one type rather than turning off
`weights_only`):

```python
import torch, mnist
with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
    state = torch.load("runs/matched-seeds/efla_gpu0_seed0.pt", weights_only=True)
model = mnist.LinearAttentionClassifier("efla")   # swapped-keys runs: add key_norm="l2" or "raw"
model.load_state_dict(state["model_state_dict"])  # state["extra"] holds the seed and the key normalization
```

## Usage (single run)

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/efla-2512.12602"   # optional
uv sync --locked
uv run --locked python mnist.py --method efla --seed 0 --out-dir runs/example
```

## License

[CC-BY-4.0](LICENSE), the same license as the authors' code. `mnist.py` is a modified copy of their file; see
[Upstream code](#upstream-code) for the source and [Deviations from upstream](#deviations-from-upstream-mnistpy-changes)
for every change.
