# Reproducing EFLA's sequential-MNIST robustness claim (arXiv 2512.12602)

> **Status: work in progress.** The verdict, results and plots will be added once the runs are done.

## Scope

This repository tests **one** claim from *Exact Flow Linear Attention: Exact Solution from Continuous-Time
Dynamics* (Lei, Zhang, Poria; arXiv [2512.12602](https://arxiv.org/abs/2512.12602), title as on arXiv v5,
2026-09-28). The claim is the pixel-level sequential-MNIST robustness comparison between EFLA and DeltaNet in
Figure 1, top row (page 7). **We do not test the paper's 340M and 1.3B language-model results.**

The authors' code repository uses a different title for the same paper, *Error-Free Linear Attention is a Free
Lunch: Exact Solution from Continuous-Time Dynamics*.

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

## Changes to upstream `mnist.py`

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

## Runs

| Name | Seeds | Purpose | Used for the verdict |
|---|---|---|---|
| `smoke` | EFLA 0 | Timing and GPU-memory check | No |
| `authors-seeds` | DeltaNet 43, EFLA 44 | The authors' own configuration (upstream seeds = 42 + GPU index) | No |
| `matched-seeds` | 0, 1, 2, 3, 4 for both methods | Decides the verdict | Yes |
| `swapped-keys` | 0, 1, 2: EFLA with L2-normalized keys, DeltaNet with raw keys | Ablation: is it the EFLA update or the raw keys that gives the robustness? | No, reported separately |

Both methods build the same parameters in the same order and differ only in the recurrent update. With the same
seed they therefore start from identical weights and see the same training batches.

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

## Environment

- [uv](https://docs.astral.sh/uv/) project: `pyproject.toml` plus a pinned `uv.lock` (Python 3.12, torch
  2.11.0+cu128, torchvision 0.26.0+cu128). Linux x86_64 only.
- The CUDA 12.8 wheels include kernels for Blackwell GPUs (sm_120) and run on NVIDIA drivers ≥ 570.
- Tested on an RTX 5060 Ti 16 GB under WSL2 Ubuntu 26.04. The virtual environment is kept on the Linux
  filesystem via `UV_PROJECT_ENVIRONMENT`.

## Usage (single run)

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/efla-2512.12602"   # optional
uv sync --locked
uv run --locked python mnist.py --method efla --seed 0 --out-dir runs/example
```
