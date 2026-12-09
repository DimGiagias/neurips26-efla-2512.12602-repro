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
(`test_phases_all`) are unchanged, apart from the `download` flag.

| # | Upstream | This repo | Why |
|---|---|---|---|
| 1 | One spawned process per method, hard-coded to `cuda:1` (DeltaNet) and `cuda:2` (EFLA) | One process trains and tests one method on `cuda:0`. Pick the GPU with `CUDA_VISIBLE_DEVICES`. | Single-GPU machine |
| 2 | `download=False` for MNIST | `download=True` | Works on a fresh machine |
| 3 | Seed fixed to `42 + GPU index` (DeltaNet 43, EFLA 44) | Required `--seed` and `--method {efla,DeltaNet}` arguments | Several seeds, with the same seeds for both methods |
| 4 | Results saved only as PDF plots plus `checkpoints/{method}_gpu{rank}_final.pt` | One JSON per run with all 32 sweep accuracies, the per-step training loss, timings and peak GPU memory, plus a checkpoint `{method}_gpu0_seed{seed}.pt`, both written to `--out-dir` (default `runs/`) | Machine-readable results, and runs with different seeds don't overwrite each other |
| 5 | Paired DeltaNet-vs-EFLA plots (`parallel_*.pdf`) at the end of the script | Removed. Plots are made from the JSON files in the analysis step. | A single-method process has nothing to pair with |
| 6 | Worker exceptions are caught and printed, and the script exits with code 0 | Exceptions propagate and the script exits non-zero | Failed runs show up as failed in the logs |
| 7 | `./checkpoints/` created at import time | Created only when a run starts, as `--out-dir` | No stray folders |

Inside a run, the call order is the same as in the upstream worker:
`seed_everything(seed)` → data loaders → model initialisation (on CPU) → training → test sweeps → checkpoint.
So `--method DeltaNet --seed 43` and `--method efla --seed 44` reproduce the authors' run configuration (same
initial weights and same training-batch order). GPU arithmetic can still differ across hardware and PyTorch
versions, so results are not expected to match bit for bit.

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
