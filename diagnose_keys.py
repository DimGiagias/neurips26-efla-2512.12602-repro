"""Checkpoint diagnostic for the swapped-keys ablation: why does DeltaNet with raw keys collapse to 9.80% under
input-intensity scaling, while EFLA with raw keys does not?

Read-only. Loads saved checkpoints, runs the full MNIST test set at a few intensity scales and prints a markdown
table with, per variant / seed / scale:

  - test accuracy, cross-checked against the accuracy the run itself logged in its JSON file,
  - the share of test images whose logits are all finite, and the share predicted as class 0
    (argmax over all-NaN logits returns index 0; 9.80% of the MNIST test set is class 0),
  - the write strength w = alpha * |k|^2 of every recurrent step (all test images x 784 pixels).

Why w matters: the update S <- S - alpha k (k^T S) + alpha k v^T multiplies the state's component along k by
(1 - w). That component shrinks only while 0 <= w <= 2; with w > 2 it grows, and repeated growth over 784 steps
overflows to inf/NaN.
  DeltaNet: alpha = beta, w = beta * |k|^2  (beta < 1 with L2-normalized keys; unbounded with raw keys)
  EFLA:     alpha = (1 - exp(-beta * |k|^2)) / |k|^2, so w = 1 - exp(-beta * |k|^2) < 1 for any key length

Usage: python diagnose_keys.py [--runs runs] [--seeds 0 1 2] [--scales 1 2 3 10]
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import mnist

# (label, method, key_norm, run dir, JSON name, checkpoint name)
VARIANTS = [
    ("DeltaNet, raw keys (ablation)", "DeltaNet", "raw", "swapped-keys",
     "deltanet_rawkeys_seed{s}.json", "deltanet_gpu0_rawkeys_seed{s}.pt"),
    ("DeltaNet, L2 keys (default)", "DeltaNet", "default", "matched-seeds",
     "deltanet_seed{s}.json", "deltanet_gpu0_seed{s}.pt"),
    ("EFLA, raw keys (default)", "efla", "default", "matched-seeds",
     "efla_seed{s}.json", "efla_gpu0_seed{s}.pt"),
]


def load_model(ckpt, method, key_norm, device):
    # Checkpoints store torch.__version__ (a TorchVersion object): allow that one type, keep weights_only=True.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state = torch.load(ckpt, map_location=device, weights_only=True)
    model = mnist.LinearAttentionClassifier(method, key_norm=key_norm).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, state["extra"]


def write_strength(model, x):
    """w = alpha_t * |k_usage_t|^2 for every step, computed exactly as in LinearAttentionClassifier.forward
    (alpha and k do not depend on the state, so all steps can be computed at once)."""
    h = model.act(model.input_proj(x) + model.pos_emb)
    k = model.k_proj(h)
    beta = torch.sigmoid(model.beta_proj(h))
    if model.method == "efla":
        if model.key_norm == "l2":
            k = F.normalize(k, p=2, dim=-1)
        lam = (k * k).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        alpha = -torch.expm1(-beta * lam) / (lam + 1e-6)
    else:
        if model.key_norm != "raw":
            k = F.normalize(k, p=2, dim=-1)
        alpha = beta
    return (alpha * (k * k).sum(dim=-1, keepdim=True)).squeeze(-1)  # (batch, 784)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0, 3.0, 10.0])
    args = ap.parse_args()
    runs, device = Path(args.runs), "cuda:0"

    mnist.seed_everything(42)  # same backend flags as the runs' test sweeps (cudnn deterministic, no benchmark)
    _, test_loader = mnist.get_mnist_data()
    share0 = (test_loader.dataset.targets == 0).float().mean().item() * 100
    print(f"# Checkpoint diagnostic ({time.strftime('%Y-%m-%dT%H:%M:%S%z')}, torch {torch.__version__}, "
          f"{torch.cuda.get_device_name(0)})\n")
    print(f"Full MNIST test set: {len(test_loader.dataset)} images x {mnist.SEQ_LEN} steps; "
          f"class 0 is {share0:.2f}% of it. w = write strength alpha*|k|^2; a step expands the state when w > 2.\n")
    print("| Variant | Seed | Scale | Accuracy | Same as run JSON | Finite logits | Predicted 0 "
          "| w median | w max | Steps with w > 2 | Images with a step w > 2 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")

    mismatches = 0
    for label, method, key_norm, run_dir, json_name, ckpt_name in VARIANTS:
        for seed in args.seeds:
            logged = json.loads((runs / run_dir / json_name.format(s=seed)).read_text())["tests"]["ood"]
            model, extra = load_model(runs / run_dir / ckpt_name.format(s=seed), method, key_norm, device)
            assert extra.get("seed") == seed, f"checkpoint seed {extra.get('seed')} != {seed}"
            for scale in args.scales:
                correct = total = finite = pred0 = img_expand = 0
                ws = []
                with torch.no_grad():
                    for data, target in test_loader:
                        data, target = data.to(device), target.to(device)
                        x = data * scale  # same modifier as the run's "OOD Intensity" sweep
                        out = model(x)
                        pred = out.argmax(dim=1)
                        correct += (pred == target).sum().item()
                        total += target.size(0)
                        finite += torch.isfinite(out).all(dim=1).sum().item()
                        pred0 += (pred == 0).sum().item()
                        w = write_strength(model, x)
                        img_expand += (w > 2).any(dim=1).sum().item()
                        ws.append(w.flatten().cpu())
                w = torch.cat(ws)
                acc = 100.0 * correct / total
                ref = logged["acc"][logged["param"].index(scale)]
                same = acc == ref
                mismatches += not same
                print(f"| {label} | {seed} | ×{scale:g} | {acc:.2f}% | {'yes' if same else f'no (run: {ref:.2f}%)'} "
                      f"| {100 * finite / total:.1f}% | {100 * pred0 / total:.1f}% | {w.median().item():.3f} "
                      f"| {w.max().item():.3f} | {100 * (w > 2).float().mean().item():.2f}% "
                      f"| {100 * img_expand / total:.1f}% |", flush=True)

    print(f"\nAccuracies that differ from the runs' own JSON: {mismatches}")


if __name__ == "__main__":
    main()
