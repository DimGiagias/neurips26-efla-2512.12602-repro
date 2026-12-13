#!/usr/bin/env bash
# Falsification check for claim 2512.12602/figure-1: the result depends on an unstated choice, the seed.
#
# The authors' mnist.py sets the seed from the GPU index (42 + rank), so Figure 1 shows DeltaNet trained with seed 43
# and EFLA with seed 44, one run each. The seed fixes the initial weights and the order of the training batches, and
# with the same seed both methods start from the same weights and see the same batches. This script swaps the seeds,
# EFLA 43 and DeltaNet 44, with the same code and settings, and prints one table of EFLA's lead over DeltaNet at the
# claim's four points (clean, intensity x3 and x10, noise 0.2) for:
#   the paper's pairing   EFLA 44 vs DeltaNet 43   (runs/authors-seeds)
#   the swapped pairing   EFLA 43 vs DeltaNet 44
#   same-seed pairs       EFLA 43 vs DeltaNet 43, and EFLA 44 vs DeltaNet 44
# next to the paper's values, then a conclusion computed from those numbers.
#
#   bash falsify/seed_swap.sh             (GPU, about 22 min) Retrains EFLA seed 43 and DeltaNet seed 44 into
#                                         runs/seed-swap-check/, with logs in logs/seed-swap-check/ written the same
#                                         way as run.sh, prints the table (also saved to logs/seed-swap-check/report.log)
#                                         and checks whether the retrained runs are bit-identical to the saved
#                                         runs/authors-seeds-swap/.
#   bash falsify/seed_swap.sh --no-train  (CPU, seconds, Python standard library only) The same table from the saved
#                                         runs/authors-seeds/ and runs/authors-seeds-swap/. Writes nothing.
#
# The GPU mode deletes and rewrites only runs/seed-swap-check/ and logs/seed-swap-check/; it never touches the other
# folders in runs/ or logs/. Needs Linux x86_64 with an NVIDIA GPU and uv, like run.sh (on Windows, inside WSL2:
# wsl -d Ubuntu -- bash falsify/seed_swap.sh). The --no-train mode needs only Python 3.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1

case "${1:-}" in
    "") MODE=train ;;
    --no-train) MODE=no-train ;;
    *) echo "usage: bash falsify/seed_swap.sh [--no-train]"; exit 2 ;;
esac
PY="$(command -v python3 || command -v python)" || { echo "Python 3 not found"; exit 1; }

report() {  # report <dir with efla_seed43.json and deltanet_seed44.json> [<saved dir to compare with>]
    "$PY" -I -S - "$@" <<'PY'
"""Prints the seed-swap table and conclusion. Standard library only."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
swap_dir = Path(sys.argv[1])
compare_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
authors_dir = Path("runs/authors-seeds")
POINTS = [("clean", "ood", 1.0), ("×3", "ood", 3.0), ("×10", "ood", 10.0), ("noise 0.2", "noise", 0.2)]
PAPER = {"efla": [92, 58, 45, 59], "deltanet": [92, 23, 20, 19]}  # Figure 1 as quoted in the claim (approximate)
DEFAULT_KEYS = {"efla": "raw", "deltanet": "l2"}


def load(path, method, seed):
    run = json.loads(path.read_text(encoding="utf-8"))
    ok = run["method"].lower() == method and run["seed"] == seed and run.get("keys", DEFAULT_KEYS[method]) == DEFAULT_KEYS[method]
    if not ok:
        sys.exit(f"{path} is not the default {method} run with seed {seed}")
    return run


def acc(run, kind, param):
    t = run["tests"][kind]
    return t["acc"][t["param"].index(param)]


runs = {("efla", 44): load(authors_dir / "efla_seed44.json", "efla", 44),
        ("deltanet", 43): load(authors_dir / "deltanet_seed43.json", "deltanet", 43),
        ("efla", 43): load(swap_dir / "efla_seed43.json", "efla", 43),
        ("deltanet", 44): load(swap_dir / "deltanet_seed44.json", "deltanet", 44)}
PAIRS = [("Paper's pairing: EFLA 44 vs DeltaNet 43", 44, 43), ("Swapped: EFLA 43 vs DeltaNet 44", 43, 44),
         ("Same seed 43: EFLA 43 vs DeltaNet 43", 43, 43), ("Same seed 44: EFLA 44 vs DeltaNet 44", 44, 44)]
rows = [("Paper, Figure 1 (≈, one run per method)", PAPER["efla"], PAPER["deltanet"], "{:.0f}")]
for label, se, sd in PAIRS:
    rows.append((label, [acc(runs["efla", se], k, p) for _, k, p in POINTS],
                 [acc(runs["deltanet", sd], k, p) for _, k, p in POINTS], "{:.1f}"))
# Gaps are rounded to 2 decimals before display, as in analyze.py, so both print the same numbers.
gap = {label: [round(e - d, 2) for e, d in zip(es, ds)] for label, es, ds, _ in rows}

source = "retrained now" if compare_dir else "saved"
print("Claim 2512.12602/figure-1 (sequential MNIST): does EFLA's lead over DeltaNet survive a swap of the seeds?\n")
print("Each cell: EFLA's lead in accuracy points (EFLA vs DeltaNet accuracy, %).")
print(f"EFLA 44 and DeltaNet 43 from {authors_dir}/ (saved); EFLA 43 and DeltaNet 44 from {swap_dir}/ ({source}).\n")
cells = [[label] + [f"{('' if g < 0 else '+') + fmt.format(g)} ({fmt.format(e)} vs {fmt.format(d)})"
                    for g, e, d in zip(gap[label], es, ds)] for label, es, ds, fmt in rows]
head = ["Pairing"] + [name for name, *_ in POINTS]
width = [max(len(r[i]) for r in cells + [head]) for i in range(len(head))]
line = lambda r: "| " + " | ".join(c.ljust(w) for c, w in zip(r, width)) + " |"
print(line(head))
print("|" + "|".join("-" * (w + 2) for w in width) + "|")
for r in cells:
    print(line(r))

# Conclusion, computed: compare the paper's pairing with the swapped one at the claim's three robustness points.
paper_pair, swapped = gap[PAIRS[0][0]], gap[PAIRS[1][0]]
idx = {name: i for i, (name, *_) in enumerate(POINTS)}
robust = ["×3", "×10", "noise 0.2"]
kind = {"×3": "brightness", "×10": "brightness", "noise 0.2": "noise"}
change = lambda n: f"{n}: {paper_pair[idx[n]]:+.1f} → {swapped[idx[n]]:+.1f}"
flipped = [n for n in robust if (paper_pair[idx[n]] > 0) != (swapped[idx[n]] > 0)]
kept = [n for n in robust if n not in flipped]
parts = []
if flipped:
    kinds = " and ".join(sorted({kind[n] for n in flipped}, key=["brightness", "noise"].index))
    parts.append(f"flips which method wins under {kinds} ({', '.join(change(n) for n in flipped)})")
for n in kept:
    leader = "EFLA" if paper_pair[idx[n]] > 0 else "DeltaNet"
    verb = "shrinks" if abs(swapped[idx[n]]) < abs(paper_pair[idx[n]]) else "grows"
    parts.append(f"{verb} {leader}'s lead at {n} ({change(n)})")
clear = lambda g: sum(g[idx[n]] >= 15 for n in robust)
print(f"\nConclusion: swapping only the seeds {' and '.join(parts)}; EFLA leads by 15+ points at "
      f"{clear(paper_pair)} of 3 points with the paper's seeds and at {clear(swapped)} of 3 with them swapped.")

if compare_dir:
    print(f"\nRetrained runs vs the saved {compare_dir}/ (loss curve and all 32 sweep accuracies):")
    for (m, s), name in [(("efla", 43), "EFLA seed 43"), (("deltanet", 44), "DeltaNet seed 44")]:
        a, b = runs[m, s], load(compare_dir / f"{m}_seed{s}.json", m, s)
        diffs = [abs(x - y) for k in b["tests"] for x, y in zip(a["tests"][k]["acc"], b["tests"][k]["acc"])]
        same = a["loss"] == b["loss"] and max(diffs) == 0
        print(f"  {name}: {'bit-identical' if same else 'DIFFERENT'} (max |Δ accuracy| {max(diffs):.2f} pp, "
              f"loss curve {'identical' if a['loss'] == b['loss'] else 'different'}; "
              f"retrained on {a['device_name']}, torch {a['torch']})")
PY
}

if [ "$MODE" = no-train ]; then
    report runs/authors-seeds-swap
    exit $?
fi

# ---- GPU mode. setup, drv, job and batch are the same as in run.sh, so the logs have the same format.
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/efla-2512.12602}"
export PARALLEL="${PARALLEL:-2}"
export LOCK="$HOME/.cache/efla_driver.lock"

setup() {  # setup [gpu]
    command -v uv > /dev/null || { echo "uv not found, see https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
    uv sync --locked || exit 1
    if [ "${1:-}" = gpu ]; then
        uv run --locked python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; \
print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)" || exit 1
    fi
    mkdir -p "$(dirname "$LOCK")"
}

# Driver-log line. Serialized with flock: concurrent appends on some filesystems (e.g. WSL's /mnt drives) can
# overwrite each other.
drv() { ( flock 9; echo "$(date -Is) $*" | tee -a "$DRV" ) 9> "$LOCK"; }
export -f drv

job() {  # job <method> <seed> [key-norm]; uses RUNS, LOGS, NAME, DRV
    local method=$1 seed=$2 keys=${3:-default} rc=1 attempt log s tag
    local args=(--method "$method" --seed "$seed" --out-dir "$RUNS/$NAME")
    tag="${method,,}_seed${seed}"
    if [ "$keys" != default ]; then tag="${method,,}_${keys}keys_seed${seed}"; args+=(--key-norm "$keys"); fi
    for attempt in 1 2; do  # a crashed run is rerun once with the same seed; both logs are kept
        log="$LOGS/$NAME/$tag.log"
        [ "$attempt" -eq 2 ] && log="$LOGS/$NAME/$tag.attempt2.log"
        s=$(date +%s)
        drv "START $tag attempt=$attempt"
        echo "\$ uv run --locked python mnist.py ${args[*]}" > "$log"
        uv run --locked python mnist.py "${args[@]}" >> "$log" 2>&1
        rc=$?
        echo "exit_code=$rc wall_clock_s=$(( $(date +%s) - s ))" >> "$log"
        drv "END   $tag attempt=$attempt exit=$rc wall_clock_s=$(( $(date +%s) - s ))"
        [ "$rc" -eq 0 ] && break
    done
    return "$rc"
}
export -f job

batch() {  # batch <name>; job lines "<method> <seed> [key-norm]" on stdin, PARALLEL at a time
    export NAME=$1 DRV="$LOGS/$1/driver.log"
    local smi="" start rc
    mkdir -p "$LOGS/$NAME" "$RUNS/$NAME"
    : > "$DRV"
    if command -v nvidia-smi > /dev/null; then  # GPU memory/utilisation every 2 s
        drv "baseline GPU memory: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader < /dev/null)"
        nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 2 > "$LOGS/$NAME/nvidia-smi.csv" &
        smi=$!
    fi
    start=$(date +%s)
    drv "$NAME start"
    xargs -P "$PARALLEL" -L 1 bash -c 'job "$@"' _
    rc=$?
    [ -n "$smi" ] && kill "$smi" 2> /dev/null
    drv "$NAME end | xargs_exit=$rc (0 = all runs succeeded) | wall_clock_s=$(( $(date +%s) - start ))"
    return "$rc"
}

T0=$(date +%s)
setup gpu
export RUNS=runs LOGS=logs
rm -rf runs/seed-swap-check logs/seed-swap-check   # output of an earlier run of this script, nothing else
if printf '%s\n' "efla 43" "DeltaNet 44" | batch seed-swap-check; then
    report runs/seed-swap-check runs/authors-seeds-swap 2>&1 | tee logs/seed-swap-check/report.log
    rc=${PIPESTATUS[0]}
else
    echo "A training run failed; see logs/seed-swap-check/."
    rc=1
fi
echo "seed_swap.sh finished: exit=$rc, wall clock $(( ($(date +%s) - T0) / 60 )) min"
exit "$rc"
