#!/usr/bin/env bash
# Single entry point: reproduction of the EFLA sequential-MNIST robustness claim (arXiv 2512.12602, Figure 1 top row).
#
#   bash run.sh quick     (default, ~25 min) Retrains the authors' configuration (DeltaNet seed 43, EFLA seed 44)
#                         into runs/quick-check/, then runs `analysis`, which compares it with the saved
#                         runs/authors-seeds/ (bit-identical on the same GPU type and software stack).
#   bash run.sh analysis  (~1 min, no GPU) Tables, verdict, results.json and plots from the saved runs/.
#   bash run.sh full      (~6 h) All 31 training runs from scratch into rerun/ (never touches runs/), then the
#                         checkpoint diagnostic and the analysis on them (rerun/results.json, rerun/plots/).
#
# Needs Linux x86_64 with an NVIDIA GPU (about 5 GB of GPU memory per run, 2 runs in parallel; set PARALLEL=1 to
# run one at a time) and uv (https://docs.astral.sh/uv/). On Windows, run it inside WSL2:
#   wsl -d Ubuntu -- bash run.sh quick
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/efla-2512.12602}"
export PARALLEL="${PARALLEL:-2}"
export LOCK="$HOME/.cache/efla_driver.lock"
MODE="${1:-quick}"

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

analysis() {  # analysis <runs> <plots> <results> <log>
    uv run --locked python analyze.py --runs "$1" --plots "$2" --results "$3" 2>&1 | tee "$4"
    return "${PIPESTATUS[0]}"
}

T0=$(date +%s)
rc=0
case "$MODE" in
    analysis)
        setup
        analysis runs plots results.json logs/analysis.log || rc=1
        ;;
    quick)
        setup gpu
        export RUNS=runs LOGS=logs
        rm -rf runs/quick-check logs/quick-check   # output of an earlier quick run
        printf '%s\n' "DeltaNet 43" "efla 44" | batch quick-check || rc=1
        analysis runs plots results.json logs/analysis.log || rc=1
        ;;
    full)
        setup gpu
        export RUNS=rerun/runs LOGS=rerun/logs
        if [ -e rerun ]; then echo "rerun/ already exists: move or delete it first"; exit 1; fi
        echo "efla 0" | batch smoke || rc=1
        printf '%s\n' "DeltaNet 43" "efla 44" | batch authors-seeds || rc=1
        for s in 0 1 2 3 4; do printf '%s\n' "efla $s" "DeltaNet $s"; done | batch matched-seeds || rc=1
        for s in 0 1 2; do printf '%s\n' "efla $s l2" "DeltaNet $s raw"; done | batch swapped-keys || rc=1
        printf '%s\n' "efla 43" "DeltaNet 44" | batch authors-seeds-swap || rc=1
        for s in 5 6 7 8 9; do printf '%s\n' "efla $s" "DeltaNet $s"; done | batch matched-seeds-posthoc || rc=1
        uv run --locked python diagnose_keys.py --runs rerun/runs 2>&1 | tee rerun/logs/diagnose_keys.log
        [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
        analysis rerun/runs rerun/plots rerun/results.json rerun/logs/analysis.log || rc=1
        ;;
    *)
        echo "usage: bash run.sh [quick|analysis|full]"; exit 2
        ;;
esac
echo "run.sh $MODE finished: exit=$rc, wall clock $(( ($(date +%s) - T0) / 60 )) min"
exit "$rc"
