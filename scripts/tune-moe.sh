#!/usr/bin/env bash
# Sweep --n-cpu-moe values and report peak VRAM and generation speed.
#
# --n-cpu-moe N keeps the routed experts of the first N of 40 layers on the CPU.
# A lower N moves experts to the GPU, which is faster, until VRAM runs out.
#
# The benchmark uses a long prompt so that the prompt-processing buffers are
# allocated at their real size, and it polls VRAM during the run so the reported
# figure is a peak, not an idle reading.
#
# Usage:
#   scripts/tune-moe.sh              # sweep the default list
#   scripts/tune-moe.sh 40 32 28     # sweep specific values
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

VALUES=("$@")
if ((${#VALUES[@]} == 0)); then
    VALUES=(40 36 32 30 28 26 24)
fi

PORT="${PORT:-18099}"
PROMPT_REPEATS="${PROMPT_REPEATS:-120}"
MAX_TOKENS="${MAX_TOKENS:-128}"
# Find the card with the most VRAM, which is the discrete GPU.
find_vram_file() {
    local best="" best_size=0 path size
    for path in /sys/class/drm/card*/device/mem_info_vram_total; do
        [[ -r "$path" ]] || continue
        size="$(cat "$path" 2>/dev/null || echo 0)"
        if ((size > best_size)); then
            best_size=$size
            best="${path%_total}_used"
        fi
    done
    printf '%s' "$best"
}

VRAM_FILE="$(find_vram_file)"
BENCH_DIR="$PROJECT_ROOT/logs"
mkdir -p "$BENCH_DIR"

[[ -n "$VRAM_FILE" && -r "$VRAM_FILE" ]] || die "cannot find a VRAM usage counter under /sys/class/drm"
log "VRAM counter: $VRAM_FILE"

# One request body, reused for every run, so the comparison is fair.
PAYLOAD="$BENCH_DIR/moe-bench.json"
python3 - "$PROMPT_REPEATS" "$MAX_TOKENS" >"$PAYLOAD" <<'PY'
import json
import sys

repeats, max_tokens = int(sys.argv[1]), int(sys.argv[2])
# A repetitive prompt is enough to size the batch buffers, and it keeps the
# prompt-processing comparison stable.
paragraph = (
    "A tic tac toe board has nine cells. Each cell holds a cross, a circle, "
    "or nothing at all. Two players take turns until a line is complete. "
)
print(json.dumps({
    "prompt": paragraph * repeats,
    "n_predict": max_tokens,
    "temperature": 0.0,
    "top_k": 1,
    "cache_prompt": False,
    "stream": False,
}) )
PY

kill_server() {
    local pids
    pids="$(pgrep -f "^$LLAMA_SERVER_BIN" || true)"
    if [[ -n "$pids" ]]; then
        # shellcheck disable=SC2086
        kill $pids 2>/dev/null || true
        for _ in $(seq 1 40); do
            pgrep -f "^$LLAMA_SERVER_BIN" >/dev/null || return 0
            sleep 0.5
        done
        # shellcheck disable=SC2086
        kill -9 $pids 2>/dev/null || true
    fi
}

wait_for_health() {
    local deadline=$((SECONDS + 300))
    while ((SECONDS < deadline)); do
        if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            return 0
        fi
        pgrep -f "^$LLAMA_SERVER_BIN" >/dev/null || return 1
        sleep 1
    done
    return 1
}

trap kill_server EXIT

printf '%-10s %-12s %-12s %-12s %s\n' "n-cpu-moe" "peak VRAM" "prompt t/s" "gen t/s" "result"
printf '%-10s %-12s %-12s %-12s %s\n' "---------" "---------" "----------" "-------" "------"

for value in "${VALUES[@]}"; do
    kill_server
    sleep 2
    logfile="$BENCH_DIR/moe-$value.log"

    N_CPU_MOE="$value" "$PROJECT_ROOT/scripts/run-llama-server.sh" --port "$PORT" \
        >"$logfile" 2>&1 &
    server_pid=$!

    if ! wait_for_health; then
        printf '%-10s %-12s %-12s %-12s %s\n' "$value" "-" "-" "-" "failed to start (see $logfile)"
        kill "$server_pid" 2>/dev/null || true
        continue
    fi

    # Poll VRAM while the request runs, then report the maximum.
    poll_file="$BENCH_DIR/moe-$value.vram"
    : >"$poll_file"
    (
        while :; do
            cat "$VRAM_FILE" 2>/dev/null >>"$poll_file" || true
            sleep 0.3
        done
    ) &
    poller=$!

    response="$(curl -s --max-time 900 -H 'Content-Type: application/json' \
        --data-binary "@$PAYLOAD" "http://127.0.0.1:$PORT/completion" || true)"

    kill "$poller" 2>/dev/null || true
    wait "$poller" 2>/dev/null || true

    peak="$(sort -n "$poll_file" 2>/dev/null | tail -1)"
    [[ -n "$peak" ]] || peak=0

    read -r prompt_ts gen_ts < <(python3 - "$response" <<'PY'
import json
import sys

try:
    data = json.loads(sys.argv[1])
    timings = data.get("timings", {})
    print(timings.get("prompt_per_second", 0), timings.get("predicted_per_second", 0))
except Exception:
    print(0, 0)
PY
)

    if [[ "$prompt_ts" == "0" ]]; then
        result="no timings, see $logfile"
    else
        result="ok"
    fi

    printf '%-10s %-12s %-12s %-12s %s\n' \
        "$value" "$(gib "$peak") GiB" "$prompt_ts" "$gen_ts" "$result"

    kill "$server_pid" 2>/dev/null || true
    kill_server
    sleep 2
done

log "Peak VRAM of the card is $(gib "$(cat "$VRAM_FILE")") GiB right now, after cleanup"
log "Set N_CPU_MOE to the lowest value that kept peak VRAM below 15 GiB"
