#!/usr/bin/env bash
# Measure what --cache-ram actually buys, and pick a value.
#
# The question: with -np 1, does a second request that extends the first reuse
# the work already done? That is what makes a chat turn cheap, and what makes
# this model usable as a main model instead of a novelty.
#
# Method, for each candidate configuration:
#   1. request A with a long prompt, to fill the slot
#   2. request B with the same prompt plus a short suffix
#   3. read timings.cache_n and timings.prompt_n from request B
#
# cache_n is the number of prompt tokens the server reused. If it is near the
# length of A, reuse works. If it is 0, every turn pays a full prefill.
#
# Usage:
#   scripts/tune-cache-ram.sh                 # sweep the default candidates
#   scripts/tune-cache-ram.sh 0 4096          # specific values
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

PORT="${PORT:-18099}"
BASE_TOKENS="${BASE_TOKENS:-16000}"
SUFFIX_TOKENS="${SUFFIX_TOKENS:-200}"
WORK="$PROJECT_ROOT/logs"
mkdir -p "$WORK"

# Candidates as "cache_mib:checkpoint_min_step", with min step 0 meaning the
# dense checkpoints that llama.cpp's own llama-cpp docs suggest for hybrid
# models.
CANDIDATES=("$@")
if ((${#CANDIDATES[@]} == 0)); then
    CANDIDATES=("0:8192" "4096:8192" "8192:8192" "8192:0" "16384:0")
fi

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
trap kill_server EXIT

start_server() {
    local cache="$1" min_step="$2"
    kill_server
    sleep 3
    local extra=()
    if ((min_step > 0)); then
        extra=(--ctx-checkpoints 32 --checkpoint-min-step "$min_step")
    else
        extra=(--ctx-checkpoints 32 --checkpoint-min-step 0)
    fi
    MOE_CACHE_MIB="${MOE_CACHE_MIB:-3700}" \
    "$PROJECT_ROOT/scripts/run-llama-server.sh" --port "$PORT" \
        --cache-ram "$cache" "${extra[@]}" \
        >"$WORK/cache-$cache-$min_step.log" 2>&1 &
    local deadline=$((SECONDS + 300))
    while ((SECONDS < deadline)); do
        curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        pgrep -f "^$LLAMA_SERVER_BIN" >/dev/null || return 1
        sleep 1
    done
    return 1
}

# Print "cache_n prompt_n prompt_ms decoded_n decoded_tps".
request() {
    local tokens="$1" extra_tokens="$2" payload="$WORK/cache-payload.json"
    python3 - "$tokens" "$extra_tokens" >"$payload" <<'PY'
import json, sys
tokens, extra = int(sys.argv[1]), int(sys.argv[2])
# Roughly four characters per token; the server reports the real count.
filler = "The board has nine cells and two players alternate until a line completes. "
base = filler * max(1, tokens // 16)
suffix = ("Additional user message about reviewing the diff. ") * max(1, extra // 8)
print(json.dumps({
    "prompt": base + suffix if extra else base,
    "n_predict": 4,
    "temperature": 0.0,
    "top_k": 1,
    "cache_prompt": True,
    "stream": False,
}) )
PY
    curl -s --max-time 1800 -H 'Content-Type: application/json' \
        --data-binary "@$payload" "http://127.0.0.1:$PORT/completion" \
        | python3 -c '
import json, sys
try:
    t = json.load(sys.stdin)["timings"]
    print(t.get("cache_n", 0), t["prompt_n"], round(t["prompt_ms"], 1),
          t["predicted_n"], round(t["predicted_per_second"], 1))
except Exception:
    print("-1 0 0 0 0")
'
}

# Two payloads: the base prompt, then base plus a suffix.
prime() {
    local tokens="$1"
    python3 - "$tokens" >"$WORK/prime.json" <<'PY'
import json, sys
tokens = int(sys.argv[1])
filler = "The board has nine cells and two players alternate until a line completes. "
print(json.dumps({"prompt": filler * max(1, tokens // 16), "n_predict": 2,
                  "temperature": 0.0, "top_k": 1, "cache_prompt": True, "stream": False}))
PY
    curl -s --max-time 1800 -H 'Content-Type: application/json' \
        --data-binary "@$WORK/prime.json" "http://127.0.0.1:$PORT/completion" >/dev/null
}

rss_gib() {
    local pid rss
    pid="$(pgrep -f "^$LLAMA_SERVER_BIN" | head -1)"
    rss="$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')"
    awk -v k="${rss:-0}" 'BEGIN { printf "%.2f", k / 1048576 }'
}

printf '%-9s %-11s %-9s %-9s %-10s %-9s %s\n' \
    "cache-ram" "min-step" "cache_n" "prompt_n" "prefill_ms" "RSS GiB" "verdict"
printf '%-9s %-11s %-9s %-9s %-10s %-9s %s\n' \
    "---------" "--------" "-------" "--------" "----------" "-------" "-------"

for spec in "${CANDIDATES[@]}"; do
    cache="${spec%%:*}"
    min_step="${spec##*:}"

    if ! start_server "$cache" "$min_step"; then
        printf '%-9s %-11s %s\n' "$cache" "$min_step" "failed to start"
        continue
    fi

    prime "$BASE_TOKENS"
    read -r cache_n prompt_n prefill_ms _rest < <(request "$BASE_TOKENS" "$SUFFIX_TOKENS")

    if [[ "$cache_n" == "-1" ]]; then
        verdict="request failed"
    elif ((cache_n > BASE_TOKENS / 2)); then
        verdict="reuse works"
    elif ((cache_n > 0)); then
        verdict="partial reuse"
    else
        verdict="NO reuse"
    fi

    printf '%-9s %-11s %-9s %-9s %-10s %-9s %s\n' \
        "$cache" "$min_step" "$cache_n" "$prompt_n" "$prefill_ms" "$(rss_gib)" "$verdict"

    kill_server
    sleep 2
done

echo
log "cache_n is how many prompt tokens were reused; prompt_n is how many were recomputed"
log "RSS is the server's resident memory, which grows with --cache-ram"
