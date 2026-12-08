#!/usr/bin/env bash
# Measure prefill and decode throughput and write docs/throughput.csv.
#
# Prefill is the prompt evaluation pass: prompt_n tokens divided by prompt_ms.
# Decode is the generation loop: predicted_n tokens divided by predicted_ms.
# Both come from the timings object that llama-server returns with a response.
#
# Two phases, because they cost very different amounts of time:
#   1. decode sweep, cheap, across several expert configurations
#   2. prefill ladder at the chosen configuration, then decode at depth
#
# Every server start discards one warmup request first. Without that, the first
# request after a load reports up to 35% lower prefill throughput because of
# first-touch costs on the batch and graph buffers.
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

PORT="${PORT:-18099}"
PREFILL_TOKENS="${PREFILL_TOKENS:-1024 4096 16384 32768}"
DECODE_TOKENS="${DECODE_TOKENS:-256}"
REPEATS="${REPEATS:-2}"

# The configuration that fills the spare VRAM, used for the prefill ladder. At
# 262144 context the KV cache is 1.41 GiB, so the cache can be much larger than
# the 1M figures in docs/throughput.csv. See docs/throughput-262k.csv.
LADDER_N="${LADDER_N:-40}"
LADDER_CACHE="${LADDER_CACHE:-6000}"

# Decode sweep participants, as "n_cpu_moe:cache_mib". The values bracket the
# knee at 262144 context: no cache, the old 1M default, and two larger settings.
DECODE_CONFIGS=(${DECODE_CONFIGS:-"40:0" "40:2200" "40:4000" "40:6000"})

# Speculative decoding comes from config/models.env (SPEC) and belongs in
# scripts/measure-spec.sh. This script varies the expert cache only.

# The dataset is named after its context, so the 1M figures stay where the docs
# refer to them.
if ((CTX == 1048576)); then
    CSV="$PROJECT_ROOT/docs/throughput.csv"
else
    CSV="$PROJECT_ROOT/docs/throughput-${CTX}.csv"
fi
WORK="$PROJECT_ROOT/logs"
mkdir -p "$WORK"

VRAM_FILE=""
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
[[ -n "$VRAM_FILE" && -r "$VRAM_FILE" ]] || die "cannot find a VRAM usage counter"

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
    local n="$1" cache="$2"
    kill_server
    sleep 3
    N_CPU_MOE="$n" MOE_CACHE_MIB="$cache" \
        "$PROJECT_ROOT/scripts/run-llama-server.sh" --port "$PORT" \
        >"$WORK/throughput-$n-$cache.log" 2>&1 &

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

# Send one completion and print "prompt_n prompt_per_second predicted_n predicted_per_second".
request() {
    local tokens="$1" predict="$2" cache_prompt="$3"
    local payload="$WORK/payload.json"
    python3 - "$tokens" "$predict" "$cache_prompt" >"$payload" <<'PY'
import json
import sys

tokens, predict, cache_prompt = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "true"
# Roughly four characters per token. The server reports the real count.
sentence = "The board has nine cells, and two players alternate until a line completes. "
body = sentence * max(1, tokens // 16)
print(json.dumps({
    "prompt": body,
    "n_predict": predict,
    "temperature": 0.0,
    "top_k": 1,
    "cache_prompt": cache_prompt,
    "stream": False,
}))
PY
    curl -s --max-time 1800 -H 'Content-Type: application/json' \
        --data-binary "@$payload" "http://127.0.0.1:$PORT/completion" \
        | python3 -c '
import json, sys
try:
    t = json.load(sys.stdin)["timings"]
    print(t["prompt_n"], round(t["prompt_per_second"], 1),
          t["predicted_n"], round(t["predicted_per_second"], 1))
except Exception:
    print("0 0 0 0")
'
}

# One request, with VRAM polled throughout so the figure is a peak rather than
# an idle reading. Prints "prompt_n prefill_tps decode_n decode_tps peak_gib".
measure() {
    local tokens="$1" predict="$2" reuse="${3:-false}"
    local poll="$WORK/throughput.vram" resp peak
    : >"$poll"
    ( while :; do cat "$VRAM_FILE" >>"$poll" 2>/dev/null || true; sleep 0.3; done ) &
    local poller=$!
    resp="$(request "$tokens" "$predict" "$reuse")"
    kill "$poller" 2>/dev/null || true
    wait "$poller" 2>/dev/null || true
    peak="$(awk -v b="$(sort -n "$poll" 2>/dev/null | tail -1)" \
        'BEGIN { printf "%.2f", (b == "" ? 0 : b) / 1073741824 }')"
    printf '%s %s\n' "$resp" "$peak"
}

echo "config,phase,prompt_tokens,prefill_tok_s,decode_tokens,decode_tok_s,peak_vram_gib,note" >"$CSV"

# ---------------------------------------------------------------- decode sweep
log "Phase 1: decode sweep across ${#DECODE_CONFIGS[@]} configurations"
for spec in "${DECODE_CONFIGS[@]}"; do
    n="${spec%%:*}"
    cache="${spec##*:}"
    label="n-cpu-moe=${n} cache=${cache}MiB"

    if ! start_server "$n" "$cache"; then
        warn "$label failed to start, skipping"
        echo "$label,decode,,,0,0,0,failed to start" >>"$CSV"
        continue
    fi

    # Discard the first request: it pays first-touch costs.
    request 512 "$DECODE_TOKENS" false >/dev/null

    for ((rep = 1; rep <= REPEATS; rep++)); do
        read -r pn pps dn dps peak < <(measure 512 "$DECODE_TOKENS")
        printf '%s,decode,%s,%s,%s,%s,%s,repeat %s\n' \
            "$label" "$pn" "$pps" "$dn" "$dps" "$peak" "$rep" >>"$CSV"
        log "  $label repeat $rep: decode ${dps} tok/s, peak ${peak} GiB"
    done
done

# --------------------------------------------------------------- prefill ladder
log "Phase 2: prefill ladder at n-cpu-moe=${LADDER_N}, cache=${LADDER_CACHE}MiB"
if ! start_server "$LADDER_N" "$LADDER_CACHE"; then
    die "ladder configuration failed to start"
fi
label="n-cpu-moe=${LADDER_N} cache=${LADDER_CACHE}MiB"

# Discard the warmup.
request 512 8 false >/dev/null

for want in $PREFILL_TOKENS; do
    read -r pn pps dn dps peak < <(measure "$want" 8)
    printf '%s,prefill,%s,%s,%s,%s,%s,target %s\n' \
        "$label" "$pn" "$pps" "$dn" "$dps" "$peak" "$want" >>"$CSV"
    log "  ${pn} prompt tokens: prefill ${pps} tok/s, peak ${peak} GiB"
done

# Decode at the depth reached by the largest rung. This is the rung whose
# context is already in the cache, so it needs no second prefill.
deepest="${PREFILL_TOKENS##* }"
# reuse=true lets the slot keep the context from the last rung, so this measures
# decode against a populated cache instead of paying a second 32768-token
# prefill. A large prompt_n means the reuse did not happen.
read -r pn pps dn dps peak < <(measure "$deepest" "$DECODE_TOKENS" true)
printf '%s,decode-at-depth,%s,%s,%s,%s,%s,after %s prompt tokens\n' \
    "$label" "$pn" "$pps" "$dn" "$dps" "$peak" "$deepest" >>"$CSV"
log "  decode at depth: ${dps} tok/s, prompt_n ${pn}, peak ${peak} GiB"
if ((pn > 4000)); then
    warn "prompt_n was $pn, so the context was not reused and this figure includes a full prefill"
fi

kill_server
echo
log "Wrote $CSV"
column -s, -t "$CSV" 2>/dev/null || cat "$CSV"
