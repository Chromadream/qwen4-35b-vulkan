#!/usr/bin/env bash
# Measure what speculative decoding and the expert cache do to decode speed,
# and write docs/throughput-262k.csv.
#
# The dataset in docs/throughput.csv answers "how much expert cache fits at 1M
# context". This one answers a different question: with speculative decoding on,
# how much does each method accept, and what does the cache have to be before
# verifying a batch of drafts pays for itself.
#
# Two prompt shapes, because the difference between them is the whole finding:
#
#   repetitive  a 481-token prompt made of one sentence repeated. Expert
#               locality and draft acceptance are both high.
#   prose       a 550-token prompt built from this repository's own docs. This
#               is closer to what a chat client sends, and it is where the
#               DFlash2 draft loses.
#
# Usage:
#   scripts/measure-spec.sh                       # the default sweep
#   SPEC_CONFIGS="mtp:6000" scripts/measure-spec.sh
#   SECTIONS=decode scripts/measure-spec.sh       # skip the slower sections
#
# A config entry is <spec>:<cache MiB>, where <spec> is off, mtp, dflash2, or
# dflash2/<n_max> to override the number of drafted tokens.
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

PORT="${PORT:-18199}"
DECODE_TOKENS="${DECODE_TOKENS:-256}"
REPEATS="${REPEATS:-2}"

# The configurations put head to head at the default context.
SPEC_CONFIGS=(${SPEC_CONFIGS:-off:2200 off:6000 mtp:2200 mtp:6000 mtp:6500 dflash2:5000 dflash2/3:5000})

# The configuration used for the prefill ladder and the 1M comparison.
CHOSEN="${CHOSEN:-mtp:6000}"
LEGACY_CTX="${LEGACY_CTX:-1048576}"
LEGACY_CACHE="${LEGACY_CACHE:-3000}"
PREFILL_TOKENS="${PREFILL_TOKENS:-1024 4096 16384 32768}"
SECTIONS="${SECTIONS:-decode ladder legacy}"

CSV="$PROJECT_ROOT/docs/throughput-262k.csv"
WORK="$PROJECT_ROOT/logs"
mkdir -p "$WORK"

# Peak VRAM sampling needs the card with the largest total, the same rule
# scripts/measure-throughput.sh uses.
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
    pids="$(pgrep -x llama-server || true)"
    if [[ -n "$pids" ]]; then
        # shellcheck disable=SC2086
        kill $pids 2>/dev/null || true
        for _ in $(seq 1 40); do
            pgrep -x llama-server >/dev/null || return 0
            sleep 0.5
        done
        # shellcheck disable=SC2086
        kill -9 $pids 2>/dev/null || true
    fi
}
trap kill_server EXIT

# Split "mtp:6000" or "dflash2/3:5000" into SPEC, DRAFT_N_MAX and cache MiB.
parse_config() {
    local entry="$1"
    CONF_SPEC="${entry%%:*}"
    CONF_CACHE="${entry##*:}"
    CONF_NMAX=""
    if [[ "$CONF_SPEC" == */* ]]; then
        CONF_NMAX="${CONF_SPEC##*/}"
        CONF_SPEC="${CONF_SPEC%%/*}"
    fi
}

LOG=""
start_server() {
    local spec="$1" cache="$2" ctx="$3" nmax="${4:-}"
    kill_server
    sleep 3
    LOG="$WORK/spec-${spec//\//}-${cache}-${ctx}.log"
    local env_args=(SPEC="$spec" CTX="$ctx" MOE_CACHE_MIB="$cache")
    if [[ -n "$nmax" ]]; then
        env_args+=(DRAFT_N_MAX="$nmax")
    fi
    env "${env_args[@]}" \
        "$PROJECT_ROOT/scripts/run-llama-server.sh" --port "$PORT" >"$LOG" 2>&1 &

    local deadline=$((SECONDS + 300))
    while ((SECONDS < deadline)); do
        if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            return 0
        fi
        pgrep -x llama-server >/dev/null || return 1
        sleep 1
    done
    return 1
}

# Build the two prompt bodies once, then reuse them as files.
build_prompts() {
    python3 - "$WORK" "$PROJECT_ROOT" <<'PY'
import json
import os
import re
import sys

work, root = sys.argv[1], sys.argv[2]

# Repetitive: one sentence, repeated. This is the shape docs/throughput.csv uses,
# so the two datasets stay comparable.
sentence = "The board has nine cells, and two players alternate until a line completes. "
repetitive = sentence * 32

# Prose: this repository's own reference pages, stripped of code and tables. The
# intent is vocabulary the model has not seen in a loop.
parts = []
for name in ("docs/tuning.md", "docs/throughput.md", "docs/hardware.md"):
    path = os.path.join(root, name)
    if not os.path.exists(path):
        continue
    text = open(path, encoding="utf-8").read()
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"\|.*?\|", "", text)
    parts.append(re.sub(r"\s+", " ", text))
prose = ("Summarize the memory layout described here.\n\n" + " ".join(parts))[:2200]
# A near-empty prompt is not a prose prompt. This happens when the docs cannot be
# found, and it silently turns every prose row into a 10-token measurement.
if len(prose) < 1500:
    sys.exit(f"prose prompt is only {len(prose)} characters; check the docs paths under {root}")

for name, body in (("repetitive", repetitive), ("prose", prose)):
    path = os.path.join(work, f"spec-{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"prompt": body, "n_predict": 256, "temperature": 0.0,
                   "top_k": 1, "cache_prompt": False, "stream": False}, f)
PY
}

# One request against a payload file. Prints
# "prompt_n prefill_tps decode_n decode_tps peak_gib".
measure_payload() {
    local payload="$1"
    local poll="$WORK/spec.vram"
    : >"$poll"
    ( while :; do cat "$VRAM_FILE" >>"$poll" 2>/dev/null || true; sleep 0.3; done ) &
    local poller=$!
    local resp
    resp="$(curl -s --max-time 1800 -H 'Content-Type: application/json' \
        --data-binary "@$payload" "http://127.0.0.1:$PORT/completion" \
        | python3 -c '
import json, sys
try:
    t = json.load(sys.stdin)["timings"]
    print(t["prompt_n"], round(t["prompt_per_second"], 1),
          t["predicted_n"], round(t["predicted_per_second"], 1))
except Exception:
    print("0 0 0 0")
')"
    kill "$poller" 2>/dev/null || true
    wait "$poller" 2>/dev/null || true
    local peak
    peak="$(awk -v b="$(sort -n "$poll" 2>/dev/null | tail -1)" \
        'BEGIN { printf "%.2f", (b == "" ? 0 : b) / 1073741824 }')"
    printf '%s %s\n' "$resp" "$peak"
}

# One request against one of the two built prompts. reuse=true keeps the context
# the previous request left in the slot, so a decode-at-depth figure does not pay
# for a second prefill.
measure_shape() {
    local shape="$1" reuse="${2:-false}"
    local payload="$WORK/spec-$shape.json"
    if [[ "$reuse" == "true" ]]; then
        payload="$WORK/spec-$shape-reuse.json"
        python3 - "$WORK/spec-$shape.json" >"$payload" <<'PY'
import json
import sys
body = json.load(open(sys.argv[1]))
body["cache_prompt"] = True
print(json.dumps(body))
PY
    fi
    measure_payload "$payload"
}

# The acceptance line the server prints per slot, after the requests above.
acceptance() {
    grep -o "draft acceptance = [0-9.]*" "$LOG" 2>/dev/null | tail -1 | awk '{print $4}' || true
}

echo "spec,ctx,expert_cache_mib,prompt,phase,prompt_tokens,prefill_tok_s,decode_tokens,decode_tok_s,peak_vram_gib,acceptance,note" >"$CSV"

build_prompts

# ------------------------------------------------------------------ decode sweep
if [[ "$SECTIONS" == *decode* ]]; then
    for entry in "${SPEC_CONFIGS[@]}"; do
        parse_config "$entry"
        label="${CONF_SPEC}${CONF_NMAX:+/$CONF_NMAX} cache=${CONF_CACHE}MiB"
        if ! start_server "$CONF_SPEC" "$CONF_CACHE" "$CTX" "$CONF_NMAX"; then
            warn "$label failed to start, skipping"
            echo "$CONF_SPEC,$CTX,$CONF_CACHE,-,decode,,,0,0,0,,failed to start" >>"$CSV"
            continue
        fi
        # Discard the first request on each shape: it pays first-touch costs.
        for shape in repetitive prose; do
            measure_shape "$shape" >/dev/null
        done
        for ((rep = 1; rep <= REPEATS; rep++)); do
            for shape in repetitive prose; do
                read -r pn pps dn dps peak < <(measure_shape "$shape")
                acc="$(acceptance)"
                note="repeat $rep"
                # A short prompt_n means the slot reused a prefix, so the prefill
                # column is not a measurement. Decode is unaffected.
                if ((pn < 400)); then
                    note="$note, context reused: prefill not measured"
                fi
                printf '%s,%s,%s,%s,decode,%s,%s,%s,%s,%s,%s,%s\n' \
                    "$CONF_SPEC${CONF_NMAX:+/$CONF_NMAX}" "$CTX" "$CONF_CACHE" "$shape" \
                    "$pn" "$pps" "$dn" "$dps" "$peak" "$acc" "$note" >>"$CSV"
                log "  $label $shape: decode ${dps} tok/s, peak ${peak} GiB${acc:+, acceptance $acc}"
            done
        done
    done
fi

# --------------------------------------------------------------- prefill ladder
if [[ "$SECTIONS" == *ladder* ]]; then
    parse_config "$CHOSEN"
    log "Prefill ladder at $CHOSEN, $CTX context"
    if ! start_server "$CONF_SPEC" "$CONF_CACHE" "$CTX" "$CONF_NMAX"; then
        die "ladder configuration $CHOSEN failed to start"
    fi
    measure_shape prose >/dev/null
    for want in $PREFILL_TOKENS; do
        python3 - "$want" "$WORK/spec-ladder.json" <<'PY'
import json, sys
want = int(sys.argv[1])
sentence = "The board has nine cells, and two players alternate until a line completes. "
print(json.dumps({"prompt": sentence * max(1, want // 16), "n_predict": 8,
                  "temperature": 0.0, "top_k": 1, "cache_prompt": False, "stream": False}),
      file=open(sys.argv[2], "w"))
PY
        read -r pn pps dn dps peak < <(measure_payload "$WORK/spec-ladder.json")
        printf '%s,%s,%s,repetitive,prefill,%s,%s,%s,%s,%s,%s,target %s\n' \
            "$CONF_SPEC" "$CTX" "$CONF_CACHE" "$pn" "$pps" "$dn" "$dps" "$peak" \
            "$(acceptance)" "$want" >>"$CSV"
        log "  ${pn} prompt tokens: prefill ${pps} tok/s, peak ${peak} GiB"
    done
    deepest="${PREFILL_TOKENS##* }"
    read -r pn pps dn dps peak < <(measure_shape prose true)
    printf '%s,%s,%s,prose,decode-at-depth,%s,%s,%s,%s,%s,%s,after %s prompt tokens\n' \
        "$CONF_SPEC" "$CTX" "$CONF_CACHE" "$pn" "$pps" "$dn" "$dps" "$peak" \
        "$(acceptance)" "$deepest" >>"$CSV"
    log "  decode at depth: ${dps} tok/s, prompt_n ${pn}, peak ${peak} GiB"
fi

# ------------------------------------------------------- the 1M reference rows
if [[ "$SECTIONS" == *legacy* ]]; then
    log "Reference rows at $LEGACY_CTX context, cache ${LEGACY_CACHE}MiB"
    for spec in off mtp; do
        if ! start_server "$spec" "$LEGACY_CACHE" "$LEGACY_CTX"; then
            warn "$spec at $LEGACY_CTX failed to start, skipping"
            continue
        fi
        measure_shape prose >/dev/null
        for ((rep = 1; rep <= REPEATS; rep++)); do
            read -r pn pps dn dps peak < <(measure_shape prose)
            acc="$(acceptance)"
            printf '%s,%s,%s,prose,decode,%s,%s,%s,%s,%s,%s,repeat %s\n' \
                "$spec" "$LEGACY_CTX" "$LEGACY_CACHE" "$pn" "$pps" "$dn" "$dps" \
                "$peak" "$acc" "$rep" >>"$CSV"
            log "  $spec at $LEGACY_CTX: decode ${dps} tok/s, peak ${peak} GiB"
        done
    done
fi

kill_server
echo
log "Wrote $CSV"
column -s, -t "$CSV" 2>/dev/null || cat "$CSV"
