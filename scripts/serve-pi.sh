#!/usr/bin/env bash
# Start llama-server with a chosen context and drafting mode, then declare the
# same context in Pi's model file so the two cannot disagree.
#
# Pi budgets its compaction against `contextWindow`, and `models.json` is read at
# startup. When the two drifted apart, Pi quietly declared a context the server
# was not running. This script makes the declaration a consequence of the server:
# it reads the context back from the running server's /props endpoint and writes
# that number, not the one that was requested.
#
# Usage:
#   scripts/serve-pi.sh --ctx 512k --mtp on
#   scripts/serve-pi.sh --ctx 262k --mtp off
#   scripts/serve-pi.sh --list
#   scripts/serve-pi.sh --stop
#
# Environment:
#   MODEL_ALIAS   model id to keep in the client configs (default qwen4)
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

MODELS_FILE="${PI_MODELS_FILE:-$HOME/.pi/agent/models.json}"
OPENCODE_JSONC="$PROJECT_ROOT/opencode.jsonc"
PID_FILE="$PROJECT_ROOT/logs/llama-server.pid"
SERVER_LOG="$PROJECT_ROOT/logs/serve-pi.log"

CTX_ARG=""
SPEC_MODE="on"
CACHE_ARG=""
PORT="${PORT:-9931}"
NO_PI=0
UPDATE_OPENCODE=0
FORCE=0
DRY_RUN=0
DO_STOP=0
DO_LIST=0

# The measured exchange rate between context and expert cache. Each row is a
# configuration that was actually run on this machine; docs/tuning.md has the
# rows and the protocol. Peak is the polled VRAM figure, or 0 when unmeasured.
TABLE_CTX=(131072 262144 524288 1048576)
TABLE_CACHE=(6500 6000 4500 3000)
TABLE_PEAK=(0 14.5 15.32 15.79)
TABLE_BASIS=("interpolated" "measured" "measured" "measured")

usage() {
    cat <<'EOF'
Start llama-server for a context and drafting mode, then update Pi's model file.

  --ctx N            context in tokens, or with a k/M suffix where k is 1024.
                     512k is 524288. Note that 262144 is 256k, not 262k.
  --mtp on|off       MTP speculative decoding (default on)
  --cache MiB        expert cache. Default is derived from --ctx, see --list
  --port N           server port (default 9931)
  --models FILE      Pi model file (default ~/.pi/agent/models.json)
  --no-pi            start the server but leave the model file alone
  --update-opencode  also set limit.context in opencode.jsonc, which dirties the repo
  --force            allow a cache size above the measured budget
  --dry-run          print the resolved configuration and stop
  --list             print the measured context and cache pairs
  --stop             stop the server this script started
  -h, --help         this text

The Pi model id is MODEL_ALIAS (default qwen4). It is never renamed, so
/model, Agent({ model: "llamacpp/qwen4" }) and opencode.jsonc keep working.
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --ctx)      CTX_ARG="${2:-}"; shift 2 ;;
        --mtp)      SPEC_MODE="${2:-}"; shift 2 ;;
        --cache)    CACHE_ARG="${2:-}"; shift 2 ;;
        --port)     PORT="${2:-}"; shift 2 ;;
        --models)   MODELS_FILE="${2:-}"; shift 2 ;;
        --no-pi)    NO_PI=1; shift ;;
        --update-opencode) UPDATE_OPENCODE=1; shift ;;
        --force)    FORCE=1; shift ;;
        --dry-run)  DRY_RUN=1; shift ;;
        --list)     DO_LIST=1; shift ;;
        --stop)     DO_STOP=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *)          die "unknown argument: $1 (try --help)" ;;
    esac
done

# 512k becomes 524288. Bare numbers pass through.
parse_ctx() {
    local value="$1"
    case "$value" in
        *[kK]) printf '%s' $(( ${value%[kK]} * 1024 )) ;;
        *[mM]) printf '%s' $(( ${value%[mM]} * 1024 * 1024 )) ;;
        *)     printf '%s' "$value" ;;
    esac
}

# 262144 is 256k, not 262k. The suffix is a power of 1024, so --ctx 262k would
# ask for 268288 tokens, which is a valid but different configuration.
label_suffix() {
    local ctx="$1"
    if (( ctx % 1048576 == 0 )); then printf '%sM' $(( ctx / 1048576 ))
    elif (( ctx % 1024 == 0 )); then printf '%sk' $(( ctx / 1024 ))
    else printf '-'
    fi
}

if (( DO_LIST )); then
    log "Measured context and cache pairs"
    printf '  %-9s %-8s %-12s %-14s %s\n' "tokens" "suffix" "expert cache" "peak VRAM" "basis"
    for i in "${!TABLE_CTX[@]}"; do
        ctx="${TABLE_CTX[$i]}"
        printf '  %-9s %-8s %-12s %-14s %s\n' \
            "$ctx" "$(label_suffix "$ctx")" "${TABLE_CACHE[$i]} MiB" \
            "$([[ "${TABLE_PEAK[$i]}" == "0" ]] && echo "not measured" || echo "${TABLE_PEAK[$i]} GiB")" \
            "${TABLE_BASIS[$i]}"
    done
    echo
    log "Other contexts are interpolated between these, and clamped at the ends."
    log "--ctx takes tokens or a suffix: 262144 and 256k are the same, 262k is not."
    log "Peak VRAM is polled at 0.3 s and moves by up to 0.5 GiB between runs."
    exit 0
fi

[[ "$SPEC_MODE" == "on" || "$SPEC_MODE" == "off" ]] || die "--mtp takes on or off, not '$SPEC_MODE'"
# run-llama-server.sh names the draft, not the boolean.
if [[ "$SPEC_MODE" == "on" ]]; then SPEC_VALUE="mtp"; else SPEC_VALUE="off"; fi
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port takes a number"

server_pids() {
    pgrep -f "^$LLAMA_SERVER_BIN" 2>/dev/null || true
}

stop_server() {
    local pids
    pids="$(server_pids)"
    if [[ -z "$pids" ]]; then
        log "no llama-server is running"
        rm -f "$PID_FILE"
        return 0
    fi
    log "stopping llama-server (pid $pids)"
    # shellcheck disable=SC2086
    kill $pids 2>/dev/null || true
    for _ in $(seq 1 40); do
        [[ -z "$(server_pids)" ]] && { rm -f "$PID_FILE"; log "stopped"; return 0; }
        sleep 0.5
    done
    warn "graceful stop timed out, sending SIGKILL"
    # shellcheck disable=SC2086
    kill -9 $pids 2>/dev/null || true
    rm -f "$PID_FILE"
}

if (( DO_STOP )); then
    stop_server
    log "Pi still declares the old context until you run this script again"
    exit 0
fi

CTX="$(parse_ctx "${CTX_ARG:-262144}")"
[[ "$CTX" =~ ^[0-9]+$ ]] || die "--ctx must be a number of tokens, optionally with a k or M suffix"
(( CTX >= 4096 && CTX <= 1048576 )) || die "--ctx must be between 4096 and 1048576; the model's maximum is 1048576"
(( CTX % 1024 == 0 )) || die "--ctx must be a multiple of 1024"

# Interpolate the cache between the measured pairs, clamped at the ends.
derive_cache() {
    local ctx="$1" i lo_ctx lo_cache hi_ctx hi_cache
    if (( ctx <= TABLE_CTX[0] )); then printf '%s' "${TABLE_CACHE[0]}"; return; fi
    local last=$(( ${#TABLE_CTX[@]} - 1 ))
    if (( ctx >= TABLE_CTX[last] )); then printf '%s' "${TABLE_CACHE[last]}"; return; fi
    for (( i = 0; i < last; i++ )); do
        lo_ctx="${TABLE_CTX[$i]}"; hi_ctx="${TABLE_CTX[$((i + 1))]}"
        if (( ctx >= lo_ctx && ctx <= hi_ctx )); then
            lo_cache="${TABLE_CACHE[$i]}"; hi_cache="${TABLE_CACHE[$((i + 1))]}"
            # Round down to 250 MiB, the granularity the sweeps used.
            printf '%s' $(( (lo_cache + (ctx - lo_ctx) * (hi_cache - lo_cache) / (hi_ctx - lo_ctx)) / 250 * 250 ))
            return
        fi
    done
    printf '%s' "${TABLE_CACHE[last]}"
}

DERIVED_CACHE="$(derive_cache "$CTX")"
CACHE="${CACHE_ARG:-$DERIVED_CACHE}"
[[ "$CACHE" =~ ^[0-9]+$ ]] || die "--cache takes a number of MiB"

# What the expert cache will cost in VRAM, from the nearest measured pair.
NEAREST=0
for i in "${!TABLE_CTX[@]}"; do
    d=$(( CTX - TABLE_CTX[i] )); (( d < 0 )) && d=$(( -d ))
    cur=$(( CTX - TABLE_CTX[NEAREST] )); (( cur < 0 )) && cur=$(( -cur ))
    (( d < cur )) && NEAREST=$i
done
VRAM_TOTAL_RAW="$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | sort -n | tail -1 || echo 0)"
VRAM_TOTAL_GIB="$(awk -v b="${VRAM_TOTAL_RAW:-0}" 'BEGIN { printf "%.2f", b / 1073741824 }')"
if [[ "${TABLE_PEAK[$NEAREST]}" != "0" ]]; then
    PEAK_EST="$(awk -v p="${TABLE_PEAK[$NEAREST]}" -v c="$CACHE" -v dc="${TABLE_CACHE[$NEAREST]}" \
        'BEGIN { printf "%.2f", p + (c - dc) / 1024 }')"
    HEADROOM="$(awk -v t="$VRAM_TOTAL_GIB" -v p="$PEAK_EST" 'BEGIN { printf "%.2f", t - p }')"
else
    PEAK_EST=""
    HEADROOM=""
fi

if [[ -n "$HEADROOM" ]] && (( CACHE > DERIVED_CACHE )); then
    warn "cache ${CACHE} MiB is above the derived ${DERIVED_CACHE} MiB for $CTX tokens"
    warn "estimated peak ${PEAK_EST} GiB of ${VRAM_TOTAL_GIB} GiB VRAM, headroom ${HEADROOM} GiB"
    if (( ! FORCE )) && awk -v h="$HEADROOM" 'BEGIN { exit !(h < 0.35) }'; then
        die "that leaves too little room for the compositor. Pass --force to start anyway."
    fi
fi

# Fail before starting anything if the model file cannot be updated, so a run
# never leaves a server whose context the client does not know about.
if (( ! NO_PI )) && [[ -f "$MODELS_FILE" ]]; then
    python3 - "$MODELS_FILE" <<'PY' || die "$MODELS_FILE is not valid JSON; fix or remove it first"
import json
import sys
try:
    json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    sys.exit(f"{sys.argv[1]}: {exc}")
PY
fi

log "context: $CTX tokens"
log "speculative decoding: $SPEC_MODE$( [[ "$SPEC_MODE" == "on" ]] && echo " (MTP)" )"
log "expert cache: ${CACHE} MiB$( [[ "$CACHE" != "$DERIVED_CACHE" ]] && echo " (derived value is ${DERIVED_CACHE} MiB)" )"
log "port: $PORT"

if (( DRY_RUN )); then
    log "dry run: nothing was started and nothing was written"
    log "would set $MODELS_FILE providers.llamacpp.models[${MODEL_ALIAS:-qwen4}].contextWindow = $CTX"
    exit 0
fi

# ---------------------------------------------------------------- stop and start
PROPS_CTX=""
PROPS_ALIAS=""
if curl -sf --max-time 3 "http://127.0.0.1:$PORT/props" >/dev/null 2>&1; then
    read -r PROPS_CTX PROPS_ALIAS < <(curl -sf --max-time 3 "http://127.0.0.1:$PORT/props" \
        | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
    print(d.get("default_generation_settings", {}).get("n_ctx", 0), d.get("model_alias", "-"))
except Exception:
    print("0 -")
')
    if [[ "$PROPS_CTX" == "$CTX" && "$PROPS_ALIAS" == "${MODEL_ALIAS:-qwen4}" ]]; then
        log "reusing the server already on port $PORT: ${PROPS_CTX} tokens, alias ${PROPS_ALIAS}"
        REUSED=1
    else
        log "port $PORT has ${PROPS_CTX} tokens as '${PROPS_ALIAS}', restarting"
        REUSED=0
    fi
else
    REUSED=0
fi

if [[ "$REUSED" != "1" ]]; then
    stop_server
    mkdir -p "$PROJECT_ROOT/logs"
    log "starting llama-server, log: $SERVER_LOG"
    CTX="$CTX" MOE_CACHE_MIB="$CACHE" SPEC="$SPEC_VALUE" \
        setsid nohup "$PROJECT_ROOT/scripts/run-llama-server.sh" --port "$PORT" \
        >"$SERVER_LOG" 2>&1 < /dev/null &
    disown || true

    deadline=$((SECONDS + 300))
    while (( SECONDS < deadline )); do
        if curl -sf --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            break
        fi
        if [[ -z "$(server_pids)" ]]; then
            tail -25 "$SERVER_LOG" >&2
            die "llama-server exited during startup. See $SERVER_LOG"
        fi
        sleep 2
    done
    curl -sf --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 \
        || die "llama-server did not become healthy within 300 seconds. See $SERVER_LOG"
    server_pids | head -1 >"$PID_FILE"
    log "server is up after ${SECONDS} seconds"
fi

# --------------------------------------------------------------- verify /props
# The declaration is only allowed to say what the server says. Read it back.
read -r ACTUAL_CTX ACTUAL_ALIAS ACTUAL_SLOTS < <(curl -sf --max-time 5 "http://127.0.0.1:$PORT/props" \
    | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
    print(d.get("default_generation_settings", {}).get("n_ctx", 0),
          d.get("model_alias", "-"),
          d.get("total_slots", 0))
except Exception as e:
    print("0 - 0")
')
[[ "$ACTUAL_CTX" =~ ^[0-9]+$ ]] || die "could not read the context from /props"
(( ACTUAL_CTX > 0 )) || die "the server reports a context of 0; not writing that to the model file"
[[ "$ACTUAL_ALIAS" == "${MODEL_ALIAS:-qwen4}" ]] \
    || die "the server reports alias '${ACTUAL_ALIAS}', expected '${MODEL_ALIAS:-qwen4}'; not writing it to the model file"
log "server reports ${ACTUAL_CTX} tokens, alias ${ACTUAL_ALIAS}, ${ACTUAL_SLOTS} slot(s)"
if [[ "$ACTUAL_CTX" != "$CTX" ]]; then
    warn "you asked for $CTX tokens and the server runs $ACTUAL_CTX; declaring what the server reports"
    warn "llama.cpp adjusts the context when it fits parameters to the memory budget"
fi

# ---------------------------------------------------------------------- update Pi
if (( NO_PI )); then
    log "leaving $MODELS_FILE alone (--no-pi)"
else
    mkdir -p "$(dirname -- "$MODELS_FILE")"
    python3 - "$MODELS_FILE" "$ACTUAL_CTX" "$PORT" "${MODEL_ALIAS:-qwen4}" <<'PY'
import json
import os
import sys
import tempfile

path, ctx, port, alias = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]

# The documented entry, used when the file or the entry does not exist yet.
# docs/pi.md explains every field.
TEMPLATE = {
    "$schema": "https://pi.dev/schemas/models.schema.json",
    "providers": {
        "llamacpp": {
            "name": "llama.cpp (local Qwen4)",
            "baseUrl": f"http://127.0.0.1:{port}/v1",
            "api": "openai-completions",
            "apiKey": "sk-local-no-auth",
            "compat": {
                "maxTokensField": "max_tokens",
                "thinkingFormat": "openai",
                "supportsReasoningEffort": True,
                "supportsUsageInStreaming": True,
            },
            "models": [],
        }
    },
}
MODEL_TEMPLATE = {
    "id": alias,
    "name": "Qwen4 35B A3B (IQ3_XXS)",
    "input": ["text", "image"],
    "reasoning": True,
    "contextWindow": ctx,
    "maxTokens": 32768,
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    "samplingParams": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "thinkingLevelMap": {
        "off": "off", "minimal": "low", "low": "low",
        "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh",
    },
}

if os.path.exists(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        sys.exit(f"{path} is not valid JSON ({exc}); refusing to overwrite it")
    created = False
else:
    data = TEMPLATE
    created = True

providers = data.setdefault("providers", {})
provider = providers.setdefault("llamacpp", TEMPLATE["providers"]["llamacpp"])
models = provider.setdefault("models", [])

entry = next((m for m in models if m.get("id") == alias), None)
if entry is None:
    entry = dict(MODEL_TEMPLATE)
    models.append(entry)

old_ctx = entry.get("contextWindow")
old_url = provider.get("baseUrl")
entry["contextWindow"] = ctx
provider["baseUrl"] = f"http://127.0.0.1:{port}/v1"

if not created and old_ctx == ctx and old_url == provider["baseUrl"]:
    print(f"  {path}: already declares {ctx} tokens on port {port}, unchanged")
    sys.exit(0)

# Write beside the target, then replace, so an interrupted run cannot truncate
# the file Pi reads at startup.
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".models.", suffix=".json")
try:
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    if not created:
        os.replace(path, path + ".bak")
    os.replace(tmp, path)
except BaseException:
    if os.path.exists(tmp):
        os.unlink(tmp)
    raise

if created:
    print(f"  {path}: created")
    print(f"  providers.llamacpp.models[{alias}]: {ctx} tokens on port {port}")
else:
    print(f"  {path}: updated")
    print(f"  providers.llamacpp.models[{alias}].contextWindow: {old_ctx} -> {ctx}")
    if old_url and old_url != provider["baseUrl"]:
        print(f"  providers.llamacpp.baseUrl: {old_url} -> {provider['baseUrl']}")
    print(f"  previous file kept at {path}.bak")
PY
fi

# ------------------------------------------------------------ optional OpenCode
if (( UPDATE_OPENCODE )); then
    if [[ -f "$OPENCODE_JSONC" ]]; then
        python3 - "$OPENCODE_JSONC" "$ACTUAL_CTX" <<'PY'
import json
import re
import sys

path, ctx = sys.argv[1], int(sys.argv[2])
text = open(path, encoding="utf-8").read()
# opencode.jsonc has comments, so it is rewritten by substitution rather than
# parsed and dumped, which would discard them.
new, n = re.subn(r'("context"\s*:\s*)\d+', lambda m: m.group(1) + str(ctx), text, count=1)
if n == 0:
    sys.exit(f"no \"context\" key found in {path}")
if new != text:
    open(path, "w", encoding="utf-8").write(new)
    print(f"  {path}: limit.context set to {ctx}")
else:
    print(f"  {path}: limit.context already {ctx}")
PY
    else
        warn "no $OPENCODE_JSONC to update"
    fi
fi

# ------------------------------------------------------------------------ report
sleep 2
vram_now="$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1 || echo 0)"
awk -v v="${vram_now:-0}" -v t="$VRAM_TOTAL_GIB" 'BEGIN { printf "==> VRAM in use: %.2f GiB of %s GiB (idle reading, not a peak)\n", v/1073741824, t }'
echo
log "server:  http://127.0.0.1:$PORT/v1   model: llamacpp/${MODEL_ALIAS:-qwen4}"
(( NO_PI )) || log "If a Pi session was already open, run /reload so it picks up the new context."
log "Check with: curl -s http://127.0.0.1:$PORT/props | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d[\"default_generation_settings\"][\"n_ctx\"])'"
log "Stop with:  scripts/serve-pi.sh --stop"
