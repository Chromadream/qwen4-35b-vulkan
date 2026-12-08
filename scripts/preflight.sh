#!/usr/bin/env bash
# Check that everything the launch command needs is in place.
#
# This script changes nothing. It reports what is missing and stops with a
# non-zero exit when a required item is absent.
set -uo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

failures=0
CTX="${CTX:-262144}"
CACHE_TYPE="${CACHE_TYPE:-q4_0}"

ok()   { printf '  [ ok ] %s\n' "$*"; }
bad()  { printf '  [fail] %s\n' "$*"; failures=$((failures + 1)); }
note() { printf '  [note] %s\n' "$*"; }

log "llama-server binary"
if [[ -x "$LLAMA_SERVER_BIN" ]]; then
    ok "$LLAMA_SERVER_BIN"
else
    bad "missing $LLAMA_SERVER_BIN (run scripts/build-llama.sh)"
fi

log "Vulkan backend"
if command -v vulkaninfo >/dev/null 2>&1; then
    if vulkaninfo --summary >/dev/null 2>&1; then
        while IFS= read -r dev; do
            ok "device: $dev"
        done < <(vulkaninfo --summary 2>/dev/null | awk -F'= ' '/deviceName/ {print $2}')
    else
        bad "vulkaninfo failed to enumerate devices"
    fi
else
    bad "vulkaninfo not found (install vulkan-tools)"
fi

log "Model files"
desc_weights="shard 1, the model weights"
desc_ngram="shard 2, the n-gram table, passed with --ple"
desc_mmproj="multimodal projector"
for pair in "FILE_WEIGHTS|$desc_weights" "FILE_NGRAM|$desc_ngram" "FILE_MMPROJ|$desc_mmproj"; do
    var="${pair%%|*}"
    desc="${pair#*|}"
    name="${!var}"
    path="$MODEL_DIR/$name"
    if [[ ! -f "$path" ]]; then
        bad "missing $name ($desc, run scripts/fetch-models.sh)"
    elif [[ "$(head -c 4 "$path")" != "GGUF" ]]; then
        bad "$name is not a GGUF file ($desc)"
    else
        ok "$name ($(gib "$(stat -c%s "$path")") GiB, $desc)"
    fi
done

log "Speculative decoding: $SPEC"
case "$SPEC" in
    dflash2)
        if [[ ! -f "$MODEL_DIR/$FILE_DRAFT" ]]; then
            bad "missing $MODEL_DIR/$FILE_DRAFT (run scripts/fetch-models.sh)"
        elif [[ "$(head -c 4 "$MODEL_DIR/$FILE_DRAFT")" != "GGUF" ]]; then
            bad "$FILE_DRAFT is not a GGUF file"
        else
            ok "$FILE_DRAFT ($(gib "$(stat -c%s "$MODEL_DIR/$FILE_DRAFT")") GiB, DFlash2 draft)"
        fi
        # The draft context is created at the target's context size, so its KV
        # cache scales with -c: 5120 bytes per token for this draft.
        note "draft KV cache at $CTX tokens: $(gib $((5120 * CTX))) GiB"
        ;;
    mtp)
        ok "the MTP layer in shard 1 needs no extra file"
        ;;
    off)
        note "drafting is off; decode is slower on prompts the draft accepts"
        ;;
    *)
        bad "unknown SPEC=$SPEC (expected dflash2, mtp or off)"
        ;;
esac

log "Memory budget for $CTX tokens"
if command -v python3 >/dev/null 2>&1 && [[ -f "$MODEL_DIR/$FILE_WEIGHTS" ]]; then
    python3 "$PROJECT_ROOT/scripts/kv-budget.py" \
        --model "$MODEL_DIR/$FILE_WEIGHTS" --ctx "$CTX" --cache-type "$CACHE_TYPE" \
        | sed 's/^/  /'
else
    note "skipped: python3 or $FILE_WEIGHTS is missing"
fi

vram_total="$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | sort -n | tail -1)"
[[ -n "${vram_total:-}" ]] && note "GPU VRAM total: $(gib "$vram_total") GiB"
note "system RAM available: $(gib "$(awk '/MemAvailable/ {print $2 * 1024}' /proc/meminfo)") GiB"
note "free disk in models/: $(df -h --output=avail "$MODEL_DIR" | tail -1 | tr -d ' ')"

echo
if ((failures > 0)); then
    die "$failures check(s) failed"
fi
log "Preflight passed. Next: scripts/run-llama-server.sh"
