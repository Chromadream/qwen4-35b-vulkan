#!/usr/bin/env bash
# Start llama-server with the Qwen4 configuration.
#
# Extra arguments are passed through, so you can override any setting, for
# example: scripts/run-llama-server.sh -c 65536
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

[[ -x "$LLAMA_SERVER_BIN" ]] || die "missing $LLAMA_SERVER_BIN (run scripts/build-llama.sh)"

# Number of layers whose routed experts stay on the CPU. 40 is all 40 model
# layers, so every expert runs on the CPU. Lowering it moves experts to VRAM
# permanently, which is less effective than the GPU cache below.
N_CPU_MOE="${N_CPU_MOE:-40}"

# VRAM set aside to cache recently used MoE experts. Each token uses 8 of 256
# experts per layer, so a cache gets a high hit rate and beats pinning whole
# layers in VRAM. Measured on this machine at a 481-token prompt and 1M context,
# decode tok/s and the peak VRAM seen during the run:
#
#   no cache     16.9 tok/s   14.40 GiB
#   1100 MiB     21.3 tok/s   15.46 GiB
#   2200 MiB     31.2 tok/s   14.53 GiB
#   3300 MiB     37.1 tok/s   15.61 GiB
#
# At 262144 context the KV cache is 1.41 GiB instead of 5.62 GiB, which frees
# about 4 GiB, and the draft model wants that space for the batch it verifies in
# one step. Swept at 262144 with the MTP draft, prose prompt, decode tok/s:
#
#   2200 MiB   23.0 tok/s   10.7 GiB
#   6000 MiB   41.5 tok/s   14.5 GiB
#   6500 MiB   44.0 tok/s   14.4 GiB
#
# The gain from 2200 to 6000 is drafting paying for itself: a verification step
# carries up to 4 tokens with MTP (7 with DFlash2), so the cache has to absorb
# several times the expert traffic of a plain decode step before the extra
# accepted tokens are worth anything.
#
# 6000 is the default: it is within 6% of 6500 with 1.4 GiB free. 6500 measured
# 15.06 GiB in one earlier run, and peak readings carry about half a gigabyte of
# noise from the compositor. docs/throughput-262k.csv has the rows.
MOE_CACHE_MIB="${MOE_CACHE_MIB:-6000}"

# The API reports this name instead of the full path to the GGUF file, which is
# machine-specific. OpenCode's config refers to it as modelID, so a client
# config can be committed to the repository and used on any machine.
MODEL_ALIAS="${MODEL_ALIAS:-qwen4}"

# Micro-batch size for prompt processing. This is the single largest lever on
# time to first token for a chat client. Measured on a 14k-token chat prompt:
#
#   -ub 64      88 tok/s prefill, 30 tok/s decode
#   -ub 512    365 tok/s prefill, 25 tok/s decode
#   -ub 1024   549 tok/s prefill, 27 tok/s decode
#   -ub 2048   720 tok/s prefill, 20 tok/s decode
#
# 1024 is the balance: a Pi first turn drops from about four minutes to under
# forty seconds while decode stays usable. Larger values buy prefill the
# conversation mostly does not need, and cost decode on every token.
UBATCH="${UBATCH:-1024}"

# Speculative decoding. See docs/flags.md:
#
#   mtp      the multi-token-prediction layer inside the weights file proposes 3
#   dflash2  a 395M block-diffusion draft proposes 7 tokens per step
#   off      no speculative decoding
#
# Both add a draft context. llama.cpp creates it at the target's context size, so
# at 262144 tokens the 5-layer DFlash2 draft needs 1.37 GiB of its own KV cache.
# The MTP layer shares the model file and its context, so it costs no extra file
# and only the KV cache of one extra layer.
SPEC="${SPEC:-mtp}"

# KV cache type for the draft context only. bf16 is the default because it is
# what the draft was trained with. q4_0 cuts the draft KV cache by about three
# quarters if VRAM is tight.
DRAFT_CACHE_TYPE="${DRAFT_CACHE_TYPE:-bf16}"

# How many tokens the draft proposes per step. DFlash2 was trained with a block
# of 8, which is one anchor plus 7 proposals, so 7 is the ceiling llama.cpp
# enforces. The MTP layer is trained to propose 3.
case "$SPEC" in
    dflash2) DRAFT_N_MAX="${DRAFT_N_MAX:-7}" ;;
    mtp)     DRAFT_N_MAX="${DRAFT_N_MAX:-3}" ;;
    off)     DRAFT_N_MAX="${DRAFT_N_MAX:-0}" ;;
    *)       die "unknown SPEC=$SPEC (expected dflash2, mtp or off)" ;;
esac

moe_cache_args=()
if ((MOE_CACHE_MIB > 0)); then
    moe_cache_args=(--moe-cache-mib "$MOE_CACHE_MIB")
fi

spec_args=()
case "$SPEC" in
    dflash2)
        [[ -f "$MODEL_DIR/$FILE_DRAFT" ]] || die "missing $MODEL_DIR/$FILE_DRAFT (run scripts/fetch-models.sh)"
        spec_args=(
            -md "$MODEL_DIR/$FILE_DRAFT"
            --spec-type draft-dflash2
            --spec-draft-n-max "$DRAFT_N_MAX"
        )
        if [[ "$DRAFT_CACHE_TYPE" != "bf16" ]]; then
            spec_args+=(
                --spec-draft-type-k "$DRAFT_CACHE_TYPE"
                --spec-draft-type-v "$DRAFT_CACHE_TYPE"
            )
        fi
        ;;
    mtp)
        spec_args=(--spec-type draft-mtp --spec-draft-n-max "$DRAFT_N_MAX")
        ;;
esac

for name in "$FILE_WEIGHTS" "$FILE_NGRAM" "$FILE_MMPROJ"; do
    [[ -f "$MODEL_DIR/$name" ]] || die "missing $MODEL_DIR/$name (run scripts/fetch-models.sh)"
done

log "Starting llama-server"
log "weights: $MODEL_DIR/$FILE_WEIGHTS"
log "shard 2: $MODEL_DIR/$FILE_NGRAM (passed with --ple)"
log "experts of the first $N_CPU_MOE of 40 layers on the CPU, the rest on the GPU"
log "MoE expert cache in VRAM: ${MOE_CACHE_MIB} MiB"
log "context: $CTX tokens"
log "speculative decoding: $SPEC${DRAFT_N_MAX:+ (n_max $DRAFT_N_MAX)}"
log "model name on the API: $MODEL_ALIAS"
log "the server picks its own port, 9931 by default. The log prints the exact URL."
log "pass --port 8080 to pin it"

exec "$LLAMA_SERVER_BIN" \
    -m "$MODEL_DIR/$FILE_WEIGHTS" \
    --ple "$MODEL_DIR/$FILE_NGRAM" \
    --mmproj "$MODEL_DIR/$FILE_MMPROJ" \
    --no-mmproj-offload \
    --load-mode mmap \
    --lazy-mode on \
    --cache-ram 0 \
    -ot "per_layer_token_embd=CPU" \
    -ngl 99 \
    --n-cpu-moe "$N_CPU_MOE" \
    "${moe_cache_args[@]}" \
    "${spec_args[@]}" \
    -a "$MODEL_ALIAS" \
    -c "$CTX" \
    -fa on \
    --jinja \
    -np 1 \
    --cache-type-k q4_0 \
    --cache-type-v q4_0 \
    -b 2048 \
    -ub "$UBATCH" \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 0.0 \
    --repeat-penalty 1.0 \
    --reasoning on \
    "$@"
