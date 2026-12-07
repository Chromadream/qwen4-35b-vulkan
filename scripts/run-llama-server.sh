#!/usr/bin/env bash
# Start llama-server with the Qwen4 configuration.
#
# Extra arguments are passed through, so you can override any setting, for
# example: scripts/run-llama-server.sh -c 32768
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
# layers in VRAM. Measured on this machine at a 481-token prompt, decode tok/s
# and the peak VRAM seen during the run:
#
#   no cache     16.9 tok/s   14.40 GiB
#   1100 MiB     21.3 tok/s   15.46 GiB
#   2200 MiB     31.2 tok/s   14.53 GiB
#   3300 MiB     37.1 tok/s   15.61 GiB
#
# The micro-batch below is the larger lever, and it needs VRAM for compute
# buffers, so the default sits at 2200. That costs about 6 tok/s of decode
# against 3300 and buys the headroom a wide micro-batch requires.
MOE_CACHE_MIB="${MOE_CACHE_MIB:-2200}"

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

moe_cache_args=()
if ((MOE_CACHE_MIB > 0)); then
    moe_cache_args=(--moe-cache-mib "$MOE_CACHE_MIB")
fi

for name in "$FILE_WEIGHTS" "$FILE_NGRAM" "$FILE_MMPROJ"; do
    [[ -f "$MODEL_DIR/$name" ]] || die "missing $MODEL_DIR/$name (run scripts/fetch-models.sh)"
done

log "Starting llama-server"
log "weights: $MODEL_DIR/$FILE_WEIGHTS"
log "shard 2: $MODEL_DIR/$FILE_NGRAM (passed with --ple)"
log "experts of the first $N_CPU_MOE of 40 layers on the CPU, the rest on the GPU"
log "MoE expert cache in VRAM: ${MOE_CACHE_MIB} MiB"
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
    -a "$MODEL_ALIAS" \
    -c 1048576 \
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
