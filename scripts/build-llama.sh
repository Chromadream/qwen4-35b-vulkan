#!/usr/bin/env bash
# Build llama-server from llama.cpp with the Vulkan backend.
#
# The build goes into vendor/llama.cpp. Nothing is installed system-wide.
# Set JOBS to limit parallelism. Default: all cores.
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

LLAMA_SRC="$PROJECT_ROOT/vendor/llama.cpp"
JOBS="${JOBS:-$(nproc)}"

require_cmd git
require_cmd cmake
require_cmd ninja
require_cmd glslc

if [[ ! -d "$LLAMA_SRC/.git" ]]; then
    log "Cloning llama.cpp $LLAMA_CPP_REF"
    git clone --branch "$LLAMA_CPP_REF" --depth 1 \
        https://github.com/ggml-org/llama.cpp "$LLAMA_SRC"
else
    log "Using existing checkout in $LLAMA_SRC"
    current="$(git -C "$LLAMA_SRC" describe --tags --always 2>/dev/null || echo unknown)"
    if [[ "$current" != "$LLAMA_CPP_REF" ]]; then
        warn "checkout is at '$current', expected '$LLAMA_CPP_REF'"
        warn "run: git -C $LLAMA_SRC fetch --depth 1 origin tag $LLAMA_CPP_REF && git -C $LLAMA_SRC checkout $LLAMA_CPP_REF"
    fi
fi

# llama.cpp sets its build number from the commit count, and the count is 1 in
# a shallow clone. Fetch the full history so that --version reports the real
# number, which tags such as b12974 refer to.
if [[ "$(git -C "$LLAMA_SRC" rev-parse --is-shallow-repository)" == "true" ]]; then
    log "Fetching the full history so the build number is correct"
    git -C "$LLAMA_SRC" fetch --unshallow --quiet origin
fi
log "llama.cpp build number: $(git -C "$LLAMA_SRC" rev-list --count HEAD)"

log "Configuring the build (Vulkan, Release, llama-server only)"
cmake -S "$LLAMA_SRC" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON

log "Building llama-server with $JOBS jobs"
cmake --build "$BUILD_DIR" --target llama-server -j "$JOBS"

[[ -x "$LLAMA_SERVER_BIN" ]] || die "build finished but $LLAMA_SERVER_BIN is missing"

log "Built $LLAMA_SERVER_BIN"
"$LLAMA_SERVER_BIN" --version
