#!/usr/bin/env bash
# Shared helpers for the qwen4 scripts. Source this file, do not run it.

# Resolve the project root from this file's location, so scripts work from
# any working directory.
_LIB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$_LIB_DIR/.." && pwd)"
export PROJECT_ROOT

CONFIG_ENV="$PROJECT_ROOT/config/models.env"
MODEL_DIR="$PROJECT_ROOT/models"
BUILD_DIR="$PROJECT_ROOT/vendor/llama.cpp/build"
LLAMA_SERVER_BIN="$BUILD_DIR/bin/llama-server"
export CONFIG_ENV MODEL_DIR BUILD_DIR LLAMA_SERVER_BIN

if [[ ! -f "$CONFIG_ENV" ]]; then
    echo "error: missing config file $CONFIG_ENV" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "$CONFIG_ENV"

log()  { printf '==> %s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

require_cmd() {
    local cmd
    for cmd in "$@"; do
        command -v "$cmd" >/dev/null 2>&1 || die "required command not found: $cmd"
    done
}

# Print a size in bytes as GiB with two decimals.
gib() {
    awk -v b="$1" 'BEGIN { printf "%.2f", b / 1073741824 }'
}
