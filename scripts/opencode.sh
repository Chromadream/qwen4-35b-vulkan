#!/usr/bin/env bash
# Start llama-server, then open OpenCode against it.
#
# OpenCode is not required on PATH. If the opencode command is missing, this
# script falls back to `npx --yes @opencode/cli`, which needs no global install.
# The first npx run downloads the native binary (about 1.1 GB); later runs start
# in a few hundred milliseconds.
#
# Usage:
#   scripts/opencode.sh                      # start the server and open the TUI
#   scripts/opencode.sh run "explain this"   # one non-interactive run
#
# Environment:
#   KEEP_SERVER=1      leave llama-server running after OpenCode exits
#   OPENCODE_AUTO=1    pass --auto to OpenCode, auto-approving permissions that
#                      are not explicitly denied
#   OPENCODE_STANDALONE=0
#                      use the shared OpenCode background service instead of a
#                      private one that exits with the command
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

CONFIG_JSONC="$PROJECT_ROOT/opencode.jsonc"

[[ -x "$LLAMA_SERVER_BIN" ]] || die "missing $LLAMA_SERVER_BIN (run scripts/build-llama.sh)"
[[ -f "$CONFIG_JSONC" ]] || die "missing $CONFIG_JSONC"

for name in "$FILE_WEIGHTS" "$FILE_NGRAM" "$FILE_MMPROJ"; do
    [[ -f "$MODEL_DIR/$name" ]] || die "missing $MODEL_DIR/$name (run scripts/fetch-models.sh)"
done

# Read the port out of the OpenCode config, so the server and the config cannot
# disagree. --port binds an exact port, so a busy port is a hard error rather
# than a silent move to a different one.
PORT="$(grep -oE '127\.0\.0\.1:[0-9]+' "$CONFIG_JSONC" | head -1 | cut -d: -f2)"
[[ -n "$PORT" ]] || die "could not read a port out of $CONFIG_JSONC"

health_url="http://127.0.0.1:$PORT/health"

# Pick the OpenCode command.
if command -v opencode >/dev/null 2>&1; then
    OPENCODE=(opencode)
    log "using opencode from PATH"
else
    require_cmd npx
    OPENCODE=(npx --yes @opencode/cli)
    log "opencode is not on PATH, using npx. The first run downloads it."
fi

# A private server keeps the lifecycle tied to this command. Without it OpenCode
# leaves a background service behind after the server it points at has stopped.
opencode_args=()
if [[ "${OPENCODE_STANDALONE:-1}" != "0" ]]; then
    opencode_args+=(--standalone)
fi
if [[ "${OPENCODE_AUTO:-0}" == "1" ]]; then
    opencode_args+=(--auto)
fi

started_server=0

cleanup() {
    if [[ "$started_server" == "1" && "${KEEP_SERVER:-0}" != "1" ]]; then
        log "stopping llama-server"
        local pids
        pids="$(pgrep -f "^$LLAMA_SERVER_BIN" || true)"
        if [[ -n "$pids" ]]; then
            # shellcheck disable=SC2086
            kill $pids 2>/dev/null || true
        fi
    fi
}
trap cleanup EXIT

if curl -sf --max-time 3 "$health_url" >/dev/null 2>&1; then
    log "reusing the llama-server already listening on port $PORT"
else
    log "starting llama-server on port $PORT"
    mkdir -p "$PROJECT_ROOT/logs"
    "$PROJECT_ROOT/scripts/run-llama-server.sh" --port "$PORT" \
        >"$PROJECT_ROOT/logs/opencode-server.log" 2>&1 &
    started_server=1

    deadline=$((SECONDS + 300))
    while ((SECONDS < deadline)); do
        if curl -sf --max-time 3 "$health_url" >/dev/null 2>&1; then
            log "server is ready after $SECONDS seconds"
            break
        fi
        if ! pgrep -f "^$LLAMA_SERVER_BIN" >/dev/null 2>&1; then
            tail -20 "$PROJECT_ROOT/logs/opencode-server.log" >&2
            die "llama-server exited during startup. See $PROJECT_ROOT/logs/opencode-server.log"
        fi
        sleep 2
    done

    if ! curl -sf --max-time 3 "$health_url" >/dev/null 2>&1; then
        die "llama-server did not become healthy within 300 seconds"
    fi
fi

log "opening OpenCode, model llamacpp/qwen4"
# Run from the repository root so the project config is discovered.
cd "$PROJECT_ROOT"
# Not exec: the EXIT trap has to run to stop the server.
"${OPENCODE[@]}" "${opencode_args[@]}" "$@"
