#!/usr/bin/env bash
# Download the GGUF files into models/.
#
# The weights and the n-gram table come from HF_REPO. The multimodal projector
# comes from HF_REPO_MMPROJ. Both are set in config/models.env.
#
# Total download for the default configuration: about 54 GiB of model files
# plus 0.40 GiB of DFlash2 draft. Set SKIP_DRAFT=1 to omit the draft.
#
# Set HF_TOKEN to reach a gated repository. Downloads resume when interrupted.
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

require_cmd curl

[[ -n "${HF_REPO:-}" ]] || die "HF_REPO is empty in config/models.env"
[[ -n "${HF_REPO_MMPROJ:-}" ]] || die "HF_REPO_MMPROJ is empty in config/models.env"
[[ -n "${HF_REPO_DRAFT:-}" ]] || die "HF_REPO_DRAFT is empty in config/models.env"

mkdir -p "$MODEL_DIR"

auth_args=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    auth_args=(-H "Authorization: Bearer $HF_TOKEN")
fi

resolve_url() {
    local repo="$1" name="$2"
    printf 'https://huggingface.co/%s/resolve/%s/%s?download=true' \
        "$repo" "$HF_REVISION" "$name"
}

# Ask the server for the size of the file behind the redirect chain.
# Hugging Face sets x-linked-size on the redirect. Fall back to the
# content-length of the final response.
remote_size() {
    local url="$1"
    curl -sIL --max-time 120 "${auth_args[@]}" "$url" 2>/dev/null \
        | tr '[:upper:]' '[:lower:]' \
        | awk '/^x-linked-size:/{s=$2} /^content-length:/{c=$2}
               END { if (s != "") print s; else print c }' \
        | tr -d '\r'
}

local_size() {
    stat -c%s "$1" 2>/dev/null || echo 0
}

is_gguf() {
    [[ "$(head -c 4 "$1" 2>/dev/null)" == "GGUF" ]]
}

download() {
    local repo="$1" name="$2"
    local dest="$MODEL_DIR/$name"
    local url
    url="$(resolve_url "$repo" "$name")"

    # Repository paths can contain a subdirectory, such as ngram/.
    mkdir -p "$(dirname -- "$dest")"

    local expected have
    expected="$(remote_size "$url")"
    have="$(local_size "$dest")"

    if [[ -z "$expected" ]]; then
        if is_gguf "$dest" && (( have > 0 )); then
            warn "$name is present but the server did not report a size, so it was not verified"
            return 0
        fi
        warn "could not read the size of $name from the server. Skipping the size check."
    elif [[ "$have" == "$expected" ]] && is_gguf "$dest"; then
        log "Already complete: $name ($(gib "$have") GiB)"
        return 0
    elif (( have > expected )); then
        warn "$name is larger on disk than on the server. Deleting the local file."
        rm -f "$dest"
        have=0
    fi

    if (( have > 0 )) && [[ -n "$expected" ]]; then
        log "Resuming $name at $(gib "$have") of $(gib "$expected") GiB"
    elif (( have > 0 )); then
        log "Resuming $name at $(gib "$have") GiB"
    else
        log "Downloading $name"
    fi
    printf '    from %s\n' "$url"

    # A single long transfer can stall while the connection stays open, and
    # curl does not notice. Abort below 512 KB/s for 60 seconds and start a new
    # connection, which resumes from the current file size.
    local attempt=0
    while :; do
        attempt=$((attempt + 1))
        # --fail turns an HTTP error into a non-zero exit instead of saving an
        # error page as the model.
        curl --fail --location --retry 3 --retry-delay 5 --continue-at - \
            --speed-limit 524288 --speed-time 60 \
            "${auth_args[@]}" --output "$dest" "$url" || true

        have="$(local_size "$dest")"

        if [[ -n "$expected" ]] && [[ "$have" == "$expected" ]]; then
            break
        fi
        if [[ -z "$expected" ]] && is_gguf "$dest"; then
            break
        fi

        if (( attempt >= 20 )); then
            die "$name stopped at $(gib "$have") GiB after $attempt attempts.
Run this script again to resume it."
        fi

        warn "transfer of $name stopped at $(gib "$have") GiB. Reconnecting, attempt $attempt"
        sleep 5
    done

    if ! is_gguf "$dest"; then
        rm -f "$dest"
        die "$name does not start with the GGUF magic. Check the repository and the file name."
    fi

    if [[ -n "$expected" ]] && [[ "$(local_size "$dest")" != "$expected" ]]; then
        die "$name is $(local_size "$dest") bytes on disk but $expected bytes on the server.
The file is incomplete. Run this script again to resume it."
    fi

    log "Saved $name ($(gib "$(local_size "$dest")") GiB)"
}

download "$HF_REPO"       "$FILE_WEIGHTS"
download "$HF_REPO"       "$FILE_NGRAM"
download "$HF_REPO_MMPROJ" "$FILE_MMPROJ"

# The draft is only needed for SPEC=dflash2, but it is 0.40 GiB against the
# 54 GiB of the model, so it is fetched unconditionally and keeps the launch
# command usable without a second pass over the network.
if [[ "${SKIP_DRAFT:-0}" != "1" ]]; then
    download "$HF_REPO_DRAFT" "$FILE_DRAFT"
fi

log "Free disk space in models/: $(df -h --output=avail "$MODEL_DIR" | tail -1 | tr -d ' ')"
ls -lhR "$MODEL_DIR"
log "Next: scripts/preflight.sh"
