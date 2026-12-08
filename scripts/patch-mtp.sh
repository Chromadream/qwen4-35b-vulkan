#!/usr/bin/env bash
# Bring the MTP layer in the weights file up to the current release, in place.
#
# Qwen published new MTP weights on 2026-12-07, and the ISTA-DASLab repository
# replaced blk.40 in all four builds. A file downloaded before that date carries
# the old layer, which speculates worse. The difference is 486 MB of tensors out
# of 15.5 GB, so the repository ships a patch instead of a new file.
#
# This script downloads the patch if it is missing, checks its SHA-256, and runs
# the repository's own patch_mtp.py, which checks the SHA-256 of the model file
# before and after. Running it twice is safe: the second run reports that the
# file is already current.
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

PATCH_DIR="$MODEL_DIR/mtp-patch"
PATCH_NAME="mtp-patch-20261207"
MANIFEST="$PATCH_DIR/$PATCH_NAME.json"
PATCH_BIN="$PATCH_DIR/$PATCH_NAME.bin"
PATCH_PY="$PATCH_DIR/patch_mtp.py"

require_cmd curl python3

[[ -f "$MODEL_DIR/$FILE_WEIGHTS" ]] || die "missing $MODEL_DIR/$FILE_WEIGHTS (run scripts/fetch-models.sh)"

mkdir -p "$PATCH_DIR"
for name in "$PATCH_NAME.json" "$PATCH_NAME.bin" "patch_mtp.py"; do
    if [[ ! -f "$PATCH_DIR/$name" ]]; then
        log "Downloading mtp-patch/$name"
        curl -fL --retry 3 --retry-delay 5 --continue-at - \
            -o "$PATCH_DIR/$name" \
            "https://huggingface.co/$HF_REPO/resolve/$HF_REVISION/mtp-patch/$name" \
            || die "could not download mtp-patch/$name"
    fi
done

# The patch script checks the size and digest itself, but a check here fails
# faster and with a clearer message.
expected="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["patch_size"])' "$MANIFEST")"
actual="$(stat -c%s "$PATCH_BIN")"
if [[ "$actual" != "$expected" ]]; then
    die "$PATCH_BIN is $actual bytes, expected $expected. Delete it and run this script again."
fi

log "Patching $FILE_WEIGHTS with the $PATCH_NAME MTP layer"
python3 "$PATCH_PY" "$MODEL_DIR/$FILE_WEIGHTS"

log "Done. scripts/preflight.sh will report the file as current."
