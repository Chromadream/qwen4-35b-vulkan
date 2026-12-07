#!/usr/bin/env bash
# Check and install the build dependencies for llama.cpp with the Vulkan backend.
#
# Run without arguments to see what is missing. The script prints the exact
# pacman command to run. If you run it with sudo, it installs the packages.
set -euo pipefail

# shellcheck source=/dev/null
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

PACMAN_PACKAGES=(cmake ninja vulkan-headers spirv-headers)

missing=()

check_pkg() {
    local pkg="$1"
    if pacman -Q "$pkg" >/dev/null 2>&1; then
        printf '  %-18s installed\n' "$pkg"
    else
        printf '  %-18s MISSING\n' "$pkg"
        missing+=("$pkg")
    fi
}

log "Checking build dependencies"
check_pkg git
for pkg in "${PACMAN_PACKAGES[@]}"; do
    check_pkg "$pkg"
done

# glslc comes from the shaderc package. It is required to compile the Vulkan
# compute shaders during the build.
if command -v glslc >/dev/null 2>&1; then
    printf '  %-18s present (%s)\n' "glslc" "$(command -v glslc)"
else
    printf '  %-18s MISSING (provided by shaderc)\n' "glslc"
    missing+=("shaderc")
fi

if ((${#missing[@]} == 0)); then
    log "All build dependencies are present"
else
    log "Installing these packages with pacman: ${missing[*]}"
    if [[ $EUID -ne 0 ]]; then
        cat <<EOF

Missing packages: ${missing[*]}

Run this command to install them:

    sudo pacman -S --needed ${missing[*]}

Then run this script again.
EOF
        exit 1
    fi
    pacman -S --needed --noconfirm "${missing[@]}"
fi

# The Vulkan backend needs the loader and an installable client driver at
# runtime. Both are separate from the build headers.
log "Checking the Vulkan runtime"
command -v vulkaninfo >/dev/null 2>&1 || die "vulkaninfo not found. Install vulkan-tools."

devices="$(vulkaninfo --summary 2>/dev/null | awk -F'= ' '/deviceName/ {print $2}')"
if [[ -z "$devices" ]]; then
    die "No Vulkan device found. Check the GPU driver."
fi
while IFS= read -r dev; do
    printf '  device: %s\n' "$dev"
done <<<"$devices"

log "Build dependencies are ready. Next: scripts/build-llama.sh"
