#!/usr/bin/env bash
# Process-local NVIDIA libraries matching the currently loaded kernel module.
# Usage: bash scripts/with_nvidia_compat.sh /path/to/compat command [arguments...]
# compat contains version.txt, lib/, bin/, and egl-vendor.json. No system files change.
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 COMPAT_DIRECTORY COMMAND [ARGUMENTS...]" >&2
  exit 2
fi
opd_compat_root=$(cd "$1" && pwd)
shift
opd_compat_version=$(cat "$opd_compat_root/version.txt")
opd_loaded_version=$(sed -n '1s/.*Kernel Module  *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)
if [[ "$opd_loaded_version" == "$opd_compat_version" ]]; then
  for opd_required in lib/libcuda.so.1 lib/libnvidia-ml.so.1 egl-vendor.json; do
    [[ -f "$opd_compat_root/$opd_required" ]] || {
      echo "Missing matching NVIDIA library/config: $opd_required" >&2
      exit 1
    }
  done
  export LD_LIBRARY_PATH="$opd_compat_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PATH="$opd_compat_root/bin:$PATH"
  export __EGL_VENDOR_LIBRARY_FILENAMES="$opd_compat_root/egl-vendor.json"
fi
# After reboot into the upgraded kernel, use the normal installed libraries.
exec "$@"
