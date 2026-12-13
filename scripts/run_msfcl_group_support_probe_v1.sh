#!/usr/bin/env bash
set -euo pipefail
repo='/media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen'
base='/media/njupt/8FCD3869E2FAB06F/chenyh'
out="$base/data/sparse_3d_forgery_detection/derived/pvst_msfcl_group_support_probe_v1"
cd "$repo"
mkdir -p "$out"
exec 9>"$out/.run.lock"
flock -n 9 || { printf '%s\n' 'This diagnostic is already running.' >&2; exit 75; }
export PYTHONPATH="$repo:$base/envs/v8-ainpaint-packages:$base/envs/rgbd-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# Retain only the already authorized process-local library rule; no driver changes.
private_driver='/home/njupt/.local/share/pvst-dino-patch-xy/nvidia-580.178.04/usr/lib/x86_64-linux-gnu'
if [[ -r /proc/driver/nvidia/version && -r "$private_driver/libcuda.so.580.178.04" ]] && awk 'NR == 1 { exit !($8 == "580.178.04") }' /proc/driver/nvidia/version; then
 export LD_LIBRARY_PATH="$private_driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
tag="$(date +%Y%m%dT%H%M%S)_$$"
set +e
"$base/envs/v8/bin/python" -u scripts/diagnose_msfcl_group_support_v1.py "$@" 2>&1 | tee "$out/$tag.log"
codes=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${codes[0]}" > "$out/$tag.exit_code"
(( codes[0] == 0 )) || exit "${codes[0]}"
exit "${codes[1]}"
