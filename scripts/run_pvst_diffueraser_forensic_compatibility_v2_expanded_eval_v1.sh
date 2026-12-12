#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
base='/media/njupt/8FCD3869E2FAB06F/chenyh'
out="$base/data/sparse_3d_forgery_detection/derived/pvst_diffueraser_forensic_compatibility_v2_expanded_eval_v1"
cd "$project"
mkdir -p "$out"
export PYTHONPATH="$project:$base/envs/v8-ainpaint-packages:$base/envs/rgbd-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR=/tmp/pvst_joint_prediction_mpl

# The terminal process may need the previously verified private NVIDIA compatibility library.
private_driver='/home/njupt/.local/share/pvst-dino-patch-xy/nvidia-580.178.04/usr/lib/x86_64-linux-gnu'
if [[ -r /proc/driver/nvidia/version && -r "$private_driver/libcuda.so.580.178.04" ]] &&
   awk 'NR == 1 { exit !($8 == "580.178.04") }' /proc/driver/nvidia/version; then
    export LD_LIBRARY_PATH="$private_driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
tag="$(date +%Y%m%dT%H%M%S)_$$"
set +e
"$base/envs/v8/bin/python" -u -m research_tools.xyz_pilot.expanded_v2 "$@" 2>&1 | tee "$out/$tag.log"
codes=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${codes[0]}" > "$out/$tag.exit_code"
(( codes[0] == 0 )) || exit "${codes[0]}"
exit "${codes[1]}"
