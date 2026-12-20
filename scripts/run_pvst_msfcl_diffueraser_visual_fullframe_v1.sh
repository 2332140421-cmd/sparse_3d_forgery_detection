#!/usr/bin/env bash
set -euo pipefail
base=/media/njupt/8FCD3869E2FAB06F/chenyh
repo="$base/projects/pvst-geometry-dataset-screen"
out="$base/data/sparse_3d_forgery_detection/derived/pvst_msfcl_diffueraser_visual_fullframe_v1"
cd "$repo"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 75
export PYTHONPATH="$repo:$base/envs/v8-ainpaint-packages:$base/envs/rgbd-packages${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/visual_fullframe_mpl}"
tag="$out/$(date +%Y%m%dT%H%M%S)_$$"
git rev-parse HEAD > "$tag.commit"
printf '%q ' "$@" > "$tag.arguments"
trap 'rc=$?; printf "%s\n" "$rc" > "$tag.process_exit_code"' EXIT
set +e
"$base/envs/v8/bin/python" -u -m research_tools.xyz_pilot.visual_fullframe_run "$@" 2>&1 | tee "$tag.log"
codes=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${codes[0]}" > "$tag.exit_code"
printf '%s\n' "${codes[1]}" > "$tag.tee_exit_code"
(( codes[0]==0 )) || exit "${codes[0]}"
exit "${codes[1]}"
