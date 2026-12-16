#!/usr/bin/env bash
set -euo pipefail
base=/media/njupt/8FCD3869E2FAB06F/chenyh
repo="$base/projects/pvst-geometry-dataset-screen"
out="$base/data/sparse_3d_forgery_detection/derived/pvst_msfcl_forensic_input_intervention_v1"
cd "$repo"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 75
if [[ $# -gt 1 || ( $# == 1 && "$1" != --smoke && "$1" != --resume ) ]]; then exit 64; fi
export PYTHONPATH="$repo:$base/envs/v8-ainpaint-packages:$base/envs/rgbd-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
tag="$out/$(date +%Y%m%dT%H%M%S)_$$_${1:-formal}"
git rev-parse HEAD > "$tag.commit"
set +e
"$base/envs/v8/bin/python" -u scripts/diagnose_msfcl_forensic_intervention_v1.py "$@" 2>&1 | tee "$tag.log"
codes=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${codes[0]}" > "$tag.exit_code"
(( codes[0] == 0 )) || exit "${codes[0]}"
exit "${codes[1]}"
