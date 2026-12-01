#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export PYTHONPATH="src:${MANGO_DEPS:-/home/lyc/.cache/fruit_sorting/mango_real_scans}${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ "$MUJOCO_GL" == osmesa ]]; then
    export LD_LIBRARY_PATH="${DAY9_OSMESA:-/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
fi
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg

sim=${DAY9_PYTHON:-/home/lyc/anaconda3/envs/fruit_mujoco/bin/python}
ffmpeg=${DAY9_FFMPEG:-/home/lyc/anaconda3/envs/dff/bin/ffmpeg}
ffprobe=${DAY9_FFPROBE:-/home/lyc/anaconda3/envs/dff/bin/ffprobe}
out=${1:-outputs/sharpa/competition_showcase}
stage=${2:-all}
mango=scripts/sharpa/mango

if [[ "$stage" != verify ]]; then
    "$sim" "$mango/competition_showcase.py" "$stage" --output "$out" --ffmpeg "$ffmpeg"
fi
if [[ "$stage" == all || "$stage" == verify ]]; then
    "$sim" "$mango/verify_competition_showcase.py" --output "$out" --ffmpeg "$ffmpeg" --ffprobe "$ffprobe"
fi
