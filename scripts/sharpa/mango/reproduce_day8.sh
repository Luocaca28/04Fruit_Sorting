#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export PYTHONPATH="src:${MANGO_DEPS:-/home/lyc/.cache/fruit_sorting/mango_real_scans}"
export MUJOCO_GL=osmesa
export LD_LIBRARY_PATH="${DAY8_OSMESA:-/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa}"
export LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
sim=${DAY8_PYTHON:-/home/lyc/anaconda3/envs/fruit_mujoco/bin/python}
ffmpeg=${DAY8_FFMPEG:-/home/lyc/anaconda3/envs/dff/bin/ffmpeg}
out=${1:-"outputs/sharpa/mango_compliance/reproduce_$(date +%Y%m%d_%H%M%S)"}
mango=scripts/sharpa/mango
mkdir -p "$(dirname "$out")"
mkdir "$out" "$out/logs"

"$sim" "$mango/day8_risk.py" --output "$out"
"$sim" "$mango/day8_transients.py" --day8 "$out"
"$sim" "$mango/day8_compliance.py" --output "$out/compression" bench

run_grasp() {
    local kind=$1 condition=$2 strategy=$3 code=0
    if [[ $kind == compliant ]]; then
        "$sim" "$mango/day8_compliance.py" --output "$out/compliant_grasp_runs" grasp \
            --bench "$out/compression/bench_results.json" --strategy "$strategy" || code=$?
    else
        "$sim" "$mango/day8_peak_limit.py" --output "$out/peak_relief_runs" run \
            --condition "$condition" --strategy "$strategy" || code=$?
    fi
    local group="$out/${kind}_runs"
    if [[ $kind == compliant ]]; then group="$out/compliant_grasp_runs"; fi
    local result=("$group/${condition}_${strategy}_"*/summary.json)
    [[ $code -le 1 && ${#result[@]} -eq 1 && -s "${result[0]}" ]]
}

wait_jobs() {
    local job failed=0
    for job in "$@"; do wait "$job" || failed=1; done
    return "$failed"
}

jobs=()
for strategy in fixed tactile; do
    run_grasp compliant nominal "$strategy" > "$out/logs/compliant_$strategy.log" 2>&1 &
    jobs+=("$!")
done
wait_jobs "${jobs[@]}"
"$sim" "$mango/day8_compliance.py" --output "$out/compliant_grasp" collect --runs "$out/compliant_grasp_runs"

jobs=()
for condition in vision_bias yaw_minus; do
    for strategy in tactile relief; do
        run_grasp peak_relief "$condition" "$strategy" > "$out/logs/${condition}_$strategy.log" 2>&1 &
        jobs+=("$!")
    done
done
wait_jobs "${jobs[@]}"
"$sim" "$mango/day8_peak_limit.py" --output "$out/peak_relief" collect --runs "$out/peak_relief_runs"
run=("$out"/compliant_grasp_runs/nominal_tactile_*)
proxy=("$out"/compliant_grasp/nominal_tactile_*.npz)
if [[ -s "${run[0]}/track_01/trajectory.csv" ]] && rg -q ',PROBE,' "${run[0]}/track_01/trajectory.csv"; then
    "$sim" "$mango/day8_video.py" --run "${run[0]}" --proxies "${proxy[0]}" \
        --output "$out/video/tactile_compliant_interface.mp4" --ffmpeg "$ffmpeg"
fi
printf 'Day 8 results written to %s\n' "$out"
