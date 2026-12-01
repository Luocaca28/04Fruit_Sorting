#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export PYTHONPATH="src:${MANGO_DEPS:-/home/lyc/.cache/fruit_sorting/mango_real_scans}${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
if [[ "$MUJOCO_GL" == osmesa ]]; then
    export LD_LIBRARY_PATH="${DAY9_OSMESA:-/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
fi
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
sim=${DAY9_PYTHON:-/home/lyc/anaconda3/envs/fruit_mujoco/bin/python}
ffmpeg=${DAY9_FFMPEG:-/home/lyc/anaconda3/envs/dff/bin/ffmpeg}
ffprobe=${DAY9_FFPROBE:-/home/lyc/anaconda3/envs/dff/bin/ffprobe}
stage=${1:-all}
out=${2:-outputs/sharpa/mango_adaptive_grasp/reproduce_$(date +%Y%m%d_%H%M%S)}
d_folder=${3:-paired_runs}
thin_d_folder=${4:-}
scripts=scripts/sharpa/mango
mkdir -p "$out/logs"
cases=(scan004_nominal scan002_thin_fixture scan003_boundary)

run_one() {
    local condition=$1 strategy=$2 status=0
    "$sim" "$scripts/adaptive_grasp.py" --output "$out/paired_runs" --case "$condition" --strategy "$strategy" \
        > "$out/logs/${condition}_${strategy}.log" 2>&1 || status=$?
    [[ $status -le 1 && -s "$out/paired_runs/$condition/$strategy/outcome.json" ]]
}

if [[ "$stage" == all || "$stage" == run ]]; then
    d_folder=paired_runs
    thin_d_folder=""
    mkdir "$out/paired_runs"
    jobs=()
    for condition in "${cases[@]}"; do
        for strategy in B D; do
            run_one "$condition" "$strategy" &
            jobs+=("$!")
        done
    done
    run_one scan001_workspace D &
    jobs+=("$!")
    status=0
    for job in "${jobs[@]}"; do wait "$job" || status=1; done
    [[ $status == 0 ]]
fi

if [[ "$stage" == all || "$stage" == analyze ]]; then
    args=(--output "$out" --d-folder "$d_folder")
    if [[ -n "$thin_d_folder" ]]; then args+=(--thin-d-folder "$thin_d_folder"); fi
    "$sim" "$scripts/adaptive_analysis.py" "${args[@]}"
fi

if [[ "$stage" == all || "$stage" == video ]]; then
    mkdir -p "$out/videos"
    for condition in "${cases[@]}"; do
        for strategy in B D; do
            run="$out/paired_runs/$condition/$strategy"
            [[ "$strategy" == B ]] || run="$out/$d_folder/$condition/$strategy"
            if [[ "$strategy" == D && "$condition" == scan002_thin_fixture && -n "$thin_d_folder" ]]; then
                run="$out/$thin_d_folder/$condition/$strategy"
            fi
            existing="$run/continuous_sorting.mp4"
            if [[ ! -s "$existing" ]]; then
                MUJOCO_GL="${ADAPTIVE_RENDER_GL:-$MUJOCO_GL}" "$sim" "$scripts/continuous_replay.py" "$run" \
                    --fps 15 --ffmpeg "$ffmpeg" > "$out/logs/${condition}_${strategy}_video.log" 2>&1
            fi
            output="$out/videos/${condition}_${strategy}.mp4"
            cp "$existing" "$output"
            cp "$run/continuous_sorting_frames.csv" "$out/videos/${condition}_${strategy}.frames.csv"
            "$ffmpeg" -nostdin -v error -xerror -i "$output" -an -f null -
            "$ffprobe" -v error -show_entries stream=codec_name,width,height,r_frame_rate,duration,nb_frames \
                -of json "$output" > "$out/videos/${condition}_${strategy}.probe.json"
        done
    done
fi
