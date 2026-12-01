"""Run and debug the supported fruit-sorting workflows from a project checkout."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
RUNS = OUTPUTS / "runs"
SHARPA = ROOT / "scripts" / "sharpa"
DAY6 = SHARPA / "mango"
MENAGERIE = ROOT / "mujoco_menagerie"
MODEL = OUTPUTS / "sharpa" / "panda_sharpa.xml"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-owner", action="store_true", help=argparse.SUPPRESS)
    modes = parser.add_subparsers(dest="mode")
    parser.set_defaults(mode="mango", config=None)
    modes.add_parser("prepare", help="Build a missing Panda–Sharpa model")
    modes.add_parser("model", help="Verify the environment and combined robot model")
    modes.add_parser("test", help="Run the complete repository pytest suite")
    modes.add_parser("orange", help="Run the orange RGB-D grasp experiment")
    assets = modes.add_parser("assets", help="Restore and verify the Day 6 scans")
    source = assets.add_mutually_exclusive_group()
    source.add_argument("--check", action="store_true", help="Verify without downloading")
    source.add_argument("--downloads", type=Path, help="Use original GLBs in this project directory")
    mango = modes.add_parser("mango", help="Run the full Day 6 sorting episode (default)")
    mango.add_argument("--config", type=Path, help="Override the Day 6 JSON configuration")
    video = modes.add_parser("video", help="Render a Day 6 replay and verify its results")
    video.add_argument("--trial", type=Path, help="Run directory or trial path, defaults to latest")
    video.add_argument("--fps", type=int, default=15)
    verify = modes.add_parser("verify", help="Independently verify a Day 6 trial")
    verify.add_argument("--trial", type=Path, help="Run directory or trial path, defaults to latest")
    verify.add_argument("--video-dir", type=Path, help="Verify the replay in this directory")
    verify.add_argument("--require-video", action="store_true")
    return parser.parse_args(argv)


def run_python(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def use_workspace_owner():
    """Write bind-mounted results as the owner of the checkout on Linux/WSL2."""
    owner = ROOT.stat()
    if os.geteuid() != 0 or owner.st_uid == 0:
        return
    os.setgroups([])
    os.setgid(owner.st_gid)
    os.setuid(owner.st_uid)
    os.environ["HOME"] = tempfile.gettempdir()


def check_menagerie():
    for relative in ("franka_emika_panda/panda_nohand.xml", "sharpa_wave/left_hand.xml"):
        if not (MENAGERIE / relative).is_file():
            raise FileNotFoundError(f"Missing mujoco_menagerie/{relative}. Restore the model assets per README_QUICKSTART.md.")


def ensure_model():
    check_menagerie()
    if MODEL.is_file():
        return
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with (MODEL.parent / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not MODEL.is_file():
            run_python(SHARPA / "build_panda_sharpa.py")


def check_environment():
    import mujoco

    print(f"Python {sys.version.split()[0]}, MuJoCo {mujoco.__version__}", flush=True)
    print(f"MuJoCo backend: {os.environ.get('MUJOCO_GL', 'default')}", flush=True)
    encoder = shutil.which("ffmpeg")
    probe = shutil.which("ffprobe")
    if encoder is None or probe is None:
        raise RuntimeError("FFmpeg and FFprobe must be available on PATH.")
    print(f"FFmpeg: {encoder}, FFprobe: {probe}", flush=True)
    encoders = subprocess.check_output([encoder, "-hide_banner", "-encoders"], text=True)
    if " libx264 " not in encoders:
        raise RuntimeError("FFmpeg does not provide the libx264 encoder.")
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
    with mujoco.Renderer(model, height=32, width=32) as renderer:
        renderer.update_scene(mujoco.MjData(model))
        if renderer.render().shape != (32, 32, 3):
            raise RuntimeError("MuJoCo offscreen rendering returned an invalid image.")
    run_python("-m", "pip", "check")


def new_run(runs, mode):
    runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(tempfile.mkdtemp(prefix=f"{mode}-{stamp}-", dir=runs))


def new_trial(runs, mode):
    return new_run(runs, mode) / "trial"


def select_trial(runs, requested):
    if requested is None:
        recorded = list(runs.glob("mango-*/trial/summary.json"))
        if not recorded:
            raise FileNotFoundError("No recorded Day 6 trial. Run the mango mode first or supply --trial.")
        return max(recorded, key=lambda summary: (summary.stat().st_mtime_ns, summary)).parent
    trial = (ROOT / requested).resolve()
    if (trial / "trial").is_dir():
        trial /= "trial"
    if not (trial / "summary.json").is_file():
        raise FileNotFoundError(f"Missing Day 6 summary.json in {trial}")
    return trial


def select_video(trial):
    manifests = [manifest for manifest in trial.glob("replays/video-*/continuous_sorting_frames.csv")
                 if manifest.with_name("continuous_sorting.mp4").is_file()]
    if not manifests:
        return trial
    return max(manifests, key=lambda manifest: (manifest.stat().st_mtime_ns, manifest)).parent


def restore_assets(*args):
    run_python(ROOT / "scripts" / "prepare_day6.py", *args)


def main(argv=None):
    args = parse_args(argv)
    if args.workspace_owner:
        use_workspace_owner()
    if args.mode == "assets":
        ensure_model()
        options = ["--check"] if args.check else []
        if args.downloads is not None:
            options = ["--downloads", ROOT / args.downloads]
        restore_assets(*options)
        return
    if args.mode in ("video", "verify"):
        trial = select_trial(RUNS, args.trial)
        if args.mode == "video":
            output = new_run(trial / "replays", "video")
            print(f"REPLAY={output.relative_to(ROOT)}", flush=True)
            run_python(DAY6 / "continuous_replay.py", trial, "--fps", args.fps, "--output", output)
            video = output
            options = ["--require-video"]
        else:
            output = new_run(trial / "verifications", "verify")
            print(f"VERIFICATION={output.relative_to(ROOT)}", flush=True)
            video = ROOT / args.video_dir if args.video_dir is not None else select_video(trial)
            options = ["--require-video"] if args.require_video or args.video_dir is not None else []
        run_python(DAY6 / "verify_continuous_sorting.py", "--trial", trial,
                   "--report", output / "verification.json", "--video-dir", video, *options)
        return
    ensure_model()
    if args.mode == "model":
        check_environment()
        run_python(SHARPA / "test_panda_sharpa.py")
    elif args.mode == "test":
        run_python("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", "scripts/sharpa")
    elif args.mode == "orange":
        trial = new_trial(RUNS, args.mode)
        print(f"RESULT={trial.relative_to(ROOT)}", flush=True)
        run_python(SHARPA / "fruit_grasp" / "multifruit_grasp.py", "--fruit", "orange",
                   "--mode", "vision", "--output", trial)
    elif args.mode == "mango":
        restore_assets()
        trial = new_trial(RUNS, args.mode)
        print(f"RESULT={trial.relative_to(ROOT)}", flush=True)
        options = ["--config", ROOT / args.config] if args.config is not None else []
        run_python(DAY6 / "continuous_sorting.py", "--output", trial, *options)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"fruit-sorting: {exc}") from None
