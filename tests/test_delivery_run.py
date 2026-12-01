import runpy
from pathlib import Path

import pytest


@pytest.fixture
def runner():
    script = Path(__file__).resolve().parents[1] / "scripts" / "fruit_sorting_run.py"
    return runpy.run_path(str(script))


def test_default_mode_is_full_mango_sorting(runner):
    assert runner["parse_args"]([]).mode == "mango"


def test_each_invocation_reserves_a_distinct_run_with_a_fresh_trial(runner, tmp_path):
    first = runner["new_trial"](tmp_path, "mango")
    second = runner["new_trial"](tmp_path, "mango")
    assert first != second
    assert first.parent.is_dir() and second.parent.is_dir()
    assert not first.exists() and not second.exists()


def test_replay_defaults_to_latest_complete_trial(runner, tmp_path):
    for name in ("mango-20260101T000000Z-01", "mango-20260102T000000Z-02"):
        trial = tmp_path / name / "trial"
        trial.mkdir(parents=True)
        (trial / "summary.json").write_text("{}")
    (tmp_path / "mango-20260103T000000Z-03" / "trial").mkdir(parents=True)
    assert runner["select_trial"](tmp_path, None).parent.name == "mango-20260102T000000Z-02"


def test_replay_verification_skips_partial_encodes(runner, tmp_path):
    video = tmp_path / "replays" / "video-finished"
    incomplete = tmp_path / "replays" / "video-incomplete"
    for folder in (video, incomplete):
        folder.mkdir(parents=True)
        (folder / "continuous_sorting.mp4").touch()
    (video / "continuous_sorting_frames.csv").touch()
    assert runner["select_video"](tmp_path) == video
