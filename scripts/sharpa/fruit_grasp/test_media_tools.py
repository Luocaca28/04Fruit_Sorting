import shutil
import sys

import verify_humanlike


def test_video_checker_finds_ffprobe_on_path(tmp_path, monkeypatch):
    ffprobe = tmp_path / "bin" / "ffprobe"
    ffprobe.parent.mkdir()
    ffprobe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ffprobe.chmod(0o755)
    monkeypatch.setenv("PATH", str(ffprobe.parent))
    monkeypatch.setattr(sys, "argv", ["verify_humanlike.py"])
    received = []
    monkeypatch.setattr(verify_humanlike, "verify", lambda folder, baseline, probe: received.append(probe))

    verify_humanlike.main()

    assert shutil.which(received[0]) == str(ffprobe)
