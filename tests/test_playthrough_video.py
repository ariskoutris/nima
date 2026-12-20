"""Test finding a run's screenshots for its playthrough video."""

import pytest

from scripts.playthrough_video import screenshot_count


def _screenshots(run_dir, *numbers: int):
    (run_dir / "frames").mkdir()
    for number in numbers:
        (run_dir / "frames" / f"{number:06d}.png").write_bytes(b"")
    return run_dir


def test_screenshot_count_counts_numbered_screenshots(tmp_path):
    assert screenshot_count(_screenshots(tmp_path, 0, 1, 2)) == 3


def test_screenshot_count_rejects_a_gap(tmp_path):
    with pytest.raises(ValueError, match="000001.png is missing"):
        screenshot_count(_screenshots(tmp_path, 0, 2))


def test_screenshot_count_rejects_a_run_without_screenshots(tmp_path):
    with pytest.raises(ValueError, match="no screenshots"):
        screenshot_count(_screenshots(tmp_path))
