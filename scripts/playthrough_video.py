"""Encode a run's screenshots, in the order the session took them, as a video."""

import argparse
import subprocess
from pathlib import Path

SCALE = 4  # nearest-neighbour upscale of the GBA screen


def screenshot_count(run_dir: Path) -> int:
    """Return how many screenshots the run saved.

    Raises:
        ValueError: when the run has none or their numbers skip one, since ffmpeg would stop
            at the gap without an error.
    """
    names = sorted(path.name for path in (run_dir / "frames").glob("*.png"))
    if not names:
        raise ValueError(f"{run_dir}: no screenshots in frames/")
    for number, name in enumerate(names):
        if name != f"{number:06d}.png":
            raise ValueError(f"{run_dir}: frames/{number:06d}.png is missing")
    return len(names)


def render(run_dir: Path, output: Path, fps: float) -> int:
    """Encode ``run_dir``'s screenshots as an mp4 at ``output``, ``fps`` of them per second,
    and return how many there were.

    Raises:
        subprocess.CalledProcessError: when ffmpeg fails.
    """
    count = screenshot_count(run_dir)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-start_number", "0",
         "-i", str(run_dir / "frames" / "%06d.png"),
         "-vf", f"scale=iw*{SCALE}:ih*{SCALE}:flags=neighbor", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18", str(output)],
        check=True)
    return count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--fps", type=float, default=10,
                        help="screenshots per second of video (default 10)")
    parser.add_argument("--output", type=Path, metavar="PATH",
                        help="video path, with one run (default RUN_DIR/playthrough.mp4)")
    args = parser.parse_args(argv)
    if args.output is not None and len(args.runs) > 1:
        parser.error("--output takes one run")
    for run_dir in args.runs:
        output = args.output or run_dir / "playthrough.mp4"
        count = render(run_dir, output, args.fps)
        print(f"{output}: {count} screenshots, {count / args.fps:.0f} s", flush=True)


if __name__ == "__main__":
    main()
