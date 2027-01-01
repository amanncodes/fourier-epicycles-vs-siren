#!/usr/bin/env python3
"""Render the Mars opening scene.

    python run_mars.py [--quality h]
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quality", choices="lmh", default="m")
    args = ap.parse_args()
    out = ROOT / "outputs" / "mars"
    media = out / "media"
    subprocess.run(
        [sys.executable, "-m", "manim", "render", f"-q{args.quality}", "--media_dir", str(media),
         "--disable_caching", "-o", "mars", str(ROOT / "scenes" / "mars.py"), "Mars"],
        check=True, cwd=ROOT,
    )
    video = max(media.rglob("mars.mp4"), key=lambda p: p.stat().st_mtime)
    shutil.copy(video, out / "mars.mp4")
    print(f"Video: {out / 'mars.mp4'}")


if __name__ == "__main__":
    main()
