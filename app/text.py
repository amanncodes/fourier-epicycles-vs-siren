"""Text to drawing: Gemini writes one outline, epicycles draw it.

    python -m app.text "a running horse"
    python -m app.text "a teapot" --compare     # epicycles and SIREN side by side

Needs an API key from https://aistudio.google.com in the GEMINI_API_KEY
environment variable.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from src.contour import load_outline

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

INSTRUCTIONS = """You draw silhouettes as SVG.
Reply with exactly one <path d="..."/> element and nothing else.
The path is ONE closed outline of the requested subject: one M command, ending in Z.
No holes, no separate parts, no inner details, and the outline must not cross itself.
Use a 0 0 100 100 coordinate space with y pointing down, and fill most of it.
Use absolute M, L, C, Q and Z commands. Include enough detail to be recognisable."""


def extract_path(reply: str) -> str:
    """Pull the path data out of the model's reply and check its shape."""
    match = re.search(r'\bd\s*=\s*["\']([^"\']+)["\']', reply)
    if not match:
        raise ValueError("no path found in the reply")
    d = match.group(1).strip()
    if len(d) > 20000 or not re.fullmatch(r"[MLHVCSQTAZmlhvcsqtaz0-9eE.,+\-\s]+", d):
        raise ValueError("path data is too long or has unexpected characters")
    if len(re.findall(r"[Mm]", d)) != 1:
        raise ValueError("the outline must be a single piece")
    return d


def to_svg(d: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
            f'<path fill="none" stroke="black" d="{d}"/></svg>\n')


def check_outline(svg: str) -> None:
    """Reject replies that cannot be loaded or are almost flat."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "check.svg"
        path.write_text(svg, encoding="utf-8")
        try:
            points = load_outline(path, 256)
        except Exception as error:  # svgpathtools raises several types
            raise ValueError(f"the path could not be read: {error}") from error
    if not np.isfinite(points).all() or np.ptp(points, axis=0).min() < 0.15:
        raise ValueError("the outline is degenerate or nearly a line")


def ask_gemini(prompt: str, model: str = MODEL) -> str:
    from google import genai
    from google.genai import types

    with genai.Client() as client:
        response = client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=INSTRUCTIONS))
    return response.text or ""


def generate(subject: str, ask=ask_gemini, attempts: int = 3) -> str:
    """Return SVG text for the subject, telling the model what was wrong on a retry."""
    prompt, problem = f"Subject: {subject}", ""
    for _ in range(attempts):
        reply = ask(prompt + (f"\nYour last answer was rejected: {problem}." if problem else ""))
        try:
            svg = to_svg(extract_path(reply))
            check_outline(svg)
            return svg
        except ValueError as error:
            problem = str(error)
            print(f"Rejected a reply: {problem}")
    raise RuntimeError(f"No usable outline after {attempts} tries: {problem}")


def slug(subject: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", subject.lower()).strip("_")[:40] or "drawing"


def render(svg_path: Path, quality: str) -> Path:
    out = ROOT / "outputs" / svg_path.stem
    media = out / "media"
    subprocess.run(
        [sys.executable, "-m", "manim", "render", f"-q{quality}", "--media_dir", str(media),
         "--disable_caching", "-o", "drawing", str(ROOT / "scenes" / "outline.py"), "Outline"],
        check=True, cwd=ROOT, env=os.environ | {"OUTLINE_SVG": str(svg_path)})
    video = max(media.rglob("drawing.mp4"), key=lambda p: p.stat().st_mtime)
    shutil.copy(video, out / "drawing.mp4")
    return out / "drawing.mp4"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", help="what to draw")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--quality", choices="lmh", default="m")
    ap.add_argument("--compare", action="store_true", help="render the SIREN comparison instead")
    args = ap.parse_args()
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        ap.error("set GEMINI_API_KEY first (get a key at https://aistudio.google.com)")

    try:
        svg = generate(args.subject, ask=lambda p: ask_gemini(p, args.model))
    except Exception as error:
        raise SystemExit(f"Could not get a drawing from {args.model}: {error}")
    path = ROOT / "shapes" / "generated" / f"{slug(args.subject)}.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    print(f"Saved {path}")

    if args.compare:
        subprocess.run([sys.executable, str(ROOT / "run.py"), str(path), "--quality", args.quality],
                       check=True, cwd=ROOT)
    else:
        print(f"Video: {render(path, args.quality)}")


if __name__ == "__main__":
    main()
