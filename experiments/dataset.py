"""Fetch 100 single-outline icons from Material Design Icons (pinned version).

    python -m experiments.dataset
"""
import io
import random
import tarfile
import urllib.request
from pathlib import Path

from svgpathtools import parse_path

URL = "https://registry.npmjs.org/@mdi/svg/-/svg-7.4.47.tgz"
FOLDER = Path(__file__).resolve().parent.parent / "data" / "icons100"


def single_outline(svg: str) -> bool:
    """One closed path with no holes or extra parts, and more than a plain box."""
    if svg.count(' d="') != 1:
        return False
    path = parse_path(svg.split(' d="')[1].split('"')[0])
    return len(path) >= 8 and len(path.continuous_subpaths()) == 1 and path.isclosed()


def main(count: int = 100):
    with urllib.request.urlopen(URL) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    members = sorted((m for m in archive.getmembers() if m.name.endswith(".svg")), key=lambda m: m.name)
    random.Random(0).shuffle(members)

    FOLDER.mkdir(parents=True, exist_ok=True)
    families, saved = set(), 0
    for member in members:
        name = Path(member.name).name
        family = name.split("-")[0].removesuffix(".svg")  # avoid near-duplicates
        if family in families:
            continue
        svg = archive.extractfile(member).read().decode()
        if single_outline(svg):
            (FOLDER / name).write_text(svg)
            families.add(family)
            saved += 1
            if saved == count:
                break
    print(f"Saved {saved} icons to {FOLDER}")


if __name__ == "__main__":
    main()
