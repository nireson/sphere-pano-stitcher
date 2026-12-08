"""Download the CC0 source panoramas listed in SOURCES.md and check their SHA-1 and SHA-256.

    uv run python scripts/fetch_materials.py                 # all three (27 MB)
    uv run python scripts/fetch_materials.py --scene eyrieux # one at a time (7.5 MB)

The same as ``uv run sphere-pano fetch``, but needs only the Python standard library. The URLs and hashes live in
``src/spherepano/materials.py`` (one manifest, used by this script, ``sphere-pano real`` and the
tests that keep SOURCES.md in step). Files go to ./materials (or $SPHERE_PANO_MATERIALS), which
git ignores. Downloads are one at a time from upload.wikimedia.org, honour HTTP 429 Retry-After,
and a hash mismatch deletes the file and exits with status 3.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # works without installing too

import argparse

from spherepano.materials import MATERIALS, HashMismatchError, fetch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download the CC0 source panoramas and check their hashes.")
    ap.add_argument("--scene", action="append", choices=list(MATERIALS), help="only this scene (repeatable)")
    ap.add_argument("--dir", default=None, help="destination (default ./materials or $SPHERE_PANO_MATERIALS)")
    args = ap.parse_args(argv)
    try:
        fetch(args.scene, args.dir)
    except HashMismatchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except OSError as e:
        print(f"error: download failed: {e}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
