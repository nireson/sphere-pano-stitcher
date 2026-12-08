#!/usr/bin/env bash
# Regenerate every image in docs/ from synthetic data: the figures, docs/results.json, the sample
# report, the viewer still and the demo animation. Needs uv and ffmpeg; the animation step also
# fetches Playwright via uv and uses system Chrome if it is installed (otherwise run
# `uv run --with playwright playwright install chromium`).
set -euo pipefail
cd "$(dirname "$0")/.."
work="$(mktemp -d -t spherepano-figures)"
trap 'rm -rf "$work"' EXIT

uv run python scripts/make_figures.py --work "$work"
# the viewer recording uses a sharper 4096 px stitch of the same synthetic photos, with the
# normal sky/ground tone balance a real stitch would get
uv run sphere-pano stitch "$work/photos" -o "$work/big" --width 4096 --north --no-planet > /dev/null
# named so the viewer's title chip says it is synthetic
cp "$(ls "$work"/big/*_360_4096x2048.jpg)" "$work/synthetic_360_4096x2048.jpg"
uv run --with playwright python scripts/make_demo.py "$work/synthetic_360_4096x2048.jpg"
ls -lh docs/
