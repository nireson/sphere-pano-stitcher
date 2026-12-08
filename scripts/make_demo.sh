#!/usr/bin/env bash
# Regenerate every image in docs/ from synthetic data: the figures, docs/results.json, the viewer
# still and docs/demo.gif. Needs uv and ffmpeg; the GIF step also fetches Playwright via uv and uses
# system Chrome if it is installed (otherwise run `uv run --with playwright playwright install chromium`).
set -euo pipefail
cd "$(dirname "$0")/.."
work="$(mktemp -d -t spherepano-figures)"
trap 'rm -rf "$work"' EXIT

uv run python scripts/make_figures.py --work "$work"
uv run --with playwright python scripts/make_demo.py "$work/stitched/synthetic_360_2048x1024.jpg"
ls -lh docs/
