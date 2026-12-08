#!/usr/bin/env bash
# Regenerate every real-material image in docs/ from scratch: fetch the three CC0 drone spheres
# (hash-checked), cut and stitch the derived sets, score them into docs/real-results.json, draw
# the figures, and record the viewer on the Eyrieux stitch (docs/eyrieux-viewer.webp/.jpg and
# docs/eyrieux-phone.jpg). About 15 minutes on an M4 Max; needs ~30 MB for the sources and
# ~150 MB of scratch output in real-output/ (gitignored, safe to delete afterwards).
#
#   scripts/make_real_demo.sh            full run
#   SKIP_STITCH=1 scripts/make_real_demo.sh   figures + viewer only, from an existing real-output/
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${SKIP_STITCH:-0}" != "1" ]]; then
  uv run sphere-pano fetch
  uv run sphere-pano real --compare --parallax-test --results docs/real-results.json
fi
uv run python scripts/make_real_figures.py
uv run --with playwright python scripts/make_demo.py docs/eyrieux-360.jpg --prefix eyrieux --phone
ls -lh docs/ | grep -E 'eyrieux|crotte|lac-grand-desert|real-'
du -ch docs tests/data | tail -1
