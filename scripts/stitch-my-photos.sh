#!/usr/bin/env bash
# Stitch every sphere-panorama set found in a folder of your own photos.
#
#   scripts/stitch-my-photos.sh /path/to/DCIM [extra sphere-pano stitch options]
#
# Results go to ./output/ (git-ignored). GPS is NOT copied into the outputs unless you pass --keep-gps.
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: $0 <photo folder> [sphere-pano stitch options...]" >&2
  exit 2
fi
src="$1"
shift
cd "$(dirname "$0")/.."

echo "== Sets found in $src"
uv run sphere-pano scan "$src"
echo
echo "== Stitching into ./output"
uv run sphere-pano stitch "$src" --out output "$@"
