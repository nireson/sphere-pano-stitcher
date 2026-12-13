"""Build docs/demo/: a static, GitHub-Pages-ready page around the bundled WebGL viewer.

    uv run python scripts/make_pages_demo.py

Writes docs/demo/index.html (credits, licence, a viewer frame), docs/demo/viewer.html (a copy of
src/spherepano/viewer/index.html that can find its panoramas) and docs/demo/panos.js (where each
panorama lives). The default panorama is this pipeline's stitch of my own DJI Air 3S sphere,
docs/demo/inlet-360.jpg (6144 x 3072), written from a stitch by:

    uv run python scripts/make_pages_demo.py --inlet stitched/pano_..._360_17408x8704.jpg

It is a sibling file, so it needs a web server (GitHub Pages is one); opened from disk (file://)
only the secondary panorama, embedded as a base64 JPEG, loads.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
from pathlib import Path

from PIL import Image

from spherepano.materials import MATERIALS
from spherepano.viewer import viewer_html

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo"

INLET = "inlet-360.jpg"  # served next to the page, not embedded
INLET_LABEL = "Coastal inlet (real capture)"
# secondary: key, label, stitched panorama in docs/, width and JPEG quality to embed, description
PANOS = [
    (
        "eyrieux",
        "Eyrieux valley (synthetic benchmark)",
        "eyrieux-360.jpg",
        3072,
        74,
        "River valley, fields and a village.",
    ),
]

FETCH_OLD = "fetch(src).then((r) => {"
FETCH_NEW = "fetch((window.PANOS && window.PANOS[src]) || src).then((r) => {"
NAME_OLD = "const name = decodeURIComponent(src.split('/').pop());"
NAME_NEW = "const name = (window.PANO_TITLES && window.PANO_TITLES[src]) || decodeURIComponent(src.split('/').pop());"
TAIL = "<script>\n"


def encode(path: Path, width: int, quality: int) -> bytes:
    im = Image.open(path).convert("RGB")
    im = im.resize((width, width // 2), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True, progressive=True)
    return buf.getvalue()


def viewer_page() -> str:
    page = viewer_html().decode()
    for old in (FETCH_OLD, NAME_OLD):
        if page.count(old) != 1:
            raise SystemExit(f"viewer changed: expected exactly one {old!r}")
    page = page.replace(FETCH_OLD, FETCH_NEW).replace(NAME_OLD, NAME_NEW)
    if page.count(TAIL) != 1:
        raise SystemExit("viewer changed: cannot find the main script tag")
    return page.replace(TAIL, '<script src="panos.js"></script>\n' + TAIL)


def panos_js() -> str:
    data = [f'  "inlet": "{INLET}"']
    titles = [f'  "inlet": "{INLET_LABEL}"']
    for key, label, fname, width, q, _ in PANOS:
        b64 = base64.b64encode(encode(ROOT / "docs" / fname, width, q)).decode()
        data.append(f'  "{key}": "data:image/jpeg;base64,{b64}"')
        titles.append(f'  "{key}": "{label}"')
    return "window.PANOS = {\n" + ",\n".join(data) + "\n};\nwindow.PANO_TITLES = {\n" + ",\n".join(titles) + "\n};\n"


def index_page() -> str:
    first = "inlet"
    pressed = ' aria-pressed="true"'
    keys = [(first, INLET_LABEL)] + [(k, label) for k, label, *_ in PANOS]
    buttons = "\n".join(
        f'      <button type="button" data-key="{k}"{pressed if k == first else ""}>{html.escape(label)}</button>'
        for k, label in keys
    )
    credits = "\n".join(
        f"      <li><b>{html.escape(label)}.</b> {html.escape(desc)} Source: "
        f'<a href="{html.escape(MATERIALS[k].page)}">"{html.escape(MATERIALS[k].title)}"</a> by '
        f"{html.escape(MATERIALS[k].creator)}, {html.escape(MATERIALS[k].licence)}.</li>"
        for k, label, _f, _w, _q, desc in PANOS
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>sphere-pano-stitcher: 360 demo</title>
<style>
  :root {{ --ink: #1b1d21; --muted: #5a6068; --line: #d9d6cf; --paper: #f7f5f0; --accent: #a4560a; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--paper); color: var(--ink);
    font: 17px/1.55 Georgia, "Iowan Old Style", "Times New Roman", serif; }}
  main {{ max-width: 860px; margin: 0 auto; padding: 40px 20px 56px; }}
  h1 {{ font-size: 2rem; line-height: 1.15; margin: 0 0 .4em; font-weight: 600; }}
  p {{ margin: 0 0 1em; }}
  a {{ color: var(--accent); }}
  .lede {{ color: var(--muted); }}
  .frame {{ border: 1px solid var(--line); background: #000; border-radius: 6px; overflow: hidden;
    aspect-ratio: 16 / 10; width: 100%; }}
  .frame iframe {{ border: 0; width: 100%; height: 100%; display: block; }}
  .pick {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 6px; font: 15px system-ui, sans-serif; }}
  .pick button {{ font: inherit; padding: 7px 14px; border: 1px solid var(--line); border-radius: 999px;
    background: #fff; color: var(--ink); cursor: pointer; }}
  .pick button[aria-pressed="true"] {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .pick button:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
  .hint {{ font: 14px system-ui, sans-serif; color: var(--muted); margin: 0 0 28px; }}
  h2 {{ font-size: 1.1rem; margin: 1.6em 0 .5em; font-weight: 600; }}
  ul {{ padding-left: 1.2em; margin: 0 0 1em; }}
  li {{ margin-bottom: .5em; }}
  .small {{ font-size: .92rem; color: var(--muted); }}
  @media (max-width: 560px) {{ h1 {{ font-size: 1.6rem; }} .frame {{ aspect-ratio: 4 / 5; }} }}
</style>
</head>
<body>
<main>
  <h1>A drone sphere panorama, stitched from 33 raw frames</h1>
  <p class="lede">Drag to look around, scroll or pinch to zoom, and try the little planet button. This is the
  viewer that <code>sphere-pano</code> writes next to every stitch, running from a single static page.</p>

  <div class="frame"><iframe id="v" src="viewer.html?src={first}" title="360 viewer" allow="fullscreen"></iframe></div>
  <div class="pick" role="group" aria-label="Choose a panorama">
{buttons}
  </div>
  <p class="hint">WebGL 2 is needed. The default panorama is 6,144 px wide (2.4 MB); the native stitch is
  17,408 px. The sky within about 15&deg; of straight up was not photographed and is filled.</p>

  <h2>What you are looking at</h2>
  <p><b>Coastal inlet</b> is the default: 33 untouched frames from my own DJI Air 3S sphere
  panorama, shot at about 47 m over an inlet with islands, stitched by <code>sphere-pano</code> with
  no manual editing. Numbers for the run are in the
  <a href="https://github.com/nireson/sphere-pano-stitcher#results-on-a-real-drone-capture">README</a>.</p>
  <p><b>Eyrieux valley</b> is a synthetic benchmark: real photographs, but not a raw capture. The tool
  cut a 25-frame shot set (with simulated gimbal error, exposure shifts and lens distortion) out of a
  CC0 drone sphere that a DJI Mini 3 Pro had already stitched, then stitched those frames from scratch,
  so the result can be scored against a known answer
  (<a href="https://github.com/nireson/sphere-pano-stitcher/blob/main/docs/derived-sets.md">details</a>).</p>

  <h2>Credits and licence</h2>
  <ul>
      <li><b>{INLET_LABEL}.</b> Photographs by Nelson Ireson, 2026, licensed
      <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Downscaled, GPS removed.</li>
{credits}
  </ul>
  <p class="small">CC0 1.0 requires no credit; it is given anyway. Wikimedia, the creator and DJI are not
  involved with and do not endorse this project. Code: MIT, Nelson Ireson.</p>
</main>
<script>
  const frame = document.getElementById('v');
  const buttons = document.querySelectorAll('.pick button');
  buttons.forEach((b) => b.addEventListener('click', () => {{
    buttons.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    frame.src = 'viewer.html?src=' + b.dataset.key;
  }}));
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inlet", type=Path, help="native stitch to re-encode as docs/demo/inlet-360.jpg")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.inlet:
        Image.MAX_IMAGE_PIXELS = None
        (OUT / INLET).write_bytes(encode(a.inlet, 6144, 82))
    (OUT / "viewer.html").write_text(viewer_page())
    (OUT / "panos.js").write_text(panos_js())
    (OUT / "index.html").write_text(index_page())
    for f in sorted(OUT.iterdir()):
        print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
