"""Render captured terminal output as a PNG in a terminal-window frame.

Reproduces docs/cli-demo-report.png from the real command output:

    mkdir -p /tmp/spt && cd /tmp/spt
    uv run --project /path/to/repo sphere-pano demo -o demo-out > demo.txt
    python scripts/render_terminal.py demo.txt docs/cli-demo-report.png \
        --command "sphere-pano demo -o demo-out" --tail 13

The text is shown exactly as captured (nothing is typed or edited); --tail keeps the last N
lines, and the first line of the frame is the command, as it was typed. Needs Google Chrome
(or Chromium) for the screenshot and Pillow for the crop. ANSI colour codes, if any, are
stripped: the tool prints plain text.
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
]
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

PAGE = """<!DOCTYPE html><meta charset="utf-8"><style>
html{{background:#e9e6df}}
body{{margin:0;background:#e9e6df;padding:40px;width:{width}px;box-sizing:content-box}}
.win{{background:#17181c;border-radius:12px;overflow:hidden;box-shadow:0 14px 36px rgba(0,0,0,.28)}}
.bar{{background:#2a2d35;height:34px;position:relative;text-align:center;color:#a9adb8;
  font:13px -apple-system,Helvetica,sans-serif;line-height:34px}}
.dots{{position:absolute;left:14px;top:0;height:34px;display:flex;align-items:center}}
.dots i{{display:block;width:12px;height:12px;border-radius:6px;margin-right:8px}}
pre{{margin:0;padding:18px 20px 22px;color:#e6e6e6;font:14px/1.45 Menlo,"DejaVu Sans Mono",monospace;
  white-space:pre}}
.p{{color:#7ee787}}.c{{font-weight:700;color:#fff}}
</style><div class="win"><div class="bar"><span class="dots"><i style="background:#ff5f57"></i><i
style="background:#febc2e"></i><i style="background:#28c840"></i></span>{title}</div>
<pre><span class="p">$</span> <span class="c">{command}</span>
{body}</pre></div>"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("text", type=Path, help="captured stdout/stderr of the command")
    ap.add_argument("out", type=Path, help="output PNG")
    ap.add_argument("--command", required=True, help="the command line that produced the text")
    ap.add_argument("--tail", type=int, default=0, help="keep only the last N lines")
    ap.add_argument("--width", type=int, default=1000, help="frame width in CSS px")
    ap.add_argument("--scale", type=float, default=0.75, help="downscale from the 2x capture")
    a = ap.parse_args()

    lines = ANSI.sub("", a.text.read_text()).rstrip("\n").split("\n")
    if a.tail:
        lines = lines[-a.tail :]
    page = PAGE.format(
        width=a.width,
        title=html.escape(a.command),
        command=html.escape(a.command),
        body=html.escape("\n".join(lines)),
    )
    chrome = next((c for c in CHROME_CANDIDATES if shutil.which(c) or Path(c).exists()), None)
    if chrome is None:
        sys.exit("Chrome or Chromium not found")
    with tempfile.TemporaryDirectory() as td:
        src, shot = Path(td, "t.html"), Path(td, "t.png")
        src.write_text(page)
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={a.width + 80},1400",
                f"--screenshot={shot}",
                src.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
        im = Image.open(shot).convert("RGB")
    im = im.crop((0, 0, (a.width + 80) * 2, 1400 * 2))  # headless pads the shot with black
    bg = Image.new("RGB", im.size, im.getpixel((2, 2)))
    box = ImageChops.difference(im, bg).getbbox()
    pad = 24  # a little margin beyond the window and its shadow
    im = im.crop(
        (max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height))
    )
    im = im.resize((round(im.width * a.scale), round(im.height * a.scale)), Image.LANCZOS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    im.save(a.out, optimize=True)
    print(f"{a.out} {im.width}x{im.height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
