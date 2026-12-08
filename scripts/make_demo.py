"""Record docs/demo.gif and docs/viewer.jpg from the WebGL viewer, frame by frame.

    uv run --with playwright python scripts/make_demo.py [panorama.jpg]

Serves the panorama with the package's own viewer server, opens it in headless Chrome (system
Chrome if installed, else Playwright's Chromium; WebGL through SwiftShader), checks that the page
really shows the image, then steps a scripted camera path through ``window.panoView.set`` and
screenshots every frame. ffmpeg turns the frames into a palette-optimised GIF. Deterministic: no
wall-clock animation is involved, so every run gives the same frames.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path

from playwright.sync_api import sync_playwright

from spherepano.viewer import bind, make_handler

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
VIEW_W, VIEW_H = 800, 450


def ease(x: float) -> float:
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def camera_path() -> list[dict[str, float]]:
    """Look around, swoop into the little planet, spin it, swoop back out."""
    frames: list[dict[str, float]] = []
    start = {"yaw": 0.0, "pitch": -12.0, "fov": 95.0, "k": 0.0}
    for i in range(30):  # slow pan
        t = ease(i / 29)
        frames.append({**start, "yaw": 150 * t, "pitch": -12 - 14 * math.sin(math.pi * t)})
    yaw0 = 150.0
    planet = {"yaw": yaw0, "pitch": -89.9, "fov": 270.0, "k": 1.0}
    for i in range(1, 19):  # swoop in
        t = ease(i / 18)
        frames.append({key: start_v + (planet[key] - start_v) * t for key, start_v in {**start, "yaw": yaw0}.items()})
    for i in range(1, 19):  # spin the planet
        frames.append({**planet, "yaw": yaw0 + 90 * ease(i / 18)})
    back = {**start, "yaw": yaw0 + 90}
    for i in range(1, 19):  # and out again
        t = ease(i / 18)
        frames.append({key: planet[key] + (back[key] - planet[key]) * t for key in planet} | {"yaw": yaw0 + 90})
    frames += [back] * 4
    return frames


def main() -> None:
    pano = Path(sys.argv[1] if len(sys.argv) > 1 else DOCS / "synthetic-equirect.jpg").resolve()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed to assemble the GIF")
    httpd = bind(0, make_handler(str(pano)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}/?src={urllib.parse.quote(pano.name)}"
    tmp = Path(tempfile.mkdtemp(prefix="spherepano-gif-"))
    try:
        with sync_playwright() as pw:
            kw = {"executable_path": CHROME} if os.path.exists(CHROME) else {}
            browser = pw.chromium.launch(
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"], **kw
            )
            page = browser.new_page(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=1)

            # 1. a still of the normal UI (help pill, controls), as a visitor first sees it
            page.goto(base)
            page.wait_for_selector("body[data-ready='1']", timeout=30000)
            if page.is_visible("#empty"):
                raise SystemExit("viewer bug: the empty-state overlay is still visible after loading")
            page.evaluate("panoView.set({yaw: 20, pitch: -14, fov: 95, k: 0})")
            page.screenshot(path=str(tmp / "viewer.png"))

            # 2. the scripted camera path, one screenshot per frame
            page.goto(base + "&script")
            page.wait_for_selector("body[data-ready='1']", timeout=30000)
            for i, f in enumerate(camera_path()):
                page.evaluate("s => panoView.set(s)", f)
                page.screenshot(path=str(tmp / f"f_{i:03d}.png"))
            browser.close()

        DOCS.mkdir(exist_ok=True)
        still = ["-i", str(tmp / "viewer.png"), "-q:v", "3", str(DOCS / "viewer.jpg")]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *still], check=True)
        gif = DOCS / "demo.gif"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "12",
                "-i",
                str(tmp / "f_%03d.png"),
                "-vf",
                "scale=520:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48:stats_mode=diff[p];"
                "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                str(gif),
            ],
            check=True,
        )
        print(f"{gif.relative_to(ROOT)}  {gif.stat().st_size / 1e6:.1f} MB")
        print(f"{(DOCS / 'viewer.jpg').relative_to(ROOT)}  {(DOCS / 'viewer.jpg').stat().st_size // 1024} KB")
    finally:
        httpd.shutdown()
        httpd.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
