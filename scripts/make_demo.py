"""Record docs/demo.webp and docs/viewer.jpg from the WebGL viewer, frame by frame.

    uv run --with playwright python scripts/make_demo.py [panorama.jpg] [--prefix NAME] [--phone]

Without ``--prefix`` it writes docs/demo.webp and docs/viewer.jpg (the synthetic scene). With
``--prefix eyrieux`` it writes docs/eyrieux-viewer.webp and docs/eyrieux-viewer.jpg instead, and
``--phone`` adds docs/<prefix>-phone.jpg, the viewer at a 390 x 844 phone viewport. The run fails
if the page logs a console error or an uncaught exception.

Serves the panorama with the package's own viewer server, opens it in headless Chrome (system
Chrome if installed, else Playwright's Chromium; WebGL through SwiftShader), checks that the page
really shows the image, then steps a scripted camera path through ``window.panoView.set`` and
screenshots every frame. Pillow writes a full-colour animated WebP: at 800 px it is about a
tenth the size of an equivalent GIF and has no palette banding in the sky. Deterministic: no
wall-clock animation is involved, so every run gives the same frames.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
from pathlib import Path

from playwright.sync_api import sync_playwright

from spherepano.viewer import bind, make_handler

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
VIEW_W, VIEW_H = 1280, 720
OUT_W = 800  # width of the animation in the README
FPS = 10
BITEXACT = ["-fflags", "+bitexact", "-flags:v", "+bitexact"]  # no "Lavc" comment segment in the JPEG
STILL = "{yaw: 40, pitch: -55, fov: 150, k: 0.5}"  # the viewer still's camera


def ease(x: float) -> float:
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def camera_path() -> list[dict[str, float]]:
    """Look around, swoop into the little planet, spin it, swoop back out."""
    frames: list[dict[str, float]] = []
    start = {"yaw": 0.0, "pitch": -12.0, "fov": 95.0, "k": 0.0}
    for i in range(22):  # slow pan
        t = ease(i / 21)
        frames.append({**start, "yaw": 150 * t, "pitch": -12 - 14 * math.sin(math.pi * t)})
    yaw0 = 150.0
    planet = {"yaw": yaw0, "pitch": -89.9, "fov": 270.0, "k": 1.0}
    for i in range(1, 14):  # swoop in
        t = ease(i / 13)
        frames.append({key: start_v + (planet[key] - start_v) * t for key, start_v in {**start, "yaw": yaw0}.items()})
    for i in range(1, 15):  # spin the planet
        frames.append({**planet, "yaw": yaw0 + 90 * ease(i / 14)})
    back = {**start, "yaw": yaw0 + 90}
    for i in range(1, 14):  # and out again
        t = ease(i / 13)
        frames.append({key: planet[key] + (back[key] - planet[key]) * t for key in planet} | {"yaw": yaw0 + 90})
    frames += [back] * 4
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("panorama", nargs="?", default=str(DOCS / "synthetic-equirect.jpg"))
    ap.add_argument("--prefix", default="", help="name outputs docs/<prefix>-viewer.webp/.jpg")
    ap.add_argument("--phone", action="store_true", help="also save docs/<prefix>-phone.jpg (390 x 844)")
    a = ap.parse_args()
    pano = Path(a.panorama).resolve()
    webp = DOCS / (f"{a.prefix}-viewer.webp" if a.prefix else "demo.webp")
    still_path = DOCS / (f"{a.prefix}-viewer.jpg" if a.prefix else "viewer.jpg")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed for the viewer still")
    httpd = bind(0, make_handler(str(pano)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}/?src={urllib.parse.quote(pano.name)}"
    tmp = Path(tempfile.mkdtemp(prefix="spherepano-gif-"))
    errors: list[str] = []

    def watch(page) -> None:  # type: ignore[no-untyped-def]
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))

    try:
        with sync_playwright() as pw:
            kw = {"executable_path": CHROME} if os.path.exists(CHROME) else {}
            browser = pw.chromium.launch(
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"], **kw
            )
            # recorded at 960 x 540 CSS px and 2x, so the UI text stays legible at README width
            page = browser.new_page(viewport={"width": 960, "height": 540}, device_scale_factor=2)
            watch(page)
            # 1. a still of the normal UI (help pill, controls), as a visitor first sees it
            page.goto(base)
            page.wait_for_selector("body[data-ready='1']", timeout=30000)
            if page.is_visible("#empty"):
                raise SystemExit("viewer bug: the empty-state overlay is still visible after loading")
            # halfway into the little-planet projection: something the hero animation passes quickly
            page.evaluate(f"panoView.set({STILL})")
            page.screenshot(path=str(tmp / "viewer.png"))

            if a.phone and a.prefix:  # the normal UI at phone width, as a visitor first sees it
                ph = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
                watch(ph)
                ph.goto(base)
                ph.wait_for_selector("body[data-ready='1']", timeout=30000)
                ph.evaluate("panoView.set({yaw: 150, pitch: -18, fov: 100, k: 0})")
                ph.screenshot(path=str(tmp / "phone.png"))
                ph.close()

            # 2. the scripted camera path, one screenshot per frame
            page.close()
            page = browser.new_page(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=1)
            watch(page)
            page.goto(base + "&script")
            page.wait_for_selector("body[data-ready='1']", timeout=30000)
            for i, f in enumerate(camera_path()):
                page.evaluate("s => panoView.set(s)", f)
                page.screenshot(path=str(tmp / f"f_{i:03d}.png"))
            browser.close()
        if errors:
            raise SystemExit("viewer logged errors:\n  " + "\n  ".join(errors))

        DOCS.mkdir(exist_ok=True)
        still = ["-i", str(tmp / "viewer.png"), "-vf", "scale=1600:900:flags=lanczos", "-q:v", "3"]
        still.append(str(still_path))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *still[:-1], *BITEXACT, still[-1]], check=True)
        from PIL import Image

        frames = []
        for f in sorted(tmp.glob("f_*.png")):
            im = Image.open(f).convert("RGB")
            frames.append(im.resize((OUT_W, round(im.height * OUT_W / im.width)), Image.LANCZOS))
        if (tmp / "phone.png").exists():
            phone = DOCS / f"{a.prefix}-phone.jpg"
            cmd = ["-i", str(tmp / "phone.png"), "-vf", "scale=390:844:flags=lanczos", "-q:v", "3", str(phone)]
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", *cmd[:-1], *BITEXACT, cmd[-1]],
                check=True,
            )
            print(f"{phone.relative_to(ROOT)}  {phone.stat().st_size // 1024} KB")
        frames[0].save(
            webp, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, quality=72, method=6
        )
        print(f"{webp.relative_to(ROOT)}  {webp.stat().st_size / 1e6:.1f} MB")
        print(f"{still_path.relative_to(ROOT)}  {still_path.stat().st_size // 1024} KB")
    finally:
        httpd.shutdown()
        httpd.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
