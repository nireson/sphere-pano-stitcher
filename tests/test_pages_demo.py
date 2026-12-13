"""The committed docs/demo/ page is self-contained and carries its credits."""

from __future__ import annotations

import base64
import io
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs" / "demo"
sys.path.insert(0, str(ROOT / "scripts"))


def test_demo_has_credit_and_licence() -> None:
    page = (DEMO / "index.html").read_text()
    assert "Nelson Ireson" in page and "CC BY 4.0" in page  # the default, real capture
    assert "Daanvr" in page and "CC0 1.0" in page and "commons.wikimedia.org" in page
    assert "not a raw" in page  # the derived-set caveat
    assert 'src="viewer.html?src=inlet"' in page  # the real capture is the default


def test_demo_default_panorama_is_a_2_to_1_jpeg_without_location() -> None:
    data = (DEMO / "inlet-360.jpg").read_bytes()
    im = Image.open(io.BytesIO(data))
    assert im.size == (6144, 3072)
    assert len(data) < 4_000_000
    assert not im.getexif() and "xmp" not in im.info  # Pillow-encoded: no EXIF, no XMP, so no GPS


def test_demo_is_self_contained_and_small() -> None:
    for name in ("index.html", "viewer.html", "panos.js"):
        text = (DEMO / name).read_text()
        assert not re.search(r"(src|href)=\"https?://(?!commons|github|creativecommons)", text)
        assert name == "panos.js" or "cdn" not in text.lower()
    assert sum(f.stat().st_size for f in DEMO.iterdir() if f.suffix != ".jpg") < 1_500_000


def test_demo_panoramas_decode_and_are_2_to_1() -> None:
    js = (DEMO / "panos.js").read_text()
    blobs = re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", js)
    assert len(blobs) == 1  # the secondary, synthetic-benchmark panorama
    assert '"inlet": "inlet-360.jpg"' in js
    for b in blobs:
        w, h = Image.open(io.BytesIO(base64.b64decode(b))).size
        assert w == 2 * h


def test_demo_is_current() -> None:
    import make_pages_demo as m

    assert (DEMO / "viewer.html").read_text() == m.viewer_page()
    assert (DEMO / "index.html").read_text() == m.index_page()
    assert (DEMO / "panos.js").read_text() == m.panos_js()
