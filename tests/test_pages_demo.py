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
    assert "Daanvr" in page and "CC0 1.0" in page and "commons.wikimedia.org" in page
    assert "not a raw" in page  # the derived-set caveat


def test_demo_is_self_contained_and_small() -> None:
    for name in ("index.html", "viewer.html", "panos.js"):
        text = (DEMO / name).read_text()
        assert not re.search(r"(src|href)=\"https?://(?!commons|github)", text)
        assert name == "panos.js" or "cdn" not in text.lower()
    assert sum(f.stat().st_size for f in DEMO.iterdir()) < 1_500_000


def test_demo_panoramas_decode_and_are_2_to_1() -> None:
    js = (DEMO / "panos.js").read_text()
    blobs = re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", js)
    assert len(blobs) == 2
    for b in blobs:
        w, h = Image.open(io.BytesIO(base64.b64decode(b))).size
        assert w == 2 * h


def test_demo_is_current() -> None:
    import make_pages_demo as m

    assert (DEMO / "viewer.html").read_text() == m.viewer_page()
    assert (DEMO / "index.html").read_text() == m.index_page()
