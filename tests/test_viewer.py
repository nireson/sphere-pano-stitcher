"""The viewer server exposes the viewer page and the one requested panorama, nothing else."""

from __future__ import annotations

import http.server
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from spherepano.viewer import make_handler


def test_serves_only_requested_file(tmp_path: Path) -> None:
    pano = tmp_path / "pano.jpg"
    pano.write_bytes(b"\xff\xd8fake\xff\xd9")
    (tmp_path / "DJI_0001.JPG").write_bytes(b"private")

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(str(pano)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/") as resp:
            assert b"<html" in resp.read().lower()
        with urllib.request.urlopen(base + "/pano.jpg") as resp:
            assert resp.read() == pano.read_bytes()
        for other in ("/DJI_0001.JPG", "/subdir/"):
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(base + other)
            assert err.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
