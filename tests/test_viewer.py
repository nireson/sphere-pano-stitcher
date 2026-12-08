"""The viewer server exposes the viewer page and the one requested panorama, nothing else."""

from __future__ import annotations

import http.server
import re
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from spherepano.viewer import bind, make_handler, viewer_html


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
        head = urllib.request.Request(base + "/pano.jpg", method="HEAD")
        with urllib.request.urlopen(head) as resp:  # curl -I and link checkers
            assert resp.status == 200 and resp.headers["Content-Length"] == str(pano.stat().st_size)
            assert resp.read() == b""
        for other in ("/DJI_0001.JPG", "/subdir/"):
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(base + other)
            assert err.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_hidden_attribute_beats_id_display_rules() -> None:
    """Elements toggled with ``el.hidden`` must really disappear, even with an ID rule setting display.

    (A ``#empty { display: flex }`` rule once kept the "drop a panorama here" text over every
    loaded image, because author CSS overrides the browser's built-in ``[hidden]`` style.)
    """
    html = viewer_html().decode()
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important", html)
    for el in set(re.findall(r"\$\('#([\w-]+)'\)\.hidden\s*=", html)):
        assert f'id="{el}"' in html


def test_bind_falls_back_to_a_free_port(capsys: pytest.CaptureFixture[str]) -> None:
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    port = busy.getsockname()[1]
    try:
        httpd = bind(port, http.server.BaseHTTPRequestHandler)
        try:
            assert httpd.server_address[1] not in (port, 0)
            assert "in use" in capsys.readouterr().out
        finally:
            httpd.server_close()
    finally:
        busy.close()
