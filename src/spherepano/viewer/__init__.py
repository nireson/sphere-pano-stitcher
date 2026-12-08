"""A tiny local server for the static WebGL 2 viewer (``index.html`` in this package).

The viewer is a single self-contained HTML file. It can also be opened directly from disk or
hosted anywhere static; pass a panorama with ``?src=<url>`` or drop a file onto the page.
"""

from __future__ import annotations

import functools
import http.server
import os
import threading
import urllib.parse
import webbrowser
from importlib import resources


def viewer_html() -> bytes:
    return resources.files(__package__).joinpath("index.html").read_bytes()


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Serves the viewer at ``/`` and files from one directory everywhere else."""

    def do_GET(self) -> None:
        if urllib.parse.urlsplit(self.path).path in ("/", "/index.html"):
            body = viewer_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def list_directory(self, path):  # type: ignore[override]
        self.send_error(404)
        return None

    def log_message(self, format: str, *args: object) -> None:
        pass


def serve(path: str, port: int = 8723, open_browser: bool = True) -> None:
    """Serve ``path``'s folder on 127.0.0.1 and open the viewer on it. Blocks until Ctrl-C."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise SystemExit(f"Not a file: {path}")
    handler = functools.partial(_Handler, directory=os.path.dirname(path))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/?src={urllib.parse.quote(os.path.basename(path))}"
    print(f"Viewer: {url}  (Ctrl-C to stop)")
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
