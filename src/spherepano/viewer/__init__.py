"""A tiny local server for the static WebGL 2 viewer (``index.html`` in this package).

The viewer is a single self-contained HTML file. It can also be opened directly from disk or
hosted anywhere static; pass a panorama with ``?src=<url>`` or drop a file onto the page.
"""

from __future__ import annotations

import errno
import http.server
import mimetypes
import os
import shutil
import threading
import urllib.parse
import webbrowser
from importlib import resources


def viewer_html() -> bytes:
    return resources.files(__package__).joinpath("index.html").read_bytes()


def make_handler(image_path: str) -> type[http.server.BaseHTTPRequestHandler]:
    """Build a handler that serves the viewer at ``/`` and exactly one image file, nothing else.

    Only the requested panorama is reachable, so viewing an output that sits next to raw
    (possibly GPS-tagged) photos does not expose those photos, even on localhost.
    """
    image_url = "/" + urllib.parse.quote(os.path.basename(image_path))
    content_type = mimetypes.guess_type(image_path)[0] or "application/octet-stream"

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self, head: bool = False) -> None:
            route = urllib.parse.urlsplit(self.path).path
            if route in ("/", "/index.html"):
                body = viewer_html()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head:
                    self.wfile.write(body)
            elif route == image_url:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(os.path.getsize(image_path)))
                self.end_headers()
                if not head:
                    with open(image_path, "rb") as f:
                        shutil.copyfileobj(f, self.wfile)
            else:
                self.send_error(404)

        def do_HEAD(self) -> None:  # link checkers and curl -I
            self.do_GET(head=True)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return Handler


def bind(port: int, handler: type[http.server.BaseHTTPRequestHandler]) -> http.server.ThreadingHTTPServer:
    """Listen on 127.0.0.1:port, or on any free port if that one is taken."""
    try:
        return http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE or port == 0:
            raise
        print(f"Port {port} is in use; using a free port instead (choose one with --port).", flush=True)
        return http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)


def serve(path: str, port: int = 8723, open_browser: bool = True) -> None:
    """Serve the viewer and one panorama on 127.0.0.1 and open it. Blocks until Ctrl-C."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise SystemExit(f"Not a file: {path}")
    httpd = bind(port, make_handler(path))
    url = f"http://127.0.0.1:{httpd.server_address[1]}/?src={urllib.parse.quote(os.path.basename(path))}"
    print(f"Viewer: {url}  (Ctrl-C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
