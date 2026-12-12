import http.server
import threading
import time
from email.utils import formatdate

import pytest

from clouddetect.source import ImageSource

JPEG = b"\xff\xd8\xff\xe0fakejpeg"


class Handler(http.server.BaseHTTPRequestHandler):
    body = JPEG
    mtime = time.time()
    hits = []

    def do_GET(self):  # noqa: N802
        lm = formatdate(self.mtime, usegmt=True)
        Handler.hits.append(dict(self.headers))
        if self.headers.get("If-None-Match") == '"v1"':
            self.send_response(304)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("ETag", '"v1"')
        self.send_header("Last-Modified", lm)
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.stopped = False
    yield f"http://127.0.0.1:{srv.server_port}/latest.jpg", srv
    if not srv.stopped:
        srv.shutdown()
        srv.server_close()


def test_http_fresh_then_304(server):
    url, _ = server
    Handler.mtime = time.time()
    s = ImageSource()
    f = s.fetch(url, 5, True, 300)
    assert f.status == "fresh" and f.is_new and f.data == JPEG
    f = s.fetch(url, 5, True, 300)
    assert f.status == "fresh" and not f.is_new and f.data == JPEG
    assert Handler.hits[-1].get("If-None-Match") == '"v1"'


def test_http_stale(server):
    url, _ = server
    Handler.mtime = time.time() - 3600
    f = ImageSource().fetch(url, 5, True, 300)
    assert f.status == "stale" and f.data == JPEG


def test_unreachable_keeps_last_image(server):
    url, srv = server
    Handler.mtime = time.time()
    s = ImageSource()
    s.fetch(url, 5, True, 300)
    srv.shutdown()
    srv.server_close()
    srv.stopped = True
    f = s.fetch(url, 1, True, 300)
    assert f.status == "unreachable" and f.data == JPEG and not f.is_new
    assert s.failures == 1 and s.last_error


def test_file_source(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_bytes(JPEG)
    s = ImageSource()
    assert s.fetch(str(p), 5, True, 300).is_new
    assert not s.fetch(str(p), 5, True, 300).is_new
    p.unlink()
    assert s.fetch(str(p), 5, True, 300).status == "unreachable"
