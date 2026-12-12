"""Fetch the allsky image over HTTP (or from a local file) and track its freshness.

Freshness states:

* ``fresh``: the last request worked and the image is newer than ``stale_after``.
* ``stale``: the server answers, but the image hasn't changed for ``stale_after``
  seconds (camera or indi-allsky stopped, server still up).
* ``unreachable``: the last request failed (the camera host offline, network down).
* ``never``: no request has worked since start-up.

The image's time comes from the HTTP ``Last-Modified`` header (or the file's
mtime).  If neither is available, it's the time the content last changed.
Conditional requests (ETag / If-Modified-Since) mean an unchanged image costs
a 304 rather than a full download.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

log = logging.getLogger(__name__)


@dataclass
class Fetch:
    status: str                 # fresh | stale | unreachable | never
    data: bytes | None          # current image bytes (last good, if any)
    is_new: bool                # a different image from the previous fetch
    image_time: float | None    # epoch seconds the image was taken / modified
    error: str | None = None


class ImageSource:
    def __init__(self):
        self.url: str = ""
        self.data: bytes | None = None
        self.digest: str | None = None
        self.image_time: float | None = None
        self.etag: str | None = None
        self.last_modified: str | None = None
        self.last_ok: float | None = None       # last successful request
        self.last_attempt: float | None = None
        self.last_error: str | None = None
        self.failures = 0
        self.status = "never"
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "CloudDetect"

    def _reset(self, url: str) -> None:
        log.info("Image source set to %s", url)
        self.url = url
        self.etag = self.last_modified = None
        self.digest = None

    def fetch(self, url: str, timeout: float, verify: bool, stale_after: float) -> Fetch:
        if url != self.url:
            self._reset(url)
        now = time.time()
        self.last_attempt = now
        try:
            if url.startswith(("http://", "https://")):
                data, img_time = self._fetch_http(url, timeout, verify)
            else:
                data, img_time = self._fetch_file(url)
        except Exception as e:  # noqa: BLE001 - any failure means unreachable
            self.failures += 1
            self.last_error = _short_error(e)
            if self.failures == 1 or self.failures % 30 == 0:
                log.warning("Image fetch failed (%d in a row): %s", self.failures, self.last_error)
            self.status = "unreachable"
            return Fetch(self.status, self.data, False, self.image_time, self.last_error)

        if self.failures:
            log.info("Image source reachable again after %d failures", self.failures)
        self.failures = 0
        self.last_error = None
        self.last_ok = now

        is_new = False
        if data is not None:
            digest = hashlib.sha1(data).hexdigest()
            if digest != self.digest:
                is_new = True
                self.digest = digest
                self.data = data
                self.image_time = img_time or now

        age = now - self.image_time if self.image_time else None
        self.status = "stale" if age is not None and age > stale_after else "fresh"
        return Fetch(self.status, self.data, is_new, self.image_time)

    def _fetch_http(self, url, timeout, verify):
        headers = {}
        if self.data is not None:
            if self.etag:
                headers["If-None-Match"] = self.etag
            if self.last_modified:
                headers["If-Modified-Since"] = self.last_modified
        r = self.session.get(url, headers=headers, timeout=timeout, verify=verify)
        if r.status_code == 304:
            return None, None
        r.raise_for_status()
        ctype = r.headers.get("Content-Type", "")
        if not ctype.startswith("image/"):
            raise ValueError(f"not an image (Content-Type {ctype or 'missing'})")
        self.etag = r.headers.get("ETag")
        self.last_modified = r.headers.get("Last-Modified")
        img_time = None
        if self.last_modified:
            try:
                img_time = parsedate_to_datetime(self.last_modified).timestamp()
            except (TypeError, ValueError):
                pass
        return r.content, img_time

    def _fetch_file(self, url):
        path = Path(url[len("file://"):] if url.startswith("file://") else url)
        st = path.stat()
        if self.data is not None and self.image_time == st.st_mtime:
            return None, st.st_mtime
        return path.read_bytes(), st.st_mtime

    def info(self) -> dict:
        now = time.time()
        return {
            "url": self.url,
            "status": self.status,
            "image_time": self.image_time,
            "image_age": now - self.image_time if self.image_time else None,
            "last_ok": self.last_ok,
            "last_ok_age": now - self.last_ok if self.last_ok else None,
            "last_error": self.last_error,
            "failures": self.failures,
            "bytes": len(self.data) if self.data else 0,
        }


def _short_error(e: Exception) -> str:
    if isinstance(e, requests.ConnectionError):
        return "connection failed (host offline or unreachable)"
    if isinstance(e, requests.Timeout):
        return "request timed out"
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return f"HTTP {e.response.status_code}"
    return str(e)[:200]
