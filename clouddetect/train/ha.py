"""Fetch hourly long-term statistics (mean/min/max) from Home Assistant.

Long-term statistics are only offered over the WebSocket API.  Needs the
``websockets`` package (requirements-training.txt).
"""

from __future__ import annotations

import json
import ssl
from datetime import datetime, timezone
from pathlib import Path


def fetch(url: str, token: str, entity_ids: list[str], start: datetime, end: datetime,
          verify_ssl: bool = True) -> dict:
    """{entity_id: [{"start": ms, "mean": .., "min": .., "max": ..}, ...]} for each hour."""
    from websockets.sync.client import connect

    ws_url = url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://") + "/api/websocket"
    ctx = None
    if ws_url.startswith("wss://"):
        ctx = ssl.create_default_context()
        if not verify_ssl:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
    with connect(ws_url, ssl=ctx, max_size=None, open_timeout=15) as ws:
        json.loads(ws.recv())                                   # auth_required
        ws.send(json.dumps({"type": "auth", "access_token": token}))
        reply = json.loads(ws.recv())
        if reply.get("type") != "auth_ok":
            raise PermissionError(f"Home Assistant refused the token: {reply.get('message', reply)}")
        iso = lambda t: t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
        ws.send(json.dumps({"id": 1, "type": "recorder/statistics_during_period",
                            "start_time": iso(start), "end_time": iso(end),
                            "statistic_ids": entity_ids, "period": "hour",
                            "types": ["mean", "min", "max"]}))
        reply = json.loads(ws.recv())
        if not reply.get("success"):
            raise RuntimeError(f"statistics request failed: {reply.get('error')}")
        return reply["result"]


def read_token(path: Path) -> str:
    token = path.read_text().strip()
    if not token:
        raise ValueError(f"{path} is empty")
    return token
