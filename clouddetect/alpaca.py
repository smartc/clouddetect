"""ASCOM Alpaca server: one SafetyMonitor (device 0), management API and discovery.

IsSafe is the confirmed sky state: Clear is safe; Cloudy, Unknown (no fresh
image past the grace period) and, by default, Daytime are unsafe.  While
holding through the grace period, the held state is reported.

Connected is tracked per ClientID, so one client disconnecting doesn't
disconnect another.  With ``alpaca_strict_connect`` off (the default), IsSafe
reports the real value even to a client that never connected; llamaWatch's
Alpaca monitors read IsSafe without connecting.  With it on, IsSafe is False
until the client connects (strict ASCOM behaviour).
"""

from __future__ import annotations

import errno
import json
import logging
import socket
import threading
from datetime import datetime, timezone

from flask import Flask, jsonify, redirect, request

from . import __version__

log = logging.getLogger(__name__)

INTERFACE_VERSION = 3
NOT_IMPLEMENTED = 0x400
INVALID_VALUE = 0x401
ACTION_NOT_IMPLEMENTED = 0x40C
DISCOVERY_PORT = 32227


def create_app(worker, cfg) -> Flask:
    app = Flask("clouddetect.alpaca")
    lock = threading.Lock()  # not reentrant: never call reply() while holding it
    clients: set[int] = set()
    txn = [0]
    acfg = cfg.alpaca
    setup_url = cfg.public_url + "/settings#alpaca"

    def params() -> dict:
        src = request.form if request.method == "PUT" else request.args
        return {k.lower(): v for k, v in src.items()}

    def ids(p):
        """ClientID / ClientTransactionID: optional unsigned ints (HTTP 400 if malformed)."""
        out = []
        for key in ("clientid", "clienttransactionid"):
            v = p.get(key)
            if v is None or v == "":
                out.append(0)
                continue
            try:
                n = int(v)
            except ValueError:
                return None
            if n < 0 or n > 0xFFFFFFFF:
                return None
            out.append(n)
        return out

    def reply(value=None, err=0, msg="", cid=0, ctid=0):
        with lock:
            txn[0] += 1
            stid = txn[0]
        body = {"ClientTransactionID": ctid, "ServerTransactionID": stid,
                "ErrorNumber": err, "ErrorMessage": msg}
        if value is not None:
            body["Value"] = value
        return jsonify(body)

    def bad(text):
        return text, 400, {"Content-Type": "text/plain"}

    # -- management ----------------------------------------------------------
    @app.get("/management/apiversions")
    def apiversions():
        p = params()
        i = ids(p)
        if i is None:
            return bad("Invalid ClientID or ClientTransactionID")
        return reply([1], cid=i[0], ctid=i[1])

    @app.get("/management/v1/description")
    def description():
        i = ids(params())
        if i is None:
            return bad("Invalid ClientID or ClientTransactionID")
        return reply({"ServerName": "CloudDetect", "Manufacturer": "CloudDetect",
                      "ManufacturerVersion": __version__,
                      "Location": acfg.get("location", "")}, cid=i[0], ctid=i[1])

    @app.get("/management/v1/configureddevices")
    def configured():
        i = ids(params())
        if i is None:
            return bad("Invalid ClientID or ClientTransactionID")
        return reply([{"DeviceName": acfg.get("device_name", "CloudDetect"),
                       "DeviceType": "SafetyMonitor", "DeviceNumber": 0,
                       "UniqueID": cfg.unique_id}], cid=i[0], ctid=i[1])

    @app.get("/setup")
    @app.get("/setup/v1/safetymonitor/<int:dev>/setup")
    def setup(dev=0):
        return redirect(setup_url)

    # -- device ----------------------------------------------------------------
    @app.route("/api/v1/safetymonitor/<int:dev>/<method>", methods=["GET", "PUT"])
    def device(dev, method):
        method = method.lower()
        p = params()
        i = ids(p)
        if i is None:
            return bad("Invalid ClientID or ClientTransactionID")
        cid, ctid = i
        if dev != 0:
            return bad(f"Device number {dev} does not exist")

        def ok(v=None):
            return reply(v, cid=cid, ctid=ctid)

        def err(n, m):
            return reply(None, n, m, cid=cid, ctid=ctid)

        if request.method == "GET":
            if method == "issafe":
                return ok(safe_for(cid))
            if method == "connected":
                with lock:
                    connected = cid in clients
                return ok(connected)
            if method == "connecting":
                return ok(False)
            if method == "description":
                return ok("CloudDetect: machine-learning clear/cloudy detection from the allsky camera")
            if method == "driverinfo":
                return ok(f"CloudDetect Alpaca SafetyMonitor v{__version__}")
            if method == "driverversion":
                return ok(".".join(__version__.split(".")[:2]))
            if method == "interfaceversion":
                return ok(INTERFACE_VERSION)
            if method == "name":
                return ok(acfg.get("device_name", "CloudDetect"))
            if method == "supportedactions":
                return ok([])
            if method == "devicestate":
                return ok([{"Name": "IsSafe", "Value": safe_for(cid)},
                           {"Name": "TimeStamp",
                            "Value": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]}])
            return f"Unknown method {method}", 404, {"Content-Type": "text/plain"}

        # PUT
        if method == "connected":
            v = p.get("connected", "").lower()
            if v not in ("true", "false"):
                return bad("Connected must be True or False")
            set_connected(cid, v == "true")
            return ok()
        if method == "connect":
            set_connected(cid, True)
            return ok()
        if method == "disconnect":
            set_connected(cid, False)
            return ok()
        if method == "action":
            return err(ACTION_NOT_IMPLEMENTED, f"Action {p.get('action', '')} is not implemented")
        if method in ("commandblind", "commandbool", "commandstring"):
            return err(NOT_IMPLEMENTED, f"{method} is not implemented")
        return f"Unknown method {method}", 404, {"Content-Type": "text/plain"}

    def set_connected(cid: int, on: bool) -> None:
        with lock:
            was = cid in clients
            (clients.add if on else clients.discard)(cid)
            if was != on:
                log.info("Alpaca client %d %s", cid, "connected" if on else "disconnected")

    def safe_for(cid: int) -> bool:
        if worker.settings.get("alpaca_strict_connect"):
            with lock:
                if cid not in clients:
                    return False
        return worker.is_safe()

    def client_count() -> int:
        with lock:
            return len(clients)

    app.config["client_count"] = client_count
    return app


class DiscoveryResponder(threading.Thread):
    """Answers Alpaca discovery broadcasts on UDP 32227.

    Binds with SO_REUSEADDR/SO_REUSEPORT so it can share the port with other
    Alpaca servers on this host; that only works if they set the same options.
    If the port is held exclusively, it retries every minute."""

    def __init__(self, alpaca_port: int):
        super().__init__(name="alpaca-discovery", daemon=True)
        self.alpaca_port = alpaca_port
        self.status = "starting"
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        reply = json.dumps({"AlpacaPort": self.alpaca_port}).encode()
        warned = False
        while not self._stop.is_set():
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if hasattr(socket, "SO_REUSEPORT"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                sock.bind(("", DISCOVERY_PORT))
            except OSError as e:
                sock.close()
                self.status = ("port 32227 held by another Alpaca server"
                               if e.errno == errno.EADDRINUSE else f"error: {e}")
                if not warned:
                    log.warning("Alpaca discovery unavailable (%s); retrying every 60 s. "
                                "Clients can still add the device by address.", self.status)
                    warned = True
                self._stop.wait(60)
                continue
            self.status = "listening"
            log.info("Alpaca discovery listening on UDP %d", DISCOVERY_PORT)
            sock.settimeout(1.0)
            try:
                while not self._stop.is_set():
                    try:
                        data, addr = sock.recvfrom(1024)
                    except socket.timeout:
                        continue
                    if data.startswith(b"alpacadiscovery1"):
                        sock.sendto(reply, addr)
            except OSError as e:
                log.warning("Alpaca discovery socket error: %s", e)
            finally:
                sock.close()
