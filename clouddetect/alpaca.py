"""ASCOM Alpaca server: a SafetyMonitor and a Switch (both device 0), the
management API and discovery.

SafetyMonitor
    IsSafe is the confirmed sky state: Clear is safe; Cloudy, Unknown (no fresh
    image past the grace period) and, by default, Daytime are unsafe.  While the
    grace period holds a state, the held state is reported.

Switch (read-only), for "should I image?" decisions rather than safety:
    0 Cloudy             True when Cloudy or Unknown; False when Clear or Daytime
    1 Clear              True only when Clear (fresh or held)
    2 Cloud probability  P(cloudy) of the latest reading, 0-100 %
    3 Image fresh        True when the latest image is fresh
    4 Daytime            True while detection is paused for daylight

Connected is tracked per device and ClientID, so one client disconnecting
doesn't disconnect another.  With ``alpaca_strict_connect`` off (the default),
values are reported to any client, connected or not (llamaWatch's Alpaca
monitors read without connecting).  With it on, IsSafe is False and switch
reads fail with NotConnected until the client connects.

Protocol: GET parameter names are case-insensitive, PUT parameter names are
case-sensitive, as the Alpaca specification requires.
"""

from __future__ import annotations

import errno
import json
import logging
import socket
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from flask import Flask, jsonify, redirect, request

from . import __version__

log = logging.getLogger(__name__)

NOT_IMPLEMENTED = 0x400
INVALID_VALUE = 0x401
NOT_CONNECTED = 0x407
ACTION_NOT_IMPLEMENTED = 0x40C
DISCOVERY_PORT = 32227


class BadRequest(Exception):
    """Malformed request: HTTP 400 with a text body."""


class AlpacaError(Exception):
    def __init__(self, number: int, message: str):
        super().__init__(message)
        self.number = number


@dataclass
class SwitchDef:
    name: str
    description: str
    read: Callable[[], float]
    boolean: bool = True
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 1.0


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]


def switch_defs(worker) -> list[SwitchDef]:
    """The Switch device's read-only switches, in Id order (also shown in the web UI)."""
    def state() -> str:
        return worker.state.state

    return [
        SwitchDef("Cloudy", "True when the confirmed sky state is Cloudy, or Unknown (no fresh image "
                  "past the grace period). False when Clear or Daytime.",
                  lambda: 1.0 if state() in ("cloudy", "unknown") else 0.0),
        SwitchDef("Clear", "True only when the confirmed sky state is Clear (including a Clear "
                  "state held through the grace period).",
                  lambda: 1.0 if state() == "clear" else 0.0),
        SwitchDef("Cloud probability", "Probability of cloud from the latest reading, in percent. "
                  "Holds the last night-time reading by day.",
                  lambda: round(worker.pred.p_cloudy * 100, 1) if worker.pred else 0.0,
                  boolean=False, maximum=100.0, step=0.1),
        SwitchDef("Image fresh", "True when the latest allsky image is fresh (reachable and recent).",
                  lambda: 1.0 if worker.source.status == "fresh" else 0.0),
        SwitchDef("Daytime", "True while the sun is above the daytime threshold and detection is paused.",
                  lambda: 1.0 if state() == "daytime" else 0.0),
    ]


def create_app(worker, cfg) -> Flask:
    app = Flask("clouddetect.alpaca")
    lock = threading.Lock()  # not reentrant: never call reply() while holding it
    clients: dict[str, set[int]] = {"safetymonitor": set(), "switch": set()}
    txn = [0]
    acfg = cfg.alpaca
    base_name = acfg.get("device_name", "CloudDetect")
    names = {"safetymonitor": base_name, "switch": f"{base_name} Switch"}
    unique = {"safetymonitor": cfg.unique_id,
              "switch": str(uuid.uuid5(uuid.UUID(cfg.unique_id), "switch"))}
    interface = {"safetymonitor": 3, "switch": 3}
    setup_url = cfg.public_url + "/settings#alpaca"

    switches = switch_defs(worker)

    # -- request helpers -------------------------------------------------------
    def get_param(name: str) -> str | None:
        """GET: names are case-insensitive. PUT: case-sensitive (form body)."""
        if request.method == "PUT":
            return request.form.get(name)
        lname = name.lower()
        for k, v in request.args.items():
            if k.lower() == lname:
                return v
        return None

    def uint_param(name: str) -> int:
        v = get_param(name)
        if v is None or v == "":
            return 0
        try:
            n = int(v)
        except ValueError:
            raise BadRequest(f"{name} '{v}' is not an unsigned integer") from None
        if not 0 <= n <= 0xFFFFFFFF:
            raise BadRequest(f"{name} {v} is out of range")
        return n

    def reply(value=None, err=0, msg="", ctid=0):
        with lock:
            txn[0] += 1
            stid = txn[0]
        body = {"ClientTransactionID": ctid, "ServerTransactionID": stid,
                "ErrorNumber": err, "ErrorMessage": msg}
        if value is not None:
            body["Value"] = value
        return jsonify(body)

    def text(msg: str, code: int):
        return msg, code, {"Content-Type": "text/plain"}

    def is_connected(dev: str, cid: int) -> bool:
        with lock:
            return cid in clients[dev]

    def set_connected(dev: str, cid: int, on: bool) -> None:
        with lock:
            was = cid in clients[dev]
            (clients[dev].add if on else clients[dev].discard)(cid)
        if was != on:
            log.info("Alpaca %s client %d %s", dev, cid, "connected" if on else "disconnected")

    def strict() -> bool:
        return bool(worker.settings.get("alpaca_strict_connect"))

    # -- management ----------------------------------------------------------
    def management(value):
        try:
            uint_param("ClientID")
            ctid = uint_param("ClientTransactionID")
        except BadRequest as e:
            return text(str(e), 400)
        return reply(value, ctid=ctid)

    @app.get("/management/apiversions")
    def apiversions():
        return management([1])

    @app.get("/management/v1/description")
    def description():
        return management({"ServerName": "CloudDetect", "Manufacturer": "CloudDetect",
                           "ManufacturerVersion": __version__, "Location": acfg.get("location", "")})

    @app.get("/management/v1/configureddevices")
    def configured():
        return management([
            {"DeviceName": names["safetymonitor"], "DeviceType": "SafetyMonitor",
             "DeviceNumber": 0, "UniqueID": unique["safetymonitor"]},
            {"DeviceName": names["switch"], "DeviceType": "Switch",
             "DeviceNumber": 0, "UniqueID": unique["switch"]},
        ])

    @app.get("/setup")
    @app.get("/setup/v1/<devtype>/<int:dev>/setup")
    def setup(devtype=None, dev=0):
        return redirect(setup_url)

    # -- devices ---------------------------------------------------------------
    @app.route("/api/v1/<devtype>/<int:dev>/<method>", methods=["GET", "PUT"])
    def device(devtype, dev, method):
        try:
            # URL paths are case-sensitive: device type and method must be lower case.
            if devtype != devtype.lower() or method != method.lower():
                return text("Alpaca URL device type and method must be lower case", 400)
            cid = uint_param("ClientID")
            ctid = uint_param("ClientTransactionID")
            if devtype not in clients:
                return text(f"Device type {devtype} is not served here", 400)
            if dev != 0:
                return text(f"{devtype} device number {dev} does not exist", 400)
            result = common(devtype, method, cid)
            if result is NotImplemented:
                handler = safety_monitor if devtype == "safetymonitor" else switch
                result = handler(method, cid)
            if result is NotImplemented:
                return text(f"Unknown {request.method} method '{method}' for {devtype}", 404)
            return reply(result, ctid=ctid)
        except BadRequest as e:
            return text(str(e), 400)
        except AlpacaError as e:
            return reply(None, e.number, str(e), ctid=ctid)

    def common(dev: str, method: str, cid: int):
        if request.method == "GET":
            if method == "connected":
                return is_connected(dev, cid)
            if method == "connecting":
                return False
            if method == "description":
                return ("CloudDetect: machine-learning clear/cloudy detection from the allsky camera"
                        + (" (sky state switches)" if dev == "switch" else ""))
            if method == "driverinfo":
                return f"CloudDetect Alpaca {'Switch' if dev == 'switch' else 'SafetyMonitor'} v{__version__}"
            if method == "driverversion":
                return ".".join(__version__.split(".")[:2])
            if method == "interfaceversion":
                return interface[dev]
            if method == "name":
                return names[dev]
            if method == "supportedactions":
                return []
            if method == "devicestate":
                return device_state(dev, cid)
            return NotImplemented
        if method == "connected":
            v = get_param("Connected")
            if v is None or v.lower() not in ("true", "false"):
                raise BadRequest("Connected must be True or False")
            set_connected(dev, cid, v.lower() == "true")
            return None
        if method == "connect":
            set_connected(dev, cid, True)
            return None
        if method == "disconnect":
            set_connected(dev, cid, False)
            return None
        if method == "action":
            action = get_param("Action")
            if action is None or get_param("Parameters") is None:
                raise BadRequest("Action and Parameters are required")
            raise AlpacaError(ACTION_NOT_IMPLEMENTED, f"Action '{action}' is not implemented")
        if method in ("commandblind", "commandbool", "commandstring"):
            if get_param("Command") is None or get_param("Raw") is None:
                raise BadRequest("Command and Raw are required")
            raise AlpacaError(NOT_IMPLEMENTED, f"{method} is not implemented")
        return NotImplemented

    def device_state(dev: str, cid: int) -> list:
        ts = {"Name": "TimeStamp", "Value": _timestamp()}
        if dev == "safetymonitor":
            return [{"Name": "IsSafe", "Value": safe_for(cid)}, ts]
        if strict() and not is_connected(dev, cid):
            raise AlpacaError(NOT_CONNECTED, "Not connected")
        out = []
        for i, s in enumerate(switches):
            v = s.read()
            out.append({"Name": f"GetSwitch{i}", "Value": v > s.minimum})
            out.append({"Name": f"GetSwitchValue{i}", "Value": v})
        return out + [ts]

    def safe_for(cid: int) -> bool:
        if strict() and not is_connected("safetymonitor", cid):
            return False
        return worker.is_safe()

    def safety_monitor(method: str, cid: int):
        if request.method == "GET" and method == "issafe":
            return safe_for(cid)
        return NotImplemented

    def switch_id() -> SwitchDef:
        raw = get_param("Id")
        if raw is None or raw == "":
            raise BadRequest("Id is required")
        try:
            i = int(raw)
        except ValueError:
            raise BadRequest(f"Id '{raw}' is not an integer") from None
        if not 0 <= i < len(switches):
            raise AlpacaError(INVALID_VALUE, f"Switch Id {i} is out of range 0 to {len(switches) - 1}")
        return switches[i]

    def need_connection(cid: int) -> None:
        if strict() and not is_connected("switch", cid):
            raise AlpacaError(NOT_CONNECTED, "Not connected")

    def switch(method: str, cid: int):
        if request.method == "GET":
            if method == "maxswitch":
                return len(switches)
            getters = {
                "canwrite": lambda s: False,
                "canasync": lambda s: False,
                "getswitchname": lambda s: s.name,
                "getswitchdescription": lambda s: s.description,
                "minswitchvalue": lambda s: s.minimum,
                "maxswitchvalue": lambda s: s.maximum,
                "switchstep": lambda s: s.step,
            }
            if method in getters:
                return getters[method](switch_id())
            if method in ("getswitch", "getswitchvalue"):
                s = switch_id()
                need_connection(cid)
                v = s.read()
                return v if method == "getswitchvalue" else v > s.minimum
            if method == "statechangecomplete":
                switch_id()
                raise AlpacaError(NOT_IMPLEMENTED, "Asynchronous switch operations are not supported")
            return NotImplemented
        # PUT: every switch is read-only.
        required = {"setswitch": "State", "setswitchvalue": "Value", "setswitchname": "Name",
                    "setasync": "State", "setasyncvalue": "Value", "cancelasync": None}
        if method not in required:
            return NotImplemented
        s = switch_id()
        param = required[method]
        if param:
            v = get_param(param)
            if v is None:
                raise BadRequest(f"{param} is required")
            if param == "State" and v.lower() not in ("true", "false"):
                raise BadRequest("State must be True or False")
            if param == "Value":
                try:
                    float(v)
                except ValueError:
                    raise BadRequest(f"Value '{v}' is not a number") from None
        raise AlpacaError(NOT_IMPLEMENTED, f"Switch '{s.name}' is read-only")

    def client_count() -> int:
        with lock:
            return len(set().union(*clients.values()))

    app.config["client_count"] = client_count
    return app


class DiscoveryResponder(threading.Thread):
    """Answers Alpaca discovery broadcasts on UDP 32227.

    Binds with SO_REUSEADDR so it can share the port with other Alpaca servers
    on this host; that only works if they set SO_REUSEADDR too.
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
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                # SO_REUSEADDR only: on Linux it lets sockets of different users share a
                # UDP port, and every sharer receives each broadcast.  SO_REUSEPORT would
                # need the same user and would load-balance unicast probes instead.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("", DISCOVERY_PORT))
            except OSError as e:
                sock.close()
                self.status = ("port 32227 held by another Alpaca server"
                               if e.errno == errno.EADDRINUSE else f"error: {e}")
                if not warned:
                    log.warning("Alpaca discovery unavailable (%s); retrying every 60 s. "
                                "Clients can still add the devices by address.", self.status)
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
