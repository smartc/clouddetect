"""MQTT publishing with Home Assistant discovery.

The status payload keeps the old mlCloudDetect fields (state, class_name,
confidence, is_cloudy, image_url, timestamp, sun_altitude) so existing
consumers (llamaWatch, Home Assistant) keep working.  ``is_cloudy`` is now
the *confirmed* (debounced) state; the raw reading is in ``raw_*``.
"""

from __future__ import annotations

import io
import json
import logging
import threading

import paho.mqtt.client as mqtt
from PIL import Image

from . import __version__

log = logging.getLogger(__name__)

ONLINE, OFFLINE = "online", "offline"


class MqttPublisher:
    def __init__(self):
        self.cfg: dict = {}
        self.client: mqtt.Client | None = None
        self.connected = False
        self.last_error: str | None = None
        self._lock = threading.Lock()

    @property
    def avail_topic(self) -> str:
        return f"{self.cfg['topic']}/availability"

    def apply(self, cfg: dict) -> None:
        """(Re)connect when the MQTT settings change."""
        with self._lock:
            if cfg == self.cfg and (self.client or not cfg.get("enabled")):
                return
            self._stop()
            self.cfg = dict(cfg)
            if cfg.get("enabled"):
                self._start()

    def _start(self) -> None:
        c = self.cfg
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                             client_id=f"clouddetect-{c['device_id']}", protocol=mqtt.MQTTv5)
        if c.get("username"):
            client.username_pw_set(c["username"], c.get("password") or None)
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.reconnect_delay_set(1, 120)
        client.will_set(self.avail_topic, OFFLINE, retain=True)
        self.client = client
        try:
            client.connect_async(c["broker"], int(c["port"]), keepalive=60)
        except Exception as e:  # noqa: BLE001
            self.last_error = str(e)
            log.error("MQTT connect failed: %s", e)
        client.loop_start()   # paho keeps retrying in the background

    def _stop(self) -> None:
        if self.client is None:
            return
        try:
            if self.connected:
                self.client.publish(self.avail_topic, OFFLINE, retain=True).wait_for_publish(2)
            self.client.disconnect()
            self.client.loop_stop()
        except Exception:  # noqa: BLE001
            pass
        self.client = None
        self.connected = False

    def close(self) -> None:
        with self._lock:
            self._stop()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            self.last_error = str(reason_code)
            log.error("MQTT connection refused: %s", reason_code)
            return
        self.connected = True
        self.last_error = None
        log.info("MQTT connected to %s", self.cfg["broker"])
        client.publish(self.avail_topic, ONLINE, retain=True)
        if self.cfg.get("ha_discovery"):
            self._discovery(client)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected = False
        if reason_code.is_failure:
            self.last_error = str(reason_code)
            log.warning("MQTT disconnected: %s", reason_code)

    def _discovery(self, client) -> None:
        c = self.cfg
        dev_id, prefix, topic = c["device_id"], c["ha_prefix"], c["topic"]
        device = {"identifiers": [dev_id], "name": c["device_name"],
                  "manufacturer": "CloudDetect", "model": "Cloud Detector",
                  "sw_version": __version__}
        avail = {"availability_topic": self.avail_topic,
                 "payload_available": ONLINE, "payload_not_available": OFFLINE}

        def ent(kind, key, **extra):
            cfg = {"unique_id": f"{dev_id}_{key}", "device": device, **avail, **extra}
            if kind != "camera":
                cfg.setdefault("state_topic", topic)
            client.publish(f"{prefix}/{kind}/{dev_id}/{key}/config", json.dumps(cfg), retain=True)

        ent("sensor", "sky_condition", name="Sky Condition", icon="mdi:weather-cloudy",
            value_template="{{ value_json.class_name }}",
            json_attributes_topic=topic, json_attributes_template="{{ value_json | tojson }}")
        ent("binary_sensor", "is_cloudy", name="Is Cloudy", icon="mdi:cloud-question",
            value_template="{{ 'ON' if value_json.is_cloudy else 'OFF' }}")
        ent("binary_sensor", "is_safe", name="Is Safe", icon="mdi:shield-check",
            value_template="{{ 'ON' if value_json.is_safe else 'OFF' }}")
        ent("sensor", "confidence", name="Detection Confidence", icon="mdi:percent",
            unit_of_measurement="%", value_template="{{ value_json.confidence }}")
        ent("sensor", "image_age", name="Image Age", icon="mdi:timer-sand",
            unit_of_measurement="s", device_class="duration",
            value_template="{{ value_json.image_age_s }}")
        ent("sensor", "source_status", name="Image Source", icon="mdi:lan-connect",
            value_template="{{ value_json.source_status }}")
        if c.get("thumbnail_enabled"):
            ent("camera", "sky_camera", name="Sky Camera", icon="mdi:camera",
                topic=c["thumbnail_topic"])
        log.info("Published Home Assistant discovery")

    def publish(self, payload: dict, image: bytes | None, new_image: bool) -> bool:
        with self._lock:
            client, c = self.client, self.cfg
            if client is None or not self.connected:
                return False
            try:
                client.publish(c["topic"], json.dumps(payload), retain=True)
                if c.get("thumbnail_enabled") and image and new_image:
                    thumb = _thumbnail(image, int(c["thumbnail_size"]), int(c["thumbnail_quality"]))
                    client.publish(c["thumbnail_topic"], thumb, retain=True)
                return True
            except Exception as e:  # noqa: BLE001
                self.last_error = str(e)
                log.error("MQTT publish failed: %s", e)
                return False


def _thumbnail(data: bytes, size: int, quality: int) -> bytes:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()
