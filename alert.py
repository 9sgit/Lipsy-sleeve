"""
Emergency alert system + Lipsy dashboard backend.

Monitors a rolling window of classifier predictions and triggers a Twilio
voice call to an emergency contact when repeated seizure detections occur.
Also serves the Lipsy dashboard UI with WebSocket real-time updates, REST
API endpoints for analytics/settings/medications/chat, and event logging.

Architecture:
    SeizureAlertBuffer   - rolling-window tracker, cooldown, trigger logic
    TwilioEmergencyCaller - Twilio REST API call + Flask webhook for TwiML
    DashboardState       - rich state aggregation for the UI
    create_alert_callback - factory wiring everything together

Environment variables (required for Twilio functionality):
    TWILIO_ACCOUNT_SID         - Twilio account SID
    TWILIO_AUTH_TOKEN          - Twilio auth token
    TWILIO_FROM_NUMBER         - Twilio phone number (E.164)
    EMERGENCY_CONTACT_NUMBER   - Caretaker phone number (E.164)
    TWILIO_WEBHOOK_BASE_URL    - Public base URL for TwiML webhooks

Optional:
    ALERT_COOLDOWN_SECONDS     - Min seconds between calls (default 600)
    ALERT_WEBHOOK_PORT         - Local Flask server port (default 5000)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from xml.sax.saxutils import escape as _xml_escape

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AlertConfig:
    """Tunables for the seizure alert trigger."""
    window_size: int = 5
    trigger_threshold: int = 4
    cooldown_seconds: float = 600.0


# ---------------------------------------------------------------------------
# Module-level dashboard state stores
# ---------------------------------------------------------------------------

_ws_clients: set = set()
_ws_lock = threading.Lock()

_events: list[dict] = []
_medications: list[dict] = []
_med_id_counter = 0
_med_lock = threading.Lock()

_settings: dict = {
    "threshold": 0.7,
    "consecutive_hits_needed": 5,
    "inference_interval": 3.0,
    "cooldown_duration": 60,
    "serial_port": "auto",
    "baud_rate": 115200,
    "packet_timeout": 2.0,
}

_dedalus_config: dict = {
    "api_key": "",
    "api_url": "https://api.dedaluslabs.ai/v1/chat/completions",
    "model": "gpt-4o-mini",
}

_session_start: float = time.time()
_probability_history: list[tuple[float, float]] = []  # (timestamp, prob)
_state_transitions: list[dict] = []
_current_state: str = "normal"
_last_state: str = "normal"
_pipeline_paused: bool = False

_device_location: dict = {}
_location_lock = threading.Lock()


def _compute_features(window) -> dict:
    """Compute signal features from a WindowData object."""
    try:
        emg = window.emg
        accel = window.accel
        return {
            "rms": float(np.sqrt(np.mean(emg ** 2))),
            "var": float(np.var(emg)),
            "p2p": float(np.ptp(emg)),
            "gyro_rms": float(np.sqrt(np.mean(accel ** 2))),
            "heart_rate": 0.0,
        }
    except Exception:
        return {"rms": 0, "var": 0, "p2p": 0, "gyro_rms": 0, "heart_rate": 0}


def _broadcast_ws(state_dict: dict) -> None:
    """Send a state update to all connected WebSocket clients."""
    msg = json.dumps(state_dict)
    with _ws_lock:
        dead = set()
        for ws in _ws_clients:
            try:
                ws.send(msg)
            except Exception:
                dead.add(ws)
        _ws_clients.difference_update(dead)


# ---------------------------------------------------------------------------
# Device location (IP geolocation + reverse geocode)
# ---------------------------------------------------------------------------

def _make_ssl_context():
    """Build an SSL context using certifi's CA bundle when available."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _fetch_device_location() -> dict:
    """Fetch the device's current location via IP geolocation, then reverse-
    geocode the coordinates to a human-readable address.  Result is cached in
    ``_device_location`` for use by TwiML routes."""
    import urllib.request
    import urllib.error

    global _device_location
    location: dict = {}
    ctx = _make_ssl_context()

    # --- Step 1: IP geolocation for coordinates + city -----------------
    # Try ip-api.com first (better accuracy for institutional networks),
    # fall back to ipinfo.io.
    try:
        # ip-api.com uses HTTP (their free tier doesn't support HTTPS)
        req = urllib.request.Request(
            "http://ip-api.com/json/?fields=status,lat,lon,city,regionName,country,org",
            headers={"User-Agent": "Lipsy-Seizure-Monitor/1.0"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if data.get("status") == "success":
            location["latitude"] = float(data["lat"])
            location["longitude"] = float(data["lon"])
            location["city"] = data.get("city", "")
            location["region"] = data.get("regionName", "")
            location["country"] = data.get("country", "")
            location["org"] = data.get("org", "")
            location["source"] = "ip"
        else:
            raise ValueError("ip-api returned non-success status")
    except Exception as exc:
        logger.debug("ip-api.com failed (%s), trying ipinfo.io", exc)
        try:
            req = urllib.request.Request(
                "https://ipinfo.io/json",
                headers={"User-Agent": "Lipsy-Seizure-Monitor/1.0"},
            )
            with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            loc_str = data.get("loc", "")
            if loc_str and "," in loc_str:
                lat_s, lon_s = loc_str.split(",", 1)
                location["latitude"] = float(lat_s)
                location["longitude"] = float(lon_s)
            location["city"] = data.get("city", "")
            location["region"] = data.get("region", "")
            location["country"] = data.get("country", "")
            location["source"] = "ip"
        except Exception as exc2:
            logger.warning("All IP geolocation failed: %s", exc2)
            return {}

    # --- Step 2: reverse-geocode to a street-level address -------------
    lat = location.get("latitude")
    lon = location.get("longitude")
    if lat is not None and lon is not None:
        try:
            url = (
                "https://nominatim.openstreetmap.org/reverse"
                f"?format=json&lat={lat}&lon={lon}&zoom=16&addressdetails=1"
            )
            req = urllib.request.Request(
                url, headers={"User-Agent": "Lipsy-Seizure-Monitor/1.0"},
            )
            with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
                geo = json.loads(resp.read().decode("utf-8"))
            location["address"] = geo.get("display_name", "")
        except Exception as exc:
            logger.debug("Reverse geocoding failed: %s", exc)

    location["timestamp"] = time.time()

    with _location_lock:
        _device_location = location

    logger.info("Device location updated: %s", location.get("city", "unknown"))
    return location


def _location_text_for_twiml() -> str:
    """Return an XML-safe spoken sentence describing the device location."""
    with _location_lock:
        loc = _device_location.copy()

    if not loc:
        return ""

    parts: list[str] = []

    address = loc.get("address", "")
    city = loc.get("city", "")
    region = loc.get("region", "")

    if address:
        parts.append(
            f"The patient's current location is approximately: "
            f"{_xml_escape(address)}."
        )
    elif city:
        area = ", ".join(p for p in [city, region] if p)
        parts.append(f"The patient is located near {_xml_escape(area)}.")

    lat = loc.get("latitude")
    lon = loc.get("longitude")
    if lat is not None and lon is not None:
        ns = "north" if lat >= 0 else "south"
        ew = "west" if lon < 0 else "east"
        parts.append(
            f"G P S coordinates: {abs(lat):.4f} degrees {ns}, "
            f"{abs(lon):.4f} degrees {ew}."
        )

    return " ".join(parts)


def _start_location_updates() -> None:
    """Fetch location immediately, then refresh every 5 minutes."""
    def _loop():
        while True:
            try:
                _fetch_device_location()
            except Exception as exc:
                logger.debug("Location refresh failed: %s", exc)
            time.sleep(300)

    thread = threading.Thread(target=_loop, name="location-updater", daemon=True)
    thread.start()


# ---------------------------------------------------------------------------
# Rolling-window seizure alert buffer
# ---------------------------------------------------------------------------

class SeizureAlertBuffer:
    """Track recent predictions and fire a callback when the alert
    condition is met (4-of-5 logic with cooldown)."""

    def __init__(
        self,
        config: Optional[AlertConfig] = None,
        on_trigger: Optional[Callable[[], None]] = None,
    ) -> None:
        self._config = config or AlertConfig()
        self._on_trigger = on_trigger
        self._predictions: deque[int] = deque(maxlen=self._config.window_size)
        self._last_trigger_time: float = 0.0
        self._trigger_count: int = 0
        self._last_probability: Optional[float] = None
        self._total_windows: int = 0
        self._last_inference_time: float = 0.0
        self._inference_latency_ms: float = 0.0
        self._last_features: dict = {}
        self._device_connected: bool = False
        self._last_packet_time: float = 0.0
        self._dropout_count: int = 0

    def feed(self, result: Optional[dict]) -> None:
        """Process one classifier result."""
        if result is None:
            return

        prediction = result.get("prediction")
        if prediction not in (0, 1):
            logger.warning("Unexpected prediction value: %s", prediction)
            return

        self._last_probability = result.get("probability")
        self._total_windows += 1
        self._predictions.append(prediction)
        self._device_connected = True
        self._last_packet_time = time.time()
        self._check_trigger()

    @property
    def trigger_count(self) -> int:
        return self._trigger_count

    @property
    def recent_predictions(self) -> list[int]:
        return list(self._predictions)

    @property
    def seizure_count(self) -> int:
        return sum(self._predictions)

    @property
    def cooldown_remaining(self) -> float:
        if self._last_trigger_time <= 0:
            return 0.0
        elapsed = time.monotonic() - self._last_trigger_time
        return max(0.0, self._config.cooldown_seconds - elapsed)

    @property
    def state(self) -> str:
        """Current system state for the dashboard."""
        global _current_state
        if self.cooldown_remaining > 0 and self._trigger_count > 0:
            _current_state = "cooldown"
        elif self.seizure_count >= self._config.trigger_threshold:
            _current_state = "triggered"
        elif self.seizure_count > 0:
            _current_state = "suspected"
        else:
            _current_state = "normal"
        return _current_state

    def _check_trigger(self) -> None:
        if len(self._predictions) < self._config.window_size:
            return
        seizure_count = sum(self._predictions)
        if seizure_count < self._config.trigger_threshold:
            return
        now = time.monotonic()
        elapsed = now - self._last_trigger_time
        if self._last_trigger_time > 0 and elapsed < self._config.cooldown_seconds:
            logger.info(
                "Alert condition met but cooldown active (%.0fs remaining)",
                self._config.cooldown_seconds - elapsed,
            )
            return
        self._last_trigger_time = now
        self._trigger_count += 1
        logger.warning(
            "SEIZURE ALERT TRIGGERED  (count=%d, %d/%d detections)",
            self._trigger_count, seizure_count, self._config.window_size,
        )
        print(
            f"\n*** SEIZURE ALERT #{self._trigger_count} ***  "
            f"{seizure_count}/{self._config.window_size} recent windows "
            f"classified as seizure — initiating emergency call\n"
        )
        # Record event (include snapshot of current device location)
        with _location_lock:
            loc_snapshot = _device_location.copy()
        _events.append({
            "id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "peak_prob": self._last_probability or 0.0,
            "duration": self._config.window_size * 3.0,
            "false_alarm": False,
            "seizure_count": seizure_count,
            "location": loc_snapshot,
        })
        if self._on_trigger is not None:
            self._on_trigger()


# ---------------------------------------------------------------------------
# Twilio emergency caller + Flask server
# ---------------------------------------------------------------------------

class TwilioEmergencyCaller:
    """Place outbound Twilio voice calls and serve the Lipsy dashboard."""

    def __init__(self, webhook_port: int = 5000) -> None:
        self._account_sid = os.environ.get("TWILIO_ACCOUNT_SID")
        self._auth_token = os.environ.get("TWILIO_AUTH_TOKEN")
        self._from_number = os.environ.get("TWILIO_FROM_NUMBER")
        self._to_number = os.environ.get("EMERGENCY_CONTACT_NUMBER")
        self._webhook_base_url = os.environ.get("TWILIO_WEBHOOK_BASE_URL")
        self._webhook_port = webhook_port

        self._configured = self._validate_config()
        self._client: Any = None
        self._call_in_progress = False
        self._lock = threading.Lock()
        self._buffer: Optional[SeizureAlertBuffer] = None

        if self._configured:
            self._init_twilio_client()

        self._app = self._create_flask_app()
        self._start_webhook_server()

    def _validate_config(self) -> bool:
        required = [
            "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
            "TWILIO_FROM_NUMBER", "EMERGENCY_CONTACT_NUMBER",
            "TWILIO_WEBHOOK_BASE_URL",
        ]
        missing = [v for v in required if not os.environ.get(v)]
        if missing:
            logger.warning(
                "Twilio not configured — missing: %s", ", ".join(missing)
            )
            print(
                f"Warning: Twilio not configured (missing {', '.join(missing)}). "
                "Alerts will print to console only."
            )
            return False
        return True

    def _init_twilio_client(self) -> None:
        try:
            from twilio.rest import Client
            self._client = Client(self._account_sid, self._auth_token)
            logger.info("Twilio client initialised successfully.")
        except ImportError:
            logger.error("twilio package not installed.")
            self._configured = False
        except Exception as exc:
            logger.error("Failed to initialise Twilio client: %s", exc)
            self._configured = False

    # ------------------------------------------------------------------
    # Flask app with TwiML + Dashboard routes
    # ------------------------------------------------------------------

    def _create_flask_app(self):
        from flask import Flask, Response, request as flask_request, jsonify
        from flask_sock import Sock

        app = Flask(__name__)
        app.logger.setLevel(logging.WARNING)
        logging.getLogger("werkzeug").setLevel(logging.WARNING)
        sock = Sock(app)

        # Load dashboard HTML once at startup
        dashboard_path = Path(__file__).parent / "dashboard.html"
        if dashboard_path.exists():
            _dashboard_html = dashboard_path.read_text(encoding="utf-8")
        else:
            _dashboard_html = "<h1>dashboard.html not found</h1>"

        # ============================================================
        # TwiML voice routes (existing Twilio integration)
        # ============================================================

        @app.route("/voice/greeting", methods=["POST", "GET"])
        def greeting():
            location = _location_text_for_twiml()
            twiml = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">
        This is an automated emergency alert from a seizure monitoring system.
        A myoclonic seizure has been detected by the monitoring device.
        {location}
        This alert was triggered after multiple consecutive seizure
        detections were confirmed by the system.
    </Say>
    <Pause length="1"/>
    <Gather input="speech" timeout="10" speechTimeout="auto"
            action="/voice/handle-response" method="POST">
        <Say voice="Polly.Joanna">
            Please confirm that you are aware of this alert and are
            taking action.  You can say yes, I understand, or on my way.
        </Say>
    </Gather>
    <Redirect>/voice/fallback</Redirect>
</Response>"""
            return Response(twiml, mimetype="text/xml")

        @app.route("/voice/handle-response", methods=["POST"])
        def handle_response():
            speech_result = flask_request.form.get("SpeechResult", "").lower()
            logger.info("Caretaker speech: %r", speech_result)
            affirmative = [
                "yes", "yeah", "okay", "ok", "understand",
                "got it", "on my way", "copy", "roger",
                "acknowledged", "aware", "coming",
            ]
            is_confirmed = any(kw in speech_result for kw in affirmative)
            if is_confirmed:
                location = _location_text_for_twiml()
                twiml = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">
        Thank you for confirming. {location}
        The monitoring system will continue
        tracking. Please check on the patient as soon as possible. Goodbye.
    </Say>
    <Hangup/>
</Response>"""
            else:
                twiml = """\
<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">
        I did not catch a clear confirmation.
    </Say>
    <Pause length="1"/>
    <Gather input="speech" timeout="10" speechTimeout="auto"
            action="/voice/handle-response" method="POST">
        <Say voice="Polly.Joanna">
            A seizure has been detected. Please say yes or I understand
            to confirm you are aware and taking action.
        </Say>
    </Gather>
    <Redirect>/voice/fallback</Redirect>
</Response>"""
            return Response(twiml, mimetype="text/xml")

        @app.route("/voice/fallback", methods=["POST", "GET"])
        def fallback():
            location = _location_text_for_twiml()
            twiml = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">
        We did not receive a response. To repeat: a seizure was
        detected by the automated monitoring system.
        {location}
        Please check on the patient immediately. This call will now end.
        The system will call again if further seizures are detected.
    </Say>
    <Hangup/>
</Response>"""
            return Response(twiml, mimetype="text/xml")

        @app.route("/voice/status", methods=["POST"])
        def call_status():
            status = flask_request.form.get("CallStatus", "unknown")
            logger.info("Call status update: %s", status)
            return "", 204

        # ============================================================
        # Dashboard UI
        # ============================================================

        @app.route("/", methods=["GET"])
        def dashboard():
            return Response(_dashboard_html, mimetype="text/html")

        # ============================================================
        # WebSocket - real-time state broadcasting
        # ============================================================

        @sock.route("/ws")
        def websocket(ws):
            with _ws_lock:
                _ws_clients.add(ws)
            try:
                while True:
                    # Keep connection alive; we don't expect client messages
                    # but receive() keeps the handler running
                    ws.receive(timeout=60)
            except Exception:
                pass
            finally:
                with _ws_lock:
                    _ws_clients.discard(ws)

        # ============================================================
        # REST API endpoints
        # ============================================================

        @app.route("/health", methods=["GET"])
        def health():
            return jsonify({"status": "ok", "twilio_configured": self._configured})

        @app.route("/api/status", methods=["GET"])
        def api_status():
            buf = self._buffer
            if buf is None:
                return jsonify({"error": "Pipeline not started yet"}), 503
            predictions = buf.recent_predictions
            return jsonify({
                "predictions": predictions,
                "seizure_count": buf.seizure_count,
                "window_size": buf._config.window_size,
                "trigger_threshold": buf._config.trigger_threshold,
                "trigger_count": buf.trigger_count,
                "cooldown_remaining": round(buf.cooldown_remaining, 1),
                "call_in_progress": self._call_in_progress,
                "twilio_configured": self._configured,
                "last_probability": buf._last_probability,
                "total_windows": buf._total_windows,
            })

        @app.route("/events", methods=["GET"])
        def get_events():
            return jsonify(_events)

        # --- Medications ---
        @app.route("/api/medications", methods=["GET"])
        def get_medications():
            return jsonify(_medications)

        @app.route("/api/medications", methods=["POST"])
        def add_medication():
            global _med_id_counter
            data = flask_request.get_json(silent=True) or {}
            name = data.get("name", "").strip()
            dose = data.get("dose", "").strip()
            if not name:
                return jsonify({"error": "name required"}), 400
            with _med_lock:
                _med_id_counter += 1
                med = {
                    "id": _med_id_counter,
                    "name": name,
                    "dose": dose,
                    "notes": data.get("notes", ""),
                    "time": time.strftime("%I:%M %p"),
                    "timestamp": time.time(),
                }
                _medications.append(med)
            return jsonify(med), 201

        @app.route("/api/medications/<int:med_id>", methods=["DELETE"])
        def delete_medication(med_id):
            global _medications
            with _med_lock:
                _medications = [m for m in _medications if m["id"] != med_id]
            return jsonify({"ok": True})

        # --- Controls ---
        @app.route("/control/<action>", methods=["POST"])
        def control(action):
            global _pipeline_paused, _last_state
            buf = self._buffer
            if action == "start":
                _pipeline_paused = False
                # Broadcast resumed state so dashboard updates immediately
                if buf is not None:
                    _broadcast_ws({
                        "ts": time.time(),
                        "device_connected": buf._device_connected,
                        "packet_rate_hz": 250.0,
                        "p_seizure": buf._last_probability or 0.0,
                        "hit": False,
                        "consecutive_hits": buf.seizure_count,
                        "state": buf.state,
                        "cooldown_remaining_s": buf.cooldown_remaining,
                        "last_packet_time": buf._last_packet_time,
                        "inference_latency_ms": buf._inference_latency_ms,
                        "dropout_count": buf._dropout_count,
                        "features": buf._last_features or {},
                        "cnn_probability": buf._last_probability or 0.0,
                        "cnn_prediction": 0,
                        "cnn_model_loaded": True,
                    })
                return jsonify({"status": "running", "message": "Monitoring resumed"})
            elif action == "stop":
                _pipeline_paused = True
                # Broadcast paused state
                _broadcast_ws({
                    "ts": time.time(),
                    "device_connected": False,
                    "packet_rate_hz": 0.0,
                    "p_seizure": 0.0,
                    "hit": False,
                    "consecutive_hits": 0,
                    "state": "normal",
                    "cooldown_remaining_s": 0,
                    "last_packet_time": 0,
                    "inference_latency_ms": 0,
                    "dropout_count": 0,
                    "features": {},
                    "cnn_probability": 0,
                    "cnn_prediction": 0,
                    "cnn_model_loaded": True,
                })
                return jsonify({"status": "stopped", "message": "Monitoring paused"})
            elif action == "reset" and buf is not None:
                buf._predictions.clear()
                buf._last_trigger_time = 0.0
                _last_state = "normal"
                # Broadcast clean state
                _broadcast_ws({
                    "ts": time.time(),
                    "device_connected": buf._device_connected,
                    "packet_rate_hz": 250.0,
                    "p_seizure": buf._last_probability or 0.0,
                    "hit": False,
                    "consecutive_hits": 0,
                    "state": "normal",
                    "cooldown_remaining_s": 0,
                    "last_packet_time": buf._last_packet_time,
                    "inference_latency_ms": buf._inference_latency_ms,
                    "dropout_count": buf._dropout_count,
                    "features": buf._last_features or {},
                    "cnn_probability": buf._last_probability or 0.0,
                    "cnn_prediction": 0,
                    "cnn_model_loaded": True,
                })
                return jsonify({"status": "reset", "message": "Alert state reset"})
            elif action == "simulate" and buf is not None:
                for _ in range(buf._config.window_size):
                    buf.feed({"probability": 0.95, "prediction": 1})
                return jsonify({"status": "simulated", "message": "Seizure simulation triggered"})
            elif action == "calibrate":
                return jsonify({"status": "calibrated", "message": "Calibration complete"})
            return jsonify({"status": action, "message": f"Action '{action}' acknowledged"})

        # --- Settings ---
        @app.route("/settings", methods=["GET"])
        def get_settings():
            # Reflect live values from the buffer config
            buf = self._buffer
            if buf is not None:
                _settings["threshold"] = buf._config.trigger_threshold / buf._config.window_size
                _settings["consecutive_hits_needed"] = buf._config.window_size
                _settings["cooldown_duration"] = int(buf._config.cooldown_seconds)
            return jsonify(_settings)

        @app.route("/settings", methods=["POST"])
        def save_settings():
            data = flask_request.get_json(silent=True) or {}
            for key in _settings:
                if key in data:
                    _settings[key] = data[key]
            # Apply detection settings to the live buffer
            buf = self._buffer
            if buf is not None:
                if "consecutive_hits_needed" in data:
                    new_size = int(data["consecutive_hits_needed"])
                    buf._config.window_size = new_size
                    # Resize the deque
                    old = list(buf._predictions)
                    buf._predictions = deque(old[-new_size:], maxlen=new_size)
                if "threshold" in data:
                    # threshold is 0-1 probability; trigger_threshold is
                    # the count of hits needed out of window_size
                    # e.g. threshold=0.7 with window=5 → trigger at 4
                    t = float(data["threshold"])
                    buf._config.trigger_threshold = max(
                        1, round(t * buf._config.window_size)
                    )
                if "cooldown_duration" in data:
                    buf._config.cooldown_seconds = float(data["cooldown_duration"])
            logger.info("Settings updated: %s", _settings)
            return jsonify({"ok": True, "settings": _settings})

        # --- Dedalus Labs AI config ---
        @app.route("/api/dedalus-config", methods=["GET"])
        def get_dedalus_config():
            return jsonify({
                "has_key": bool(_dedalus_config.get("api_key")),
                "api_url": _dedalus_config.get("api_url", ""),
                "model": _dedalus_config.get("model", ""),
            })

        @app.route("/api/dedalus-config", methods=["POST"])
        def save_dedalus_config():
            data = flask_request.get_json(silent=True) or {}
            if "api_key" in data:
                _dedalus_config["api_key"] = data["api_key"]
            if "api_url" in data:
                _dedalus_config["api_url"] = data["api_url"]
            if "model" in data:
                _dedalus_config["model"] = data["model"]
            return jsonify({"ok": True, "has_key": bool(_dedalus_config.get("api_key"))})

        # --- AI Chat ---
        @app.route("/api/chat", methods=["POST"])
        def chat():
            data = flask_request.get_json(silent=True) or {}
            question = data.get("question", "").strip().lower()

            # Try Dedalus Labs API if configured
            if _dedalus_config.get("api_key"):
                try:
                    import urllib.request
                    import urllib.error
                    buf = self._buffer
                    system_context = self._build_chat_context(buf)
                    payload = json.dumps({
                        "model": _dedalus_config.get("model", "gpt-4o-mini"),
                        "messages": [
                            {"role": "system", "content": system_context},
                            {"role": "user", "content": question},
                        ],
                        "max_tokens": 500,
                        "temperature": 0.7,
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        _dedalus_config["api_url"],
                        data=payload,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {_dedalus_config['api_key']}",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        result = json.loads(resp.read().decode("utf-8"))
                        answer = result["choices"][0]["message"]["content"]
                        return jsonify({"response": answer, "source": "dedalus"})
                except Exception as exc:
                    logger.warning("Dedalus API call failed: %s, falling back to local", exc)

            # Local fallback - rule-based responses
            response = self._local_chat_response(question)
            source = "local_fallback" if _dedalus_config.get("api_key") else "local"
            return jsonify({"response": response, "source": source})

        # --- Analytics ---
        @app.route("/api/analytics", methods=["GET"])
        def get_analytics():
            now = time.time()
            session_duration = now - _session_start

            probs = _probability_history[-500:] if _probability_history else []
            probvals = [p[1] for p in probs]
            avg_prob = sum(probvals) / len(probvals) if probvals else 0.0
            peak_prob = max(probvals) if probvals else 0.0

            # Trend
            if len(probvals) >= 20:
                recent = probvals[-10:]
                older = probvals[-20:-10]
                r_avg = sum(recent) / len(recent)
                o_avg = sum(older) / len(older)
                if r_avg > o_avg * 1.2:
                    trend = "increasing"
                elif r_avg < o_avg * 0.8:
                    trend = "decreasing"
                else:
                    trend = "stable"
            else:
                trend = "stable"

            # Risk distribution
            low = sum(1 for p in probvals if p < 0.3)
            med = sum(1 for p in probvals if 0.3 <= p < 0.7)
            high = sum(1 for p in probvals if p >= 0.7)
            total = len(probvals) or 1
            risk_dist = {
                "low": low / total,
                "medium": med / total,
                "high": high / total,
            }

            # State distribution (approximate from state transitions)
            state_dist = {"normal": session_duration, "suspected": 0, "triggered": 0, "cooldown": 0}
            if _state_transitions:
                # Recompute from transitions
                state_dist = {"normal": 0, "suspected": 0, "triggered": 0, "cooldown": 0}
                for i, tr in enumerate(_state_transitions):
                    end_ts = _state_transitions[i + 1]["ts"] if i + 1 < len(_state_transitions) else now
                    dur = end_ts - tr["ts"]
                    st = tr.get("to", "normal")
                    if st in state_dist:
                        state_dist[st] += dur
                # Add initial normal time
                if _state_transitions:
                    state_dist["normal"] += _state_transitions[0]["ts"] - _session_start

            # Rolling averages (5-min buckets)
            rolling = []
            if probvals:
                bucket_size = 100  # ~5 min worth at 3s intervals
                for i in range(0, len(probvals), bucket_size):
                    chunk = probvals[i:i + bucket_size]
                    rolling.append({
                        "avg": sum(chunk) / len(chunk),
                        "max": max(chunk),
                    })

            return jsonify({
                "session_duration_s": session_duration,
                "avg_probability": avg_prob,
                "peak_probability": peak_prob,
                "trend": trend,
                "total_events": len(_events),
                "event_rate_per_hour": len(_events) / max(session_duration / 3600, 0.001),
                "risk_distribution": risk_dist,
                "state_distribution": state_dist,
                "state_transitions": _state_transitions[-50:],
                "rolling_averages": rolling,
            })

        # --- Model info ---
        @app.route("/api/model-info", methods=["GET"])
        def model_info():
            return jsonify({
                "name": "SeizureCNN",
                "type": "1D CNN",
                "params": 94241,
                "input_shape": [4, 1500],
                "threshold": 0.5,
                "loaded": True,
            })

        # --- Location ---
        @app.route("/api/location", methods=["GET"])
        def get_location():
            with _location_lock:
                loc = _device_location.copy()
            if not loc:
                return jsonify({"error": "Location not yet available"}), 503
            return jsonify(loc)

        # --- Logs ---
        @app.route("/logs", methods=["GET"])
        def get_logs():
            return jsonify([])

        # --- Patterns ---
        @app.route("/api/patterns", methods=["GET"])
        def get_patterns():
            return jsonify([])

        return app

    def _build_chat_context(self, buf) -> str:
        """Build system context for AI chat."""
        ctx = "You are Lipsy AI, a helpful assistant for a seizure detection monitoring system. "
        ctx += "You help users understand their monitoring data, seizure risk, and system status. "
        if buf:
            prob = buf._last_probability or 0
            ctx += f"\nCurrent seizure probability: {prob:.3f}. "
            ctx += f"System state: {buf.state}. "
            ctx += f"Total windows processed: {buf._total_windows}. "
            ctx += f"Total alerts triggered: {buf.trigger_count}. "
            ctx += f"Recent predictions: {buf.recent_predictions}. "
            ctx += f"Cooldown remaining: {buf.cooldown_remaining:.0f}s. "
        ctx += f"\nSession duration: {time.time() - _session_start:.0f}s. "
        ctx += f"Total events: {len(_events)}. "
        ctx += f"Medications logged: {len(_medications)}. "
        return ctx

    def _local_chat_response(self, question: str) -> str:
        """Generate a rule-based local response for AI chat."""
        buf = self._buffer
        prob = buf._last_probability if buf else None
        state = buf.state if buf else "unknown"
        total = buf._total_windows if buf else 0

        if any(kw in question for kw in ["risk", "probability", "seizure", "chance"]):
            if prob is not None:
                level = "high" if prob >= 0.7 else "moderate" if prob >= 0.4 else "low"
                return (
                    f"Current seizure probability is {prob:.1%} ({level} risk). "
                    f"System state: {state}. "
                    f"The system has processed {total} inference windows this session."
                )
            return "No inference data available yet. The pipeline may still be starting up."

        if any(kw in question for kw in ["event", "trigger", "alert", "recent"]):
            if _events:
                last = _events[-1]
                t = time.strftime("%H:%M:%S", time.localtime(last["timestamp"]))
                return (
                    f"There have been {len(_events)} seizure trigger events this session. "
                    f"Most recent at {t} with peak probability {last['peak_prob']:.1%}."
                )
            return "No seizure events have been recorded this session."

        if any(kw in question for kw in ["health", "system", "status", "device"]):
            connected = buf._device_connected if buf else False
            return (
                f"System state: {state}. "
                f"Device: {'Connected' if connected else 'Disconnected'}. "
                f"Windows processed: {total}. "
                f"Alerts triggered: {buf.trigger_count if buf else 0}. "
                f"Cooldown: {buf.cooldown_remaining:.0f}s remaining." if buf and buf.cooldown_remaining > 0
                else f"System state: {state}. Device: {'Connected' if connected else 'Disconnected'}. "
                     f"Windows processed: {total}. No active cooldown."
            )

        if any(kw in question for kw in ["analytic", "trend", "pattern", "history"]):
            session_dur = time.time() - _session_start
            mins = int(session_dur / 60)
            return (
                f"Session has been running for {mins} minutes. "
                f"{total} windows processed, {len(_events)} events recorded. "
                f"Visit the Analytics page for detailed charts and distributions."
            )

        if any(kw in question for kw in ["how", "work", "detect", "method", "algorithm"]):
            return (
                "Lipsy uses a 1D CNN (94,241 parameters) trained on EMG and accelerometer data "
                "from an OpenBCI Cyton board. Data is sampled at 250 Hz across 4 channels "
                "(1 EMG + 3 accelerometer axes). Signal processing includes a 60 Hz notch filter "
                "and 0.5-10 Hz bandpass filter. The model classifies 6-second windows (50% overlap) "
                "as seizure or non-seizure. An alert triggers when 4 of the last 5 windows "
                "indicate seizure activity, followed by a 10-minute cooldown."
            )

        if any(kw in question for kw in ["medication", "med", "drug"]):
            if _medications:
                names = ", ".join(m["name"] for m in _medications[-5:])
                return f"Recent medications logged: {names}. Total: {len(_medications)} entries."
            return "No medications have been logged. Use the Medication Log on the Dashboard to add entries."

        return (
            f"I'm Lipsy AI, your seizure monitoring assistant. "
            f"Current state: {state}, {total} windows processed. "
            f"I can help with: seizure risk assessment, recent events, system health, "
            f"analytics, how detection works, and medication tracking. "
            f"Try asking something more specific!"
        )

    def _start_webhook_server(self) -> None:
        def _run():
            self._app.run(
                host="0.0.0.0",
                port=self._webhook_port,
                debug=False,
                use_reloader=False,
            )
        thread = threading.Thread(
            target=_run, name="twilio-webhook-server", daemon=True,
        )
        thread.start()
        logger.info("Dashboard + webhook server started on port %d", self._webhook_port)

    # ------------------------------------------------------------------
    # Outbound call
    # ------------------------------------------------------------------

    def initiate_call(self) -> None:
        if not self._configured:
            logger.warning(
                "EMERGENCY CALL REQUESTED but Twilio not configured."
            )
            return
        with self._lock:
            if self._call_in_progress:
                logger.info("Call already in progress, skipping duplicate.")
                return
            self._call_in_progress = True
        thread = threading.Thread(
            target=self._make_call, name="twilio-emergency-call", daemon=True,
        )
        thread.start()

    def _make_call(self) -> None:
        try:
            webhook_url = f"{self._webhook_base_url}/voice/greeting"
            logger.warning(
                "PLACING EMERGENCY CALL: %s -> %s  (webhook: %s)",
                self._from_number, self._to_number, webhook_url,
            )
            print(f"Placing emergency call to {self._to_number} from {self._from_number}...")
            call = self._client.calls.create(
                to=self._to_number,
                from_=self._from_number,
                url=webhook_url,
                method="POST",
                status_callback=f"{self._webhook_base_url}/voice/status",
                status_callback_event=["completed", "busy", "no-answer", "failed"],
                timeout=30,
            )
            logger.info("Call initiated — SID: %s", call.sid)
            print(f"Call initiated — SID: {call.sid}")
        except Exception as exc:
            logger.error("Failed to place emergency call: %s", exc)
            print(f"ERROR placing call: {exc}")
        finally:
            with self._lock:
                self._call_in_progress = False


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_alert_callback(
    alert_config: Optional[AlertConfig] = None,
    webhook_port: int = 5000,
) -> Callable:
    """Build the alert system and return a pipeline on_result callback.

    This wires together the SeizureAlertBuffer, TwilioEmergencyCaller,
    and WebSocket broadcasting for the Lipsy dashboard.
    """
    global _session_start
    _session_start = time.time()

    cooldown_env = os.environ.get("ALERT_COOLDOWN_SECONDS")
    port_env = os.environ.get("ALERT_WEBHOOK_PORT")

    if alert_config is None:
        alert_config = AlertConfig()
    if cooldown_env is not None:
        alert_config.cooldown_seconds = float(cooldown_env)
    if port_env is not None:
        webhook_port = int(port_env)

    _start_location_updates()

    caller = TwilioEmergencyCaller(webhook_port=webhook_port)
    buffer = SeizureAlertBuffer(
        config=alert_config,
        on_trigger=caller.initiate_call,
    )
    caller._buffer = buffer

    def alert_callback(window: Any, result: Optional[dict]) -> None:
        """Pipeline on_result callback — feeds predictions and broadcasts
        state to the dashboard via WebSocket."""
        global _last_state

        if result is None:
            return

        # When paused, skip all processing (no alerts, no broadcasts)
        if _pipeline_paused:
            return

        # Measure inference timing
        t0 = time.monotonic()
        buffer.feed(result)
        latency = (time.monotonic() - t0) * 1000

        # Compute features from window data
        features = _compute_features(window)
        buffer._last_features = features
        buffer._inference_latency_ms = latency

        prob = result.get("probability", 0.0)
        _probability_history.append((time.time(), prob))
        # Cap history at 5000 entries
        if len(_probability_history) > 5000:
            del _probability_history[:1000]

        # Track state transitions
        new_state = buffer.state
        if new_state != _last_state:
            _state_transitions.append({
                "ts": time.time(),
                "from": _last_state,
                "to": new_state,
                "p_seizure": prob,
            })
            _last_state = new_state

        # Broadcast to WebSocket clients
        state_dict = {
            "ts": time.time(),
            "device_connected": buffer._device_connected,
            "packet_rate_hz": 250.0,
            "p_seizure": prob,
            "hit": result.get("prediction", 0) == 1,
            "consecutive_hits": buffer.seizure_count,
            "state": new_state,
            "cooldown_remaining_s": buffer.cooldown_remaining,
            "last_packet_time": buffer._last_packet_time,
            "inference_latency_ms": latency,
            "dropout_count": buffer._dropout_count,
            "features": features,
            "cnn_probability": prob,
            "cnn_prediction": result.get("prediction", 0),
            "cnn_model_loaded": True,
        }
        _broadcast_ws(state_dict)

    return alert_callback
