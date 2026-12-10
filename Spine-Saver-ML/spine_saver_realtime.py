"""
Spine-Saver Real-Time Posture Prediction from UDP stream.

This script:
1) Trains SVM and KNN models on existing MPU6050 + WISDM datasets
2) Listens for live UDP packets from ESP8266/ESP32 sensor
3) Reads live accelerometer/gyroscope data in real-time
4) Buffers readings into rolling windows and extracts features
5) Displays live posture predictions and running accuracy in a rich terminal UI

Usage:
    python spine_saver_realtime.py
    python spine_saver_realtime.py --udp-bind-host 0.0.0.0 --udp-port 5005
    python spine_saver_realtime.py --udp-bind-host 0.0.0.0 --udp-port 5005 --window-size 50 --step-size 10
    python spine_saver_realtime.py --udp-bind-host 0.0.0.0 --udp-port 5005 --prediction-interval-seconds 2 --posture-change-delay-seconds 4
    python spine_saver_realtime.py --udp-bind-host 0.0.0.0 --udp-port 5005 --quick-start
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ──────────────────────────────────────────────────────────────────────────────
# Import core pipeline functions from the training script
# ──────────────────────────────────────────────────────────────────────────────
from spine_saver_posture_ml import (
    NUMERIC_COLUMNS,
    STANDARD_COLUMNS,
    build_rolling_features,
    load_and_merge,
    train_models,
)


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
POSTURE_EMOJI = {
    "Upright": "✅",
    "Slouched": "⚠️",
    "Asymmetric Leaning": "↗️",
}

POSTURE_COLOR = {
    "Upright": "\033[92m",        # Green
    "Slouched": "\033[93m",       # Yellow
    "Asymmetric Leaning": "\033[91m",  # Red
}

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
WHITE = "\033[97m"
GRAY = "\033[90m"


class LiveDashboardState:
    """Thread-safe in-memory state for the dashboard HTTP API."""

    def __init__(self, project_root: Path):
        self._project_root = project_root
        self._lock = threading.Lock()
        self._recalibrate_requested = False
        self._reset_requested = False
        self._state: Dict[str, Any] = {
            "connected": False,
            "is_running": True,
            "last_update": None,
            "session_seconds": 0,
            "total_predictions": 0,
            "prediction_counts": {
                "Upright": 0,
                "Slouched": 0,
                "Asymmetric Leaning": 0,
            },
            "current_prediction": {},
            "current_reading": {},
            "tilt_metrics": {
                "pitch": 0.0,
                "roll": 0.0,
                "delta_pitch": 0.0,
                "delta_roll": 0.0,
            },
            "rule_prediction": None,
            "model_debug": {},
            "active_model": "KNN",
            "model_accuracies": {},
            "history": [],
            "bad_posture_seconds": 0.0,
            "alert_message": "",
            "report_path": "",
        }

    def update(self, updates: Dict[str, Any]) -> None:
        with self._lock:
            self._state.update(updates)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def request_recalibration(self) -> None:
        with self._lock:
            self._recalibrate_requested = True

    def consume_recalibration_request(self) -> bool:
        with self._lock:
            if not self._recalibrate_requested:
                return False
            self._recalibrate_requested = False
            return True

    def request_reset(self) -> None:
        with self._lock:
            self._reset_requested = True

    def set_running(self, is_running: bool) -> None:
        with self._lock:
            self._state["is_running"] = bool(is_running)
            if is_running:
                self._state["alert_message"] = "Monitoring resumed from dashboard."
            else:
                self._state["alert_message"] = "Monitoring paused from dashboard."

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._state.get("is_running", True))

    def consume_reset_request(self) -> bool:
        with self._lock:
            if not self._reset_requested:
                return False
            self._reset_requested = False
            return True

    def clear_session_state(self) -> None:
        with self._lock:
            self._state.update(
                {
                    "session_seconds": 0,
                    "total_predictions": 0,
                    "prediction_counts": {
                        "Upright": 0,
                        "Slouched": 0,
                        "Asymmetric Leaning": 0,
                    },
                    "current_prediction": {},
                    "history": [],
                    "bad_posture_seconds": 0.0,
                    "alert_message": "Session reset from dashboard.",
                }
            )

    def generate_session_report(self) -> str:
        data = self.snapshot()
        reports_dir = self._project_root / "data" / "processed" / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = reports_dir / f"session_report_{stamp}.txt"

        total_predictions = int(data.get("total_predictions", 0))
        prediction_counts = data.get("prediction_counts", {}) or {}
        good = int(prediction_counts.get("Upright", 0))
        bad = int(prediction_counts.get("Slouched", 0)) + int(
            prediction_counts.get("Asymmetric Leaning", 0)
        )

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("Spine-Saver Session Report\n")
            f.write("=" * 40 + "\n")
            f.write(f"Generated at: {datetime.now().isoformat(timespec='seconds')}\n")
            f.write(f"Session seconds: {int(data.get('session_seconds', 0))}\n")
            f.write(f"Total predictions: {total_predictions}\n")
            f.write(f"Good posture count: {good}\n")
            f.write(f"Needs correction count: {bad}\n")
            f.write("\nPosture counts:\n")
            for label in ["Upright", "Slouched", "Asymmetric Leaning"]:
                f.write(f"- {label}: {int(prediction_counts.get(label, 0))}\n")

            f.write("\nRecent history:\n")
            history = list(data.get("history", []))[-20:]
            if not history:
                f.write("- No predictions yet\n")
            for row in history:
                ts = str(row.get("time", "N/A"))
                pred_map = row.get("predictions", {}) or {}
                primary = next(iter(pred_map.values()), "N/A")
                f.write(f"- {ts}: {primary}\n")

        with self._lock:
            self._state["report_path"] = str(report_path)

        return str(report_path)


class DashboardAPIHandler(BaseHTTPRequestHandler):
    """Simple read-only JSON API for the live posture dashboard."""

    state_provider: Optional[Callable[[], Dict[str, Any]]] = None
    state_object: Optional[LiveDashboardState] = None
    hardware_socket: Optional[socket.socket] = None
    hardware_broadcast_ip: str = "255.255.255.255"
    hardware_port: int = 5005

    def _set_headers(self, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self) -> None:
        self._set_headers(204)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._set_headers(200)
            self.wfile.write(json.dumps({"ok": True}).encode("utf-8"))
            return

        if self.path != "/api/status":
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "not_found"}).encode("utf-8"))
            return

        provider = self.state_provider
        payload = provider() if provider is not None else {"error": "state_unavailable"}

        self._set_headers(200)
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_POST(self) -> None:
        state = self.state_object
        if state is None:
            self._set_headers(500)
            self.wfile.write(json.dumps({"error": "state_unavailable"}).encode("utf-8"))
            return

        if self.path == "/api/calibrate":
            state.request_recalibration()
            self._set_headers(200)
            self.wfile.write(
                json.dumps({"ok": True, "message": "Recalibration request queued."}).encode("utf-8")
            )
            return

        if self.path == "/api/start":
            state.set_running(True)
            self._set_headers(200)
            self.wfile.write(
                json.dumps({"ok": True, "message": "Monitoring resumed."}).encode("utf-8")
            )
            return

        if self.path == "/api/pause":
            state.set_running(False)
            self._set_headers(200)
            self.wfile.write(
                json.dumps({"ok": True, "message": "Monitoring paused."}).encode("utf-8")
            )
            return

        if self.path == "/api/reset":
            state.request_reset()
            self._set_headers(200)
            self.wfile.write(
                json.dumps({"ok": True, "message": "Session reset request queued."}).encode("utf-8")
            )
            return

        if self.path == "/api/report":
            report_path = state.generate_session_report()
            self._set_headers(200)
            self.wfile.write(
                json.dumps(
                    {
                        "ok": True,
                        "message": "Report generated successfully.",
                        "report_path": report_path,
                    }
                ).encode("utf-8")
            )
            return

        if self.path == "/api/hardware-alert":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
                data = json.loads(body) if body else {}

                # Extract haptic and buzzer flags from request
                enable_haptic = data.get("haptic", True)
                enable_buzzer = data.get("buzzer", True)

                if not enable_haptic and not enable_buzzer:
                    self._set_headers(200)
                    self.wfile.write(
                        json.dumps(
                            {
                                "ok": True,
                                "message": "Hardware alert skipped (both feedback options disabled).",
                                "haptic": enable_haptic,
                                "buzzer": enable_buzzer,
                            }
                        ).encode("utf-8")
                    )
                    return

                print(f"{MAGENTA}🔊 Hardware alert request: haptic={enable_haptic}, buzzer={enable_buzzer}{RESET}", file=sys.stderr)

                # Send alert to hardware only if the socket is available.
                if self.hardware_socket:
                    try:
                        self.hardware_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    except OSError:
                        pass

                if enable_haptic and enable_buzzer:
                    message = "ALERT:ALL"
                elif enable_buzzer:
                    message = "ALERT:BUZZER"
                else:
                    message = "ALERT:HAPTIC"

                try:
                    target_socket = self.hardware_socket
                    if target_socket is None:
                        target_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        target_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

                    print(
                        f"{MAGENTA}📡 Sending UDP {message} to {self.hardware_broadcast_ip}:{self.hardware_port}{RESET}",
                        file=sys.stderr,
                    )
                    target_socket.sendto(
                        message.encode("utf-8"),
                        (self.hardware_broadcast_ip, self.hardware_port)
                    )
                    print(f"{POSTURE_COLOR['Upright']}✔ Hardware alert sent successfully{RESET}", file=sys.stderr)
                    self._set_headers(200)
                    self.wfile.write(
                        json.dumps({
                            "ok": True,
                            "message": "Hardware alert triggered.",
                            "command": message,
                            "haptic": enable_haptic,
                            "buzzer": enable_buzzer,
                        }).encode("utf-8")
                    )
                    return
                except Exception as e:
                    print(f"{POSTURE_COLOR['Slouched']}✖ Hardware alert send failed: {e}{RESET}", file=sys.stderr)
                    self._set_headers(500)
                    self.wfile.write(
                        json.dumps({"error": f"Failed to send hardware alert: {str(e)}"}).encode("utf-8")
                    )
                    return
            except Exception as e:
                print(f"{POSTURE_COLOR['Slouched']}✖ Hardware alert handler error: {e}{RESET}", file=sys.stderr)
                self._set_headers(400)
                self.wfile.write(
                    json.dumps({"error": f"Invalid request: {str(e)}"}).encode("utf-8")
                )
                return

        self._set_headers(404)
        self.wfile.write(json.dumps({"error": "not_found"}).encode("utf-8"))

    def log_message(self, format: str, *args: Any) -> None:
        # Silence per-request logs to keep the terminal dashboard readable.
        return


def start_dashboard_api_server(
    host: str,
    port: int,
    state: LiveDashboardState,
    hardware_socket: Optional[socket.socket] = None,
) -> Tuple[HTTPServer, threading.Thread]:
    """Start the local HTTP API server in a daemon thread."""
    DashboardAPIHandler.state_provider = state.snapshot
    DashboardAPIHandler.state_object = state
    DashboardAPIHandler.hardware_socket = hardware_socket
    server = HTTPServer((host, port), DashboardAPIHandler)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Spine-Saver Real-Time Posture Prediction"
    )
    parser.add_argument(
        "--udp-bind-host",
        type=str,
        default="0.0.0.0",
        help="UDP host/IP to bind on this PC (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--udp-port",
        type=int,
        default=5005,
        help="UDP port to listen on (default: 5005)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=50,
        help="Rolling window size for feature extraction (default: 50)",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=10,
        help="Step size between predictions (default: 10)",
    )
    parser.add_argument(
        "--prediction-interval-seconds",
        type=float,
        default=2.0,
        help="Minimum time between predictions in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--posture-change-delay-seconds",
        type=float,
        default=4.0,
        help="How long a new posture must persist before switching labels (default: 4.0)",
    )
    parser.add_argument(
        "--smoothing-size",
        type=int,
        default=3,
        help="Number of recent predictions used for majority-vote smoothing (default: 3)",
    )
    parser.add_argument(
        "--calibration-seconds",
        type=float,
        default=5.0,
        help="Personal upright calibration duration in seconds (default: 5.0)",
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="Skip personalized upright baseline calibration before live predictions.",
    )
    parser.add_argument(
        "--lean-threshold-deg",
        type=float,
        default=10.0,
        help="Relative roll angle threshold for leaning detection (default: 10.0)",
    )
    parser.add_argument(
        "--slouch-threshold-deg",
        type=float,
        default=12.0,
        help="Relative pitch angle threshold for slouching detection (default: 12.0)",
    )
    parser.add_argument(
        "--bad-posture-alert-seconds",
        type=float,
        default=20.0,
        help="Trigger an alert when bad posture persists this long (default: 20.0)",
    )
    parser.add_argument(
        "--alert-cooldown-seconds",
        type=float,
        default=10.0,
        help="Minimum seconds between repeated bad-posture alerts (default: 10.0)",
    )
    parser.add_argument(
        "--quick-start",
        action="store_true",
        help="Load cached trained models to skip full retraining when available.",
    )
    parser.add_argument(
        "--model-cache-path",
        type=str,
        default="data/processed/realtime_models.pkl",
        help="Path to model cache file used by --quick-start.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="KNN",
        choices=["SVM", "KNN", "both"],
        help="Which model to use for live predictions (default: KNN)",
    )
    parser.add_argument(
        "--history-size",
        type=int,
        default=15,
        help="Number of recent predictions to display (default: 15)",
    )
    parser.add_argument(
        "--no-wait-udp",
        action="store_true",
        help="Exit immediately if UDP bind fails.",
    )
    parser.add_argument(
        "--udp-retry-seconds",
        type=float,
        default=2.0,
        help="Seconds between UDP bind retries (default: 2.0)",
    )
    parser.add_argument(
        "--dashboard-host",
        type=str,
        default="127.0.0.1",
        help="Host/IP for local dashboard API server (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8765,
        help="Port for local dashboard API server (default: 8765)",
    )
    parser.add_argument(
        "--disable-dashboard-api",
        action="store_true",
        help="Disable local dashboard API server.",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="Start live prediction immediately without waiting for Enter.",
    )
    return parser.parse_args()


def train_offline_models(
    window_size: int = 50, step_size: int = 25
) -> Tuple[Dict[str, Pipeline], Dict[str, float], pd.DataFrame, pd.Series]:
    """
    Train SVM and KNN models on existing datasets.
    Returns models, their test accuracies, and test data for reference.
    """
    project_root = Path(__file__).resolve().parent
    mpu_dir = project_root / "data" / "raw" / "mpu6050"
    wisdm_raw = (
        project_root
        / "data"
        / "raw"
        / "wisdm"
        / "WISDM-Dataset-2021"
        / "data"
        / "WISDM_ar_v1.1_raw.txt"
    )

    print(f"\n{CYAN}📊 Loading & merging datasets...{RESET}")
    merged = load_and_merge(
        csv_paths=[],
        mpu_dir=mpu_dir,
        wisdm_raw=wisdm_raw,
        label_mode="derive_posture",
    )
    print(f"   ├─ Merged dataset: {BOLD}{merged.shape[0]:,}{RESET} rows")
    dist = merged["Posture_Label"].value_counts()
    for label, count in dist.items():
        emoji = POSTURE_EMOJI.get(label, "•")
        print(f"   ├─ {emoji} {label}: {count:,}")

    print(f"\n{CYAN}⚙️  Extracting rolling-window features...{RESET}")
    X, y = build_rolling_features(merged, window_size=window_size, step_size=step_size)
    print(f"   ├─ Feature matrix: {X.shape[0]:,} windows × {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n{CYAN}🤖 Training models...{RESET}")
    models = train_models(X_train, y_train)

    accuracies = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        accuracies[name] = acc
        print(f"   ├─ {name}: {BOLD}{acc:.4f}{RESET} accuracy on test set")

    return models, accuracies, X_test, y_test


def load_model_cache(
    cache_path: Path,
) -> Optional[Tuple[Dict[str, Pipeline], Dict[str, float], str]]:
    """Load cached models and accuracies for fast startup."""
    if not cache_path.exists():
        return None

    try:
        with open(cache_path, "rb") as f:
            payload = pickle.load(f)
    except Exception:
        return None

    models = payload.get("models")
    accuracies_raw = payload.get("accuracies", {})
    saved_at = str(payload.get("saved_at", "unknown"))

    if not isinstance(models, dict) or not isinstance(accuracies_raw, dict):
        return None

    accuracies: Dict[str, float] = {}
    for name, val in accuracies_raw.items():
        try:
            accuracies[str(name)] = float(val)
        except (TypeError, ValueError):
            continue

    if not accuracies:
        return None

    return models, accuracies, saved_at


def save_model_cache(
    cache_path: Path,
    models: Dict[str, Pipeline],
    accuracies: Dict[str, float],
) -> None:
    """Persist trained models so future runs can skip expensive retraining."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": models,
        "accuracies": accuracies,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(cache_path, "wb") as f:
        pickle.dump(payload, f)


def parse_sensor_line(line: str) -> Optional[Dict[str, float]]:
    """
    Parse a line of sensor payload text into IMU readings.

    Supports multiple common formats:
      - CSV: "ax,ay,az,gx,gy,gz"
      - CSV with labels: "ax,ay,az,gx,gy,gz,label"
      - Key-value: "AX:1.23 AY:4.56 AZ:7.89 GX:0.1 GY:0.2 GZ:0.3"
      - JSON-like: {"ax":1.23,"ay":4.56,...}
      - 3-value (accel only): "ax,ay,az"
    """
    line = line.strip()
    if not line or line.startswith("#") or line.startswith("//"):
        return None

    # Try CSV format (most common from ESP UDP payloads)
    parts = line.replace(";", "").split(",")

    # Filter out non-numeric parts (skip labels, timestamps, etc.)
    numeric_parts = []
    for p in parts:
        p = p.strip()
        try:
            numeric_parts.append(float(p))
        except ValueError:
            continue

    if len(numeric_parts) >= 6:
        # Full 6-axis IMU data: ax, ay, az, gx, gy, gz
        result = {
            "Accel_X": numeric_parts[0],
            "Accel_Y": numeric_parts[1],
            "Accel_Z": numeric_parts[2],
            "Gyro_X": numeric_parts[3],
            "Gyro_Y": numeric_parts[4],
            "Gyro_Z": numeric_parts[5],
        }
        print(f"{CYAN}✓ Parsed 6-axis: {result}{RESET}", file=sys.stderr)
        return result
    elif len(numeric_parts) >= 3:
        # Accelerometer only (3 axes)
        result = {
            "Accel_X": numeric_parts[0],
            "Accel_Y": numeric_parts[1],
            "Accel_Z": numeric_parts[2],
            "Gyro_X": 0.0,
            "Gyro_Y": 0.0,
            "Gyro_Z": 0.0,
        }
        print(f"{CYAN}✓ Parsed 3-axis: {result}{RESET}", file=sys.stderr)
        return result

    print(f"{POSTURE_COLOR['Slouched']}✗ Parse failed: line='{line}' parts={len(numeric_parts)}{RESET}", file=sys.stderr)
    return None


def extract_features_from_window(
    window: List[Dict[str, float]],
) -> Optional[pd.DataFrame]:
    """Extract mean + variance features from a buffered window of readings."""
    if not window:
        return None

    df = pd.DataFrame(window)
    feats = {}
    for axis in NUMERIC_COLUMNS:
        feats[f"{axis}_mean"] = float(df[axis].mean())
        feats[f"{axis}_var"] = float(df[axis].var(ddof=0))

    return pd.DataFrame([feats])


def apply_personal_baseline(
    reading: Dict[str, float], baseline: Dict[str, float]
) -> Dict[str, float]:
    """Zero-out readings against user-specific upright calibration baseline."""
    return {
        axis: float(reading.get(axis, 0.0) - baseline.get(axis, 0.0))
        for axis in NUMERIC_COLUMNS
    }


def compute_pitch_roll_deg(ax: float, ay: float, az: float) -> Tuple[float, float]:
    """Compute pitch and roll angles from accelerometer values."""
    eps = 1e-8
    roll = float(np.degrees(np.arctan2(ay, np.sqrt(ax * ax + az * az + eps))))
    pitch = float(np.degrees(np.arctan2(ax, np.sqrt(ay * ay + az * az + eps))))
    return pitch, roll


def infer_rule_posture(
    raw_window: List[Dict[str, float]],
    baseline: Dict[str, float],
    slouch_threshold_deg: float,
    lean_threshold_deg: float,
) -> Tuple[str, Dict[str, float]]:
    """Infer posture from baseline-relative tilt, using window-averaged accel values."""
    if not raw_window:
        return "Upright", {
            "delta_pitch": 0.0,
            "delta_roll": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
        }

    window_df = pd.DataFrame(raw_window)
    ax = float(window_df["Accel_X"].mean())
    ay = float(window_df["Accel_Y"].mean())
    az = float(window_df["Accel_Z"].mean())

    pitch, roll = compute_pitch_roll_deg(ax, ay, az)
    base_pitch, base_roll = compute_pitch_roll_deg(
        float(baseline.get("Accel_X", 0.0)),
        float(baseline.get("Accel_Y", 0.0)),
        float(baseline.get("Accel_Z", 0.0)),
    )

    delta_pitch = pitch - base_pitch
    delta_roll = roll - base_roll

    posture = "Upright"
    if abs(delta_roll) >= lean_threshold_deg:
        posture = "Asymmetric Leaning"
    elif abs(delta_pitch) >= slouch_threshold_deg:
        posture = "Slouched"

    return posture, {
        "delta_pitch": delta_pitch,
        "delta_roll": delta_roll,
        "pitch": pitch,
        "roll": roll,
    }


def majority_vote(labels: deque) -> Optional[str]:
    """Return most frequent label; break ties using most recent prediction."""
    if not labels:
        return None

    counts: Dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    recent_first = list(reversed(labels))
    return max(counts, key=lambda lbl: (counts[lbl], -recent_first.index(lbl)))


def stabilize_prediction(
    model_name: str,
    candidate_label: str,
    now_ts: float,
    stable_predictions: Dict[str, str],
    pending_predictions: Dict[str, str],
    pending_since: Dict[str, float],
    change_delay_seconds: float,
) -> str:
    """Require label persistence over time before switching posture state."""
    stable_label = stable_predictions.get(model_name)
    if stable_label is None:
        stable_predictions[model_name] = candidate_label
        pending_predictions.pop(model_name, None)
        pending_since.pop(model_name, None)
        return candidate_label

    if candidate_label == stable_label:
        pending_predictions.pop(model_name, None)
        pending_since.pop(model_name, None)
        return stable_label

    if pending_predictions.get(model_name) != candidate_label:
        pending_predictions[model_name] = candidate_label
        pending_since[model_name] = now_ts
        return stable_label

    started_at = pending_since.get(model_name, now_ts)
    if now_ts - started_at >= change_delay_seconds:
        stable_predictions[model_name] = candidate_label
        pending_predictions.pop(model_name, None)
        pending_since.pop(model_name, None)
        return candidate_label

    return stable_label


def recv_udp_payload(sock: socket.socket) -> Optional[str]:
    """Receive and decode one UDP payload, returning None on timeout."""
    try:
        data, addr = sock.recvfrom(256)
    except socket.timeout:
        return None
    except OSError:
        return None

    if not data:
        return None

    payload = data.decode("utf-8", errors="ignore").strip()
    print(f"{CYAN}📦 UDP packet from {addr}: {payload}{RESET}", file=sys.stderr)
    return payload


def collect_calibration_baseline(
    sock: socket.socket,
    calibration_seconds: float,
) -> Dict[str, float]:
    """Capture user-specific upright baseline over a short calibration period."""
    duration = max(0.5, calibration_seconds)
    deadline = time.time() + duration
    baseline_rows: List[Dict[str, float]] = []
    last_shown = -1

    print(f"\n{CYAN}🧍 Personalized Calibration (Upright Baseline){RESET}")
    print("  Sit upright and stay still while calibration is captured.")

    while time.time() < deadline:
        remaining = int(deadline - time.time()) + 1
        if remaining != last_shown:
            print(
                f"  {DIM}Calibrating... {remaining}s remaining{RESET}",
                end="\r",
                flush=True,
            )
            last_shown = remaining

        payload = recv_udp_payload(sock)
        if not payload:
            continue

        reading = parse_sensor_line(payload)
        if reading is not None:
            baseline_rows.append(reading)

    print(" " * 80, end="\r")
    if not baseline_rows:
        print(
            f"{POSTURE_COLOR['Slouched']}⚠ Calibration captured no valid sensor rows. Using zero baseline.{RESET}"
        )
        return {axis: 0.0 for axis in NUMERIC_COLUMNS}

    baseline_df = pd.DataFrame(baseline_rows)
    baseline = {
        axis: float(baseline_df[axis].mean()) if axis in baseline_df else 0.0
        for axis in NUMERIC_COLUMNS
    }

    print(
        f"{POSTURE_COLOR['Upright']}✔ Calibration complete ({len(baseline_rows)} samples).{RESET}"
    )
    return baseline


def should_recalibrate_now() -> bool:
    """Check whether user requested a live recalibration from keyboard input."""
    if os.name != "nt":
        return False

    try:
        import msvcrt
    except ImportError:
        return False

    if not msvcrt.kbhit():
        return False

    pressed = msvcrt.getwch()
    return bool(pressed and pressed.lower() == "c")


def render_dashboard(
    prediction_history: deque,
    current_prediction: Dict[str, str],
    current_reading: Dict[str, float],
    model_accuracies: Dict[str, float],
    total_predictions: int,
    prediction_counts: Dict[str, int],
    active_model: str,
    window_size: int,
    buffer_fill: int,
    start_time: float,
    tilt_metrics: Optional[Dict[str, float]] = None,
    rule_prediction: Optional[str] = None,
    model_debug: Optional[Dict[str, Dict[str, str]]] = None,
    bad_posture_seconds: float = 0.0,
    alert_message: str = "",
):
    """Render a rich terminal dashboard showing live predictions."""
    clear_screen()
    elapsed = time.time() - start_time
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    # ── Header ──
    print(f"{BOLD}{CYAN}")
    print("  ╔══════════════════════════════════════════════════════════════════╗")
    print("  ║          🦴  SPINE-SAVER  REAL-TIME  POSTURE  MONITOR          ║")
    print("  ╚══════════════════════════════════════════════════════════════════╝")
    print(f"{RESET}")

    # ── Status Bar ──
    now_str = datetime.now().strftime("%H:%M:%S")
    print(
        f"  {GRAY}⏱  Elapsed: {elapsed_str}  │  🕐 Time: {now_str}  │  "
        f"📦 Predictions: {total_predictions}  │  "
        f"📏 Buffer: {buffer_fill}/{window_size}{RESET}"
    )
    print()

    # ── Current Prediction (Big Display) ──
    if current_prediction:
        for model_name, pred_label in current_prediction.items():
            color = POSTURE_COLOR.get(pred_label, WHITE)
            emoji = POSTURE_EMOJI.get(pred_label, "•")
            print(f"  {BOLD}┌─────────────────────────────────────────────────────────────┐{RESET}")
            print(f"  {BOLD}│  {model_name} Prediction:                                          {RESET}")
            print(f"  {BOLD}│{RESET}")
            print(f"  {BOLD}│    {color}{emoji}  {pred_label.upper()}{RESET}                              ")
            print(f"  {BOLD}│{RESET}")
            print(f"  {BOLD}│  {DIM}Model accuracy (offline test): {model_accuracies.get(model_name, 0):.2%}{RESET}")
            print(f"  {BOLD}└─────────────────────────────────────────────────────────────┘{RESET}")
            print()
    else:
        print(f"  {DIM}⏳ Buffering sensor data... ({buffer_fill}/{window_size} readings){RESET}")
        print()

    # ── Live Sensor Readings ──
    if current_reading:
        print(f"  {CYAN}📡 Live Sensor Readings:{RESET}")
        print(
            f"     Accel  │ X: {current_reading['Accel_X']:>8.3f}  "
            f"Y: {current_reading['Accel_Y']:>8.3f}  "
            f"Z: {current_reading['Accel_Z']:>8.3f}"
        )
        print(
            f"     Gyro   │ X: {current_reading['Gyro_X']:>8.3f}  "
            f"Y: {current_reading['Gyro_Y']:>8.3f}  "
            f"Z: {current_reading['Gyro_Z']:>8.3f}"
        )
        print()

    if tilt_metrics is not None:
        rule_txt = rule_prediction if rule_prediction is not None else "N/A"
        print(f"  {CYAN}📐 Relative Tilt vs Baseline:{RESET}")
        print(
            f"     ΔPitch: {tilt_metrics.get('delta_pitch', 0.0):>7.2f}°  "
            f"ΔRoll: {tilt_metrics.get('delta_roll', 0.0):>7.2f}°  "
            f"Rule: {rule_txt}"
        )
        print()

    if model_debug:
        print(f"  {CYAN}🧪 Fusion Debug (Per Model):{RESET}")
        print(f"  {GRAY}{'─' * 112}{RESET}")
        print(
            f"     {GRAY}{'Model':<6} {'ML':<20} {'Rule':<20} {'Fused':<20} {'Smoothed':<20} {'Final':<20}{RESET}"
        )
        for model_name, dbg in model_debug.items():
            ml_label = dbg.get("ml", "N/A")
            rule_label = dbg.get("rule", "N/A")
            fused_label = dbg.get("fused", "N/A")
            smoothed_label = dbg.get("smoothed", "N/A")
            final_label = dbg.get("final", "N/A")
            print(
                f"     {model_name:<6} {ml_label:<20} {rule_label:<20} {fused_label:<20} {smoothed_label:<20} {final_label:<20}"
            )
        print(f"  {GRAY}{'─' * 112}{RESET}")
        print()

    if bad_posture_seconds > 0.0:
        print(
            f"  {POSTURE_COLOR['Slouched']}⏳ Current bad-posture duration: {bad_posture_seconds:>5.1f}s{RESET}"
        )
    if alert_message:
        print(f"  {POSTURE_COLOR['Asymmetric Leaning']}🚨 {alert_message}{RESET}")
    if bad_posture_seconds > 0.0 or alert_message:
        print()

    # ── Prediction Distribution ──
    if total_predictions > 0:
        print(f"  {CYAN}📊 Prediction Distribution:{RESET}")
        for label in ["Upright", "Slouched", "Asymmetric Leaning"]:
            count = prediction_counts.get(label, 0)
            pct = (count / total_predictions) * 100 if total_predictions > 0 else 0
            bar_len = int(pct / 2)
            color = POSTURE_COLOR.get(label, WHITE)
            emoji = POSTURE_EMOJI.get(label, "•")
            bar = "█" * bar_len + "░" * (50 - bar_len)
            print(
                f"     {emoji} {label:<22} {color}{bar}{RESET} "
                f"{pct:5.1f}% ({count})"
            )
        print()

    # ── Prediction History ──
    if prediction_history:
        print(f"  {CYAN}📜 Recent Predictions:{RESET}")
        print(f"  {GRAY}{'─' * 63}{RESET}")
        for entry in reversed(prediction_history):
            ts = entry["time"]
            for model_name, pred in entry["predictions"].items():
                color = POSTURE_COLOR.get(pred, WHITE)
                emoji = POSTURE_EMOJI.get(pred, "•")
                print(f"     {GRAY}{ts}{RESET}  │  {model_name:<4} → {color}{emoji} {pred}{RESET}")
        print(f"  {GRAY}{'─' * 63}{RESET}")
        print()

    # ── Model Info ──
    print(f"  {GRAY}Models: ", end="")
    for name, acc in model_accuracies.items():
        marker = "●" if name == active_model or active_model == "both" else "○"
        print(f"{marker} {name}={acc:.4f}  ", end="")
    print(f"{RESET}")
    print(f"  {GRAY}Press Ctrl+C to stop  │  Press 'c' to recalibrate baseline{RESET}")


def run_realtime_prediction(
    bind_host: str,
    udp_port: int,
    models: Dict[str, Pipeline],
    model_accuracies: Dict[str, float],
    window_size: int = 20,
    step_size: int = 10,
    active_model: str = "KNN",
    history_size: int = 15,
    wait_for_udp: bool = True,
    retry_seconds: float = 2.0,
    prediction_interval_seconds: float = 2.0,
    posture_change_delay_seconds: float = 4.0,
    smoothing_size: int = 3,
    calibration_seconds: float = 5.0,
    skip_calibration: bool = False,
    lean_threshold_deg: float = 10.0,
    slouch_threshold_deg: float = 12.0,
    bad_posture_alert_seconds: float = 20.0,
    alert_cooldown_seconds: float = 10.0,
    dashboard_state: Optional[LiveDashboardState] = None,
):
    """Main loop: read UDP data, buffer, predict, display."""
    raw_buffer: List[Dict[str, float]] = []
    prediction_history: deque = deque(maxlen=history_size)
    total_predictions = 0
    prediction_counts: Dict[str, int] = {}
    current_prediction: Dict[str, str] = {}
    current_reading: Dict[str, float] = {}
    current_tilt_metrics: Optional[Dict[str, float]] = None
    current_rule_prediction: Optional[str] = None
    current_model_debug: Dict[str, Dict[str, str]] = {}
    samples_since_predict = 0
    last_prediction_time = 0.0
    start_time = time.time()
    bad_posture_since: Optional[float] = None
    bad_posture_seconds = 0.0
    alert_message = ""
    last_alert_time = 0.0

    # Select which models to run
    if active_model == "both":
        active_models = models
    else:
        active_models = {active_model: models[active_model]}

    smoothing_window = max(1, smoothing_size)
    prediction_interval_seconds = max(0.2, prediction_interval_seconds)
    posture_change_delay_seconds = max(0.0, posture_change_delay_seconds)
    lean_threshold_deg = max(1.0, lean_threshold_deg)
    slouch_threshold_deg = max(1.0, slouch_threshold_deg)
    bad_posture_alert_seconds = max(1.0, bad_posture_alert_seconds)
    alert_cooldown_seconds = max(1.0, alert_cooldown_seconds)

    recent_predictions = {
        name: deque(maxlen=smoothing_window) for name in active_models.keys()
    }
    stable_predictions: Dict[str, str] = {}
    pending_predictions: Dict[str, str] = {}
    pending_since: Dict[str, float] = {}
    personal_baseline = {axis: 0.0 for axis in NUMERIC_COLUMNS}

    def reset_runtime_state(message: str) -> None:
        nonlocal raw_buffer
        nonlocal current_prediction
        nonlocal current_tilt_metrics
        nonlocal current_rule_prediction
        nonlocal current_model_debug
        nonlocal samples_since_predict
        nonlocal last_prediction_time
        nonlocal bad_posture_since
        nonlocal bad_posture_seconds
        nonlocal alert_message
        nonlocal prediction_counts
        nonlocal total_predictions
        nonlocal start_time

        raw_buffer.clear()
        prediction_history.clear()
        current_prediction = {}
        current_tilt_metrics = None
        current_rule_prediction = None
        current_model_debug = {}
        samples_since_predict = 0
        last_prediction_time = 0.0
        bad_posture_since = None
        bad_posture_seconds = 0.0
        alert_message = message
        prediction_counts = {}
        total_predictions = 0
        start_time = time.time()
        for q in recent_predictions.values():
            q.clear()
        stable_predictions.clear()
        pending_predictions.clear()
        pending_since.clear()

    print(f"\n{CYAN}📡 Binding UDP receiver on {bind_host}:{udp_port}...{RESET}")

    sock: Optional[socket.socket] = None
    while sock is None:
        try:
            candidate = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            candidate.settimeout(1.0)
            candidate.bind((bind_host, udp_port))
            sock = candidate
            print(f"{POSTURE_COLOR['Upright']}✔ UDP receiver is listening.{RESET}")

            # Attach socket to API handler for hardware alerts
            DashboardAPIHandler.hardware_socket = sock

            if skip_calibration:
                print(f"{DIM}Skipping personalized calibration. Using zero baseline.{RESET}")
            else:
                personal_baseline = collect_calibration_baseline(
                    sock=sock,
                    calibration_seconds=calibration_seconds,
                )
        except OSError as e:
            if not wait_for_udp:
                print(f"{POSTURE_COLOR['Slouched']}✖ Failed to bind UDP socket: {e}{RESET}")
                print("  Check that:")
                print("  1. The host/IP exists on this machine")
                print("  2. The UDP port is not already in use")
                print(
                    f"  3. Your ESP sender is targeting this PC and port ({bind_host}:{udp_port} or LAN IP:{udp_port})"
                )
                sys.exit(1)

            print(
                f"{POSTURE_COLOR['Slouched']}✖ UDP bind failed: {e}{RESET}\n"
                f"  {DIM}Retrying in {retry_seconds:.1f}s... (Ctrl+C to stop){RESET}"
            )
            try:
                time.sleep(max(retry_seconds, 0.2))
            except KeyboardInterrupt:
                print(f"\n\n{CYAN}🛑 Stopping before UDP listener start...{RESET}")
                return
        except KeyboardInterrupt:
            print(f"\n\n{CYAN}🛑 Stopping before UDP listener start...{RESET}")
            return

    try:
        while True:
            try:
                recalibrate_requested = should_recalibrate_now() or (
                    dashboard_state is not None
                    and dashboard_state.consume_recalibration_request()
                )
                if recalibrate_requested:
                    print(f"\n{CYAN}🔄 Recalibration requested...{RESET}")
                    personal_baseline = collect_calibration_baseline(
                        sock=sock,
                        calibration_seconds=calibration_seconds,
                    )

                    reset_runtime_state("Calibration complete.")
                    if dashboard_state is not None:
                        dashboard_state.clear_session_state()
                    continue

                reset_requested = (
                    dashboard_state is not None
                    and dashboard_state.consume_reset_request()
                )
                if reset_requested:
                    reset_runtime_state("Session reset from dashboard.")
                    if dashboard_state is not None:
                        dashboard_state.clear_session_state()
                    continue

                payload = recv_udp_payload(sock)
                if not payload:
                    continue

                raw_reading = parse_sensor_line(payload)
                if raw_reading is None:
                    continue

                reading = apply_personal_baseline(raw_reading, personal_baseline)

                current_reading = reading
                raw_buffer.append(raw_reading)
                samples_since_predict += 1
                now_ts = time.time()

                if dashboard_state is not None:
                    is_running = dashboard_state.is_running()
                    dashboard_state.update(
                        {
                            "connected": True,
                            "is_running": is_running,
                            "last_update": datetime.now().isoformat(timespec="seconds"),
                        }
                    )
                    if not is_running:
                        payload = recv_udp_payload(sock)
                        if payload:
                            raw_reading = parse_sensor_line(payload)
                            if raw_reading is not None:
                                reading = apply_personal_baseline(raw_reading, personal_baseline)
                                current_reading = reading
                                dashboard_state.update(
                                    {
                                        "current_reading": {
                                            key: float(val) for key, val in current_reading.items()
                                        }
                                    }
                                )

                        render_dashboard(
                            prediction_history=prediction_history,
                            current_prediction=current_prediction,
                            current_reading=current_reading,
                            model_accuracies=model_accuracies,
                            total_predictions=total_predictions,
                            prediction_counts=prediction_counts,
                            active_model=active_model,
                            window_size=window_size,
                            buffer_fill=min(len(raw_buffer), window_size),
                            start_time=start_time,
                            tilt_metrics=current_tilt_metrics,
                            rule_prediction=current_rule_prediction,
                            model_debug=current_model_debug,
                            bad_posture_seconds=bad_posture_seconds,
                            alert_message=dashboard_state.snapshot().get("alert_message", ""),
                        )
                        continue

                if dashboard_state is not None:
                    dashboard_state.update(
                        {
                            "connected": True,
                            "last_update": datetime.now().isoformat(timespec="seconds"),
                            "session_seconds": int(now_ts - start_time),
                            "current_reading": {
                                key: float(val) for key, val in current_reading.items()
                            },
                            "alert_message": alert_message,
                        }
                    )

                # Check if we have enough data and it's time to predict
                if (
                    len(raw_buffer) >= window_size
                    and samples_since_predict >= step_size
                    and (now_ts - last_prediction_time) >= prediction_interval_seconds
                ):
                    # Use the last window_size readings
                    window_raw = raw_buffer[-window_size:]
                    features = extract_features_from_window(window_raw)
                    rule_pred, tilt_metrics = infer_rule_posture(
                        raw_window=window_raw,
                        baseline=personal_baseline,
                        slouch_threshold_deg=slouch_threshold_deg,
                        lean_threshold_deg=lean_threshold_deg,
                    )
                    current_tilt_metrics = tilt_metrics
                    current_rule_prediction = rule_pred

                    if features is not None:
                        predictions: Dict[str, str] = {}
                        model_debug: Dict[str, Dict[str, str]] = {}
                        for name, model in active_models.items():
                            raw_pred = model.predict(features)[0]

                            # If ML says Upright but baseline-relative tilt is clearly off,
                            # trust the personalized tilt rule to avoid sticky Upright outputs.
                            fused_pred = raw_pred
                            if raw_pred == "Upright" and rule_pred != "Upright":
                                fused_pred = rule_pred

                            recent_predictions[name].append(fused_pred)

                            smoothed_pred = majority_vote(recent_predictions[name])
                            if smoothed_pred is None:
                                smoothed_pred = fused_pred

                            stable_pred = stabilize_prediction(
                                model_name=name,
                                candidate_label=smoothed_pred,
                                now_ts=now_ts,
                                stable_predictions=stable_predictions,
                                pending_predictions=pending_predictions,
                                pending_since=pending_since,
                                change_delay_seconds=posture_change_delay_seconds,
                            )
                            predictions[name] = stable_pred
                            model_debug[name] = {
                                "ml": raw_pred,
                                "rule": rule_pred,
                                "fused": fused_pred,
                                "smoothed": smoothed_pred,
                                "final": stable_pred,
                            }

                        current_prediction = predictions
                        current_model_debug = model_debug
                        total_predictions += 1
                        samples_since_predict = 0
                        last_prediction_time = now_ts

                        # Track distribution (use primary model)
                        primary_pred = list(predictions.values())[0]
                        if primary_pred == "Upright":
                            bad_posture_since = None
                            bad_posture_seconds = 0.0
                            alert_message = ""
                        else:
                            if bad_posture_since is None:
                                bad_posture_since = now_ts
                            bad_posture_seconds = now_ts - bad_posture_since
                            if (
                                bad_posture_seconds >= bad_posture_alert_seconds
                                and (now_ts - last_alert_time) >= alert_cooldown_seconds
                            ):
                                alert_message = (
                                    f"Bad posture persisted for {bad_posture_seconds:.0f}s "
                                    f"({primary_pred}). Sit upright."
                                )
                                last_alert_time = now_ts

                        prediction_counts[primary_pred] = (
                            prediction_counts.get(primary_pred, 0) + 1
                        )

                        # Add to history
                        prediction_history.append(
                            {
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "predictions": predictions,
                            }
                        )

                        if dashboard_state is not None:
                            dashboard_state.update(
                                {
                                    "total_predictions": total_predictions,
                                    "prediction_counts": dict(prediction_counts),
                                    "current_prediction": dict(current_prediction),
                                    "tilt_metrics": dict(current_tilt_metrics or {}),
                                    "rule_prediction": current_rule_prediction,
                                    "model_debug": dict(current_model_debug),
                                    "active_model": active_model,
                                    "history": list(prediction_history),
                                    "bad_posture_seconds": float(bad_posture_seconds),
                                    "alert_message": alert_message,
                                }
                            )

                    # Keep buffer manageable (sliding window)
                    if len(raw_buffer) > window_size * 3:
                        raw_buffer = raw_buffer[-window_size * 2 :]

                if bad_posture_since is not None and current_prediction:
                    primary_live_pred = list(current_prediction.values())[0]
                    if primary_live_pred != "Upright":
                        bad_posture_seconds = now_ts - bad_posture_since

                # Render dashboard on every reading for responsive feel
                render_dashboard(
                    prediction_history=prediction_history,
                    current_prediction=current_prediction,
                    current_reading=current_reading,
                    model_accuracies=model_accuracies,
                    total_predictions=total_predictions,
                    prediction_counts=prediction_counts,
                    active_model=active_model,
                    window_size=window_size,
                    buffer_fill=min(len(raw_buffer), window_size),
                    start_time=start_time,
                    tilt_metrics=current_tilt_metrics,
                    rule_prediction=current_rule_prediction,
                    model_debug=current_model_debug,
                    bad_posture_seconds=bad_posture_seconds,
                    alert_message=alert_message,
                )

            except UnicodeDecodeError:
                continue

    except KeyboardInterrupt:
        print(f"\n\n{CYAN}🛑 Stopping real-time prediction...{RESET}")
    finally:
        if dashboard_state is not None:
            dashboard_state.update(
                {
                    "connected": False,
                    "alert_message": "Sensor stream stopped.",
                }
            )

        if sock is not None:
            sock.close()
            print(f"{POSTURE_COLOR['Upright']}✔ UDP socket closed.{RESET}\n")

        # ── Final Summary ──
        if total_predictions > 0:
            print(f"{BOLD}{CYAN}{'═' * 64}{RESET}")
            print(f"{BOLD}{CYAN}  SESSION SUMMARY{RESET}")
            print(f"{BOLD}{CYAN}{'═' * 64}{RESET}")
            elapsed = time.time() - start_time
            print(f"  Duration:          {time.strftime('%H:%M:%S', time.gmtime(elapsed))}")
            print(f"  Total predictions: {total_predictions}")
            print(f"\n  Posture Breakdown:")
            for label in ["Upright", "Slouched", "Asymmetric Leaning"]:
                count = prediction_counts.get(label, 0)
                pct = (count / total_predictions) * 100
                emoji = POSTURE_EMOJI.get(label, "•")
                color = POSTURE_COLOR.get(label, WHITE)
                print(f"    {emoji} {color}{label:<22}{RESET} {count:>5}  ({pct:.1f}%)")
            print(f"{BOLD}{CYAN}{'═' * 64}{RESET}\n")


def main():
    args = parse_args()
    wait_for_udp = not args.no_wait_udp

    # Enable ANSI colors on Windows
    if os.name == "nt":
        os.system("")

    clear_screen()
    print(f"{BOLD}{CYAN}")
    print("  ╔══════════════════════════════════════════════════════════════════╗")
    print("  ║          🦴  SPINE-SAVER  ML  PIPELINE  INITIALIZER            ║")
    print("  ╚══════════════════════════════════════════════════════════════════╝")
    print(f"{RESET}")

    cache_path = Path(args.model_cache_path)
    if not cache_path.is_absolute():
        cache_path = Path(__file__).resolve().parent / cache_path

    dashboard_state = LiveDashboardState(project_root=Path(__file__).resolve().parent)
    dashboard_api_server: Optional[HTTPServer] = None
    dashboard_api_thread: Optional[threading.Thread] = None

    # ── Step 2: Train models on existing datasets ──
    models: Optional[Dict[str, Pipeline]] = None
    model_accuracies: Dict[str, float] = {}
    X_test: Optional[pd.DataFrame] = None
    y_test: Optional[pd.Series] = None

    if args.quick_start:
        cached = load_model_cache(cache_path)
        if cached is not None:
            models, model_accuracies, saved_at = cached
            print(f"\n{BOLD}━━━ Phase 1: Quick Start (Cached Models) ━━━{RESET}")
            print(f"  {DIM}Loaded cached models from: {cache_path}{RESET}")
            print(f"  {DIM}Cache timestamp: {saved_at}{RESET}")
        else:
            print(f"\n{BOLD}━━━ Phase 1: Quick Start (Cache Miss) ━━━{RESET}")
            print(f"  {DIM}No usable cache at {cache_path}. Training fresh models...{RESET}")

    if models is None:
        print(f"\n{BOLD}━━━ Phase 1: Training Models on Historical Data ━━━{RESET}")
        models, model_accuracies, X_test, y_test = train_offline_models(
            window_size=50, step_size=25
        )
        try:
            save_model_cache(cache_path, models, model_accuracies)
            print(f"  {DIM}Saved model cache to: {cache_path}{RESET}")
        except Exception as e:
            print(f"  {DIM}Could not save model cache: {e}{RESET}")

    # ── Step 3: Show offline test results ──
    print(f"\n{BOLD}━━━ Phase 2: Offline Model Evaluation ━━━{RESET}")
    if X_test is not None and y_test is not None:
        for name, model in models.items():
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            print(f"\n  {BOLD}{name}{RESET} — Accuracy: {POSTURE_COLOR['Upright']}{acc:.4f}{RESET}")
            report = classification_report(y_test, y_pred, digits=4)
            for line in report.strip().split("\n"):
                print(f"    {line}")
    else:
        print(f"  {DIM}Using cached model accuracies:{RESET}")
        for name, acc in model_accuracies.items():
            print(f"    {name}: {acc:.4f}")

    # ── Step 4: Start real-time predictions ──
    print(f"\n{BOLD}━━━ Phase 3: Real-Time UDP Prediction ━━━{RESET}")
    print(
        f"  {DIM}Bind: {args.udp_bind_host}:{args.udp_port}  │  Window: {args.window_size}  │  Step: {args.step_size}{RESET}"
    )
    print(
        f"  {DIM}Predict every ≥ {args.prediction_interval_seconds:.1f}s  │  Change delay: {args.posture_change_delay_seconds:.1f}s{RESET}"
    )
    if args.skip_calibration:
        print(f"  {DIM}Calibration: skipped{RESET}")
    else:
        print(f"  {DIM}Calibration: {args.calibration_seconds:.1f}s personalized upright baseline{RESET}")
    print(
        f"  {DIM}Tilt thresholds: slouch={args.slouch_threshold_deg:.1f}°, lean={args.lean_threshold_deg:.1f}°{RESET}"
    )
    print(
        f"  {DIM}Bad posture alert: {args.bad_posture_alert_seconds:.1f}s  │  Alert cooldown: {args.alert_cooldown_seconds:.1f}s{RESET}"
    )

    if args.disable_dashboard_api:
        print(f"  {DIM}Dashboard API: disabled{RESET}")
    else:
        try:
            dashboard_api_server, dashboard_api_thread = start_dashboard_api_server(
                host=args.dashboard_host,
                port=args.dashboard_port,
                state=dashboard_state,
                hardware_socket=None,
            )
            dashboard_state.update(
                {
                    "model_accuracies": dict(model_accuracies),
                    "active_model": args.model,
                    "is_running": True,
                    "api_url": f"http://{args.dashboard_host}:{args.dashboard_port}/api/status",
                }
            )
            print(
                f"  {DIM}Dashboard API: http://{args.dashboard_host}:{args.dashboard_port}/api/status{RESET}"
            )
        except OSError as e:
            print(
                f"  {POSTURE_COLOR['Slouched']}Dashboard API failed to start on {args.dashboard_host}:{args.dashboard_port} ({e}).{RESET}"
            )

    if args.auto_start:
        print(f"\n  {DIM}Auto-start enabled. Starting live prediction immediately...{RESET}")
    else:
        input(f"\n  {MAGENTA}Press ENTER to start live prediction...{RESET}")

    try:
        run_realtime_prediction(
            bind_host=args.udp_bind_host,
            udp_port=args.udp_port,
            models=models,
            model_accuracies=model_accuracies,
            window_size=args.window_size,
            step_size=args.step_size,
            active_model=args.model,
            history_size=args.history_size,
            wait_for_udp=wait_for_udp,
            retry_seconds=args.udp_retry_seconds,
            prediction_interval_seconds=args.prediction_interval_seconds,
            posture_change_delay_seconds=args.posture_change_delay_seconds,
            smoothing_size=args.smoothing_size,
            calibration_seconds=args.calibration_seconds,
            skip_calibration=args.skip_calibration,
            lean_threshold_deg=args.lean_threshold_deg,
            slouch_threshold_deg=args.slouch_threshold_deg,
            bad_posture_alert_seconds=args.bad_posture_alert_seconds,
            alert_cooldown_seconds=args.alert_cooldown_seconds,
            dashboard_state=dashboard_state,
        )
    finally:
        if dashboard_api_server is not None:
            dashboard_api_server.shutdown()
            dashboard_api_server.server_close()
        if dashboard_api_thread is not None and dashboard_api_thread.is_alive():
            dashboard_api_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
