# Spine-Saver

Spine-Saver is a posture-monitoring system that combines an ESP8266 sensor node, a Python real-time posture engine, and a React dashboard for live monitoring and alerts.

<!-- Project images -->

| System Overview | Hardware / Wiring |
|---:|:---|
| ![System diagram](SYS_TRANSPERENT.png) | ![Hardware diagram](hardware.png) |


## What Is Included

- `Spine-Saver-ML/` contains the Python posture pipeline, the real-time UDP listener, and the ESP8266 firmware sketch.
- `Dashboard/` contains the local React + Vite dashboard used to monitor posture, control alerts, and inspect session data.
- `start_all.ps1` and `start_all.cmd` launch both apps together from a single command.

## High-Level Flow

1. The ESP8266 reads the MPU6050 and broadcasts posture readings over UDP.
2. `Spine-Saver-ML/spine_saver_realtime.py` receives the stream, classifies posture, and exposes a local HTTP API.
3. `Dashboard/` polls that API and renders the live session, posture summary, and alert controls.

## Quick Start

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\start_all.ps1
```

This script starts:

- the Python posture monitor from `Spine-Saver-ML/`
- the Vite dashboard from `Dashboard/`

Default endpoints:

- Dashboard UI: `http://localhost:5173`
- Local posture API: `http://127.0.0.1:8765/api/status`

## Prerequisites

- Windows with PowerShell
- Python environment in `.venv` at the repo root, or `python` on `PATH`
- Node.js and npm for the dashboard
- ESP8266 + MPU6050 hardware if you want the live sensor stream

## Folder Guide

- [Spine-Saver-ML/README.md](Spine-Saver-ML/README.md) explains the Python runtime, data folders, and firmware sketch.
- [Dashboard/README.md](Dashboard/README.md) explains the Vite app and its API connection.
- [Dashboard/hardware.md](Dashboard/hardware.md) contains the ESP8266 wiring and firmware notes.

## Running Each Part Manually

Run the Python posture engine from `Spine-Saver-ML/`:

```powershell
python spine_saver_realtime.py --udp-bind-host 0.0.0.0 --udp-port 5005 --quick-start --auto-start
```

Run the dashboard from `Dashboard/`:

```powershell
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```

## Project Layout

- `Spine-Saver-ML/spine_saver_realtime.py` starts the live posture monitor and local API.
- `Spine-Saver-ML/spine_saver_posture_ml.py` contains the classification workflow and supporting logic.
- `Spine-Saver-ML/spine_saver_esp8266.ino` is the firmware sketch for the ESP8266 device.
- `Dashboard/src/App.jsx` renders the live dashboard and alert controls.
- `Dashboard/src/BadPostureAlert.jsx` provides the browser-side warning popup and hardware-triggered alert behavior.

## Troubleshooting

- If `start_all.ps1` cannot find Python, confirm `.venv` exists or install Python system-wide.
- If the dashboard does not open, verify that `npm install` completed successfully inside `Dashboard/`.
- If no data appears in the UI, check the ESP8266 Wi-Fi settings and make sure UDP packets are reaching the machine running the Python process.

## Notes

If you rename or move folders again, update `start_all.ps1` so it can still resolve the Python app and dashboard automatically.