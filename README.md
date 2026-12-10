# Spine-Saver

Spine-Saver is a posture-monitoring system that combines an ESP8266 sensor node, a Python real-time posture engine, and a React dashboard for live monitoring and alerts.

## Why I built this

I built Spine-Saver to make poor posture easier to notice while it is happening. It turns live sensor readings into posture predictions and dashboard alerts so users can respond in the moment.

## Features

- Receives live sensor readings over UDP and classifies posture as Upright, Slouched, or Asymmetric Leaning.
- Shows connection status, current posture, session time, reading counts, posture breakdown, pitch and roll, and recent predictions.
- Tracks sustained poor posture and can show a browser alert with sound and optional hardware vibration or buzzer feedback.
- Provides controls to pause or resume tracking, reset a session, calibrate, and generate a session report.
- Includes light and dark dashboard themes.

## ML Approach

The pipeline trains two scaled classifiers: an RBF-kernel SVM and a distance-weighted KNN model with 7 neighbors. It extracts the mean and population variance of each accelerometer and gyroscope axis over rolling windows, giving 12 features from the six sensor channels.

With the default label mode, training derives posture labels from accelerometer tilt: pitch above 20° is Slouched, absolute roll above 15° is Asymmetric Leaning (this rule takes precedence), and otherwise the label is Upright. At runtime, predictions are combined with a calibrated, baseline-relative pitch and roll rule, then smoothed over recent predictions.

<!-- TODO: Document the exact training inputs and configuration for a particular model run; the code does not pin one fixed training set. -->

## Tech Stack

Python, scikit-learn, pandas, NumPy, React, Vite, and JavaScript; ESP8266 and MPU6050 hardware.

<!-- Project images -->

| System Overview | Hardware / Wiring |
|---:|:---|
| ![System diagram](SYS_TRANSPERENT.png) | ![Hardware diagram](hardware.png) |

**Dashboard screenshot:** _Add screenshot here._


## What Is Included

- `Spine-Saver-ML/` contains the Python posture pipeline, the real-time UDP listener, and the ESP8266 firmware sketch.
- `Dashboard/` contains the local React + Vite dashboard used to monitor posture, control alerts, and inspect session data.
- `start_all.ps1` and `start_all.cmd` launch both apps together from a single command.

## High-Level Flow

1. The ESP8266 reads the MPU6050 and broadcasts posture readings over UDP.
2. `Spine-Saver-ML/spine_saver_realtime.py` receives the stream, classifies posture, and exposes a local HTTP API.
3. `Dashboard/` polls that API and renders the live session, posture summary, and alert controls.

## Quick Start

From the repository root, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\start_all.ps1
```

This starts:

- the Python posture monitor in `Spine-Saver-ML/`
- the Vite dashboard in `Dashboard/`

Default endpoints:

- Dashboard UI: `http://localhost:5173`
- Local posture API: `http://127.0.0.1:8765/api/status`

## Prerequisites

- Windows and PowerShell
- Python in `.venv` at the repo root, or `python` on `PATH`
- Node.js and npm to run the dashboard
- ESP8266 and MPU6050 hardware for the live sensor stream

## Folder Guide

- [Spine-Saver-ML/README.md](Spine-Saver-ML/README.md) covers the Python runtime, data folders, and firmware sketch.
- [Dashboard/README.md](Dashboard/README.md) covers the Vite app and its API connection.
- [Dashboard/hardware.md](Dashboard/hardware.md) has the ESP8266 wiring and firmware notes.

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

- If `start_all.ps1` cannot find Python, check that `.venv` exists or install Python system-wide.
- If the dashboard does not open, make sure `npm install` completed inside `Dashboard/`.
- If the UI has no data, check the ESP8266 Wi-Fi settings and confirm UDP packets reach the machine running Python.