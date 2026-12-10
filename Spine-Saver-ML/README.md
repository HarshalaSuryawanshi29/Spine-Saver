# Spine-Saver ML

This folder contains the Python runtime and device-side code for Spine-Saver.

## Purpose

The Python code receives UDP posture readings, applies the posture logic, tracks session state, and exposes the local dashboard API that the browser UI uses.

## Main Files

- `spine_saver_realtime.py` is the real-time entry point for live posture monitoring.
- `spine_saver_posture_ml.py` contains the posture classification workflow and training/inference support.
- `spine_saver_esp8266.ino` is the firmware sketch for the ESP8266 + MPU6050 node.

## Run the Live Monitor

From this folder:

```powershell
python spine_saver_realtime.py --udp-bind-host 0.0.0.0 --udp-port 5005 --quick-start --auto-start
```

Common options:

- `--udp-bind-host` sets the host used for incoming sensor packets.
- `--udp-port` sets the sensor UDP port.
- `--dashboard-host` changes the local API host.
- `--dashboard-port` changes the local API port.
- `--disable-dashboard-api` disables the browser-facing HTTP API.
- `--quick-start` starts with fast defaults for local testing.
- `--auto-start` begins monitoring immediately.

## What the Runtime Does

The live process typically:

1. Listens for UDP packets from the ESP8266.
2. Parses raw accelerometer and gyro values.
3. Calculates pitch and roll.
4. Classifies posture and updates session counters.
5. Serves the current state to the dashboard.

## Data Folders

- `data/raw/` stores source datasets and captured raw input.
- `data/processed/` stores generated outputs.
- `data/processed/plots/` stores visualizations.
- `data/processed/reports/` stores session reports.

## Hardware Setup

The ESP8266 sketch in `spine_saver_esp8266.ino` uses an MPU6050 and broadcasts posture samples over UDP. See [../Dashboard/hardware.md](../Dashboard/hardware.md) for the wiring details and hardware behavior.

## Working With Models

The repository includes both raw and processed data so you can experiment with the posture classifier without having to rebuild the data pipeline from scratch.

## Troubleshooting

- If no packets arrive, confirm the ESP8266 Wi-Fi credentials and the UDP port.
- If the dashboard stays offline, verify that `spine_saver_realtime.py` is running and that its API port matches the dashboard configuration.
- If Python cannot start, confirm the correct environment is active or install the dependencies into `.venv`.