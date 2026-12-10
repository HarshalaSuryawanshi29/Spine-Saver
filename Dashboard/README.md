# Spine-Saver Dashboard

This folder contains the local React + Vite dashboard for Spine-Saver.

## Purpose

The dashboard polls the Python API from `Spine-Saver-ML/spine_saver_realtime.py`, renders the live posture state, and provides browser-side controls for alert behavior and session monitoring.

## Main UI Features

- Live connection state and session timer
- Posture classification summary and recent checks
- Threshold control for bad posture alerts
- Haptic and buzzer test controls
- Browser toast notifications and alert popups

## Running the App

From this folder:

```powershell
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```

Build and preview:

```powershell
npm run build
npm run preview
```

## Configuration

The app reads the posture API URL from `VITE_SENSOR_API` when it is defined. If that variable is not set, it falls back to `http://127.0.0.1:8765/api/status`.

## Important Source Files

- `src/App.jsx` handles the dashboard layout, live fetch loop, and control actions.
- `src/BadPostureAlert.jsx` shows the posture warning popup and can trigger hardware feedback.
- `src/main.jsx` mounts the application.
- `src/index.css` and `src/App.css` define the dashboard styling.

## Development Notes

- The project uses Vite for fast development reloads.
- ESLint is configured in `eslint.config.js`.
- `sonner` is used for toast notifications.
- The UI assumes the Python API is running locally and reachable from the browser.

## Troubleshooting

- If the dashboard opens but shows no data, check that the Python process is running and that the API URL is correct.
- If hardware test actions do nothing, confirm that the backend API supports the `/api/hardware-alert` endpoint.
- If npm scripts fail, rerun `npm install` to restore dependencies.
