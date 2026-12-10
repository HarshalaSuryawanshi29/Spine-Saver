param(
    [int]$UdpPort = 5005,
    [int]$DashboardPort = 5173,
    [switch]$DryRun
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Find virtualenv directory (.venv) if present, otherwise fall back to system python
$venvDir = $null
$possibleVenv = Join-Path $root ".venv"
if (Test-Path $possibleVenv) {
    $venvDir = Get-Item $possibleVenv
} else {
    $venvDir = Get-ChildItem -Path $root -Recurse -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -eq ".venv" } | Select-Object -First 1
}

if ($venvDir) {
    $pythonExe = Join-Path $venvDir.FullName "Scripts\python.exe"
} else {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        $pythonExe = $pythonCmd.Path
    } else {
        $pythonExe = $null
    }
}

# Find Spine-Saver Python folder by locating spine_saver_realtime.py, fallback to common folder name
$spineFolder = Get-ChildItem -Path $root -Recurse -Directory -ErrorAction SilentlyContinue | Where-Object { Test-Path (Join-Path $_.FullName "spine_saver_realtime.py") } | Select-Object -First 1
if ($spineFolder) { $spineDir = $spineFolder.FullName } else { $spineDir = Join-Path $root "Spine-Saver" }

# Find Dashboard folder by locating a package.json + vite.config.js, fallback to common name
$dashboardFolder = Get-ChildItem -Path $root -Recurse -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName "package.json") } |
    Where-Object { Test-Path (Join-Path $_.FullName "vite.config.js") } |
    Select-Object -First 1
if ($dashboardFolder) { $dashboardDir = $dashboardFolder.FullName } else { $dashboardDir = Join-Path $root "Dashboard" }

if (-not $pythonExe) {
    Write-Error "Python interpreter not found (no .venv and no 'python' on PATH)."
    exit 1
}
if (-not (Test-Path $spineDir)) {
    Write-Error "Spine-Saver folder not found at $spineDir"
    exit 1
}
if (-not (Test-Path $dashboardDir)) {
    Write-Error "Dashboard folder not found at $dashboardDir"
    exit 1
}

$pythonCommand = "Set-Location '$spineDir'; & '$pythonExe' spine_saver_realtime.py --udp-bind-host 0.0.0.0 --udp-port $UdpPort --quick-start --auto-start"
$dashboardCommand = "Set-Location '$dashboardDir'; npm run dev -- --host 0.0.0.0 --port $DashboardPort"

if ($DryRun) {
    Write-Host "Python command: $pythonCommand"
    Write-Host "Dashboard command: $dashboardCommand"
    exit 0
}

Start-Process powershell -ArgumentList "-NoExit", "-Command", $pythonCommand
Start-Process powershell -ArgumentList "-NoExit", "-Command", $dashboardCommand

Write-Host "Spine-Saver started."
Write-Host "Dashboard URL: http://localhost:$DashboardPort"
Write-Host "Sensor API URL: http://127.0.0.1:8765/api/status"