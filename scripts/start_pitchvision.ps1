$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment Python not found at $PythonExe"
}

$env:YOLO_CONFIG_DIR = Join-Path $Root ".ultralytics"
$DbPath = Join-Path $Root "outputs\app_workspace\pitchvision.db"

if (-not (Test-Path $DbPath)) {
    Write-Host "Seeding 5 demo PnLCalib matches into $DbPath..." -ForegroundColor Cyan
    & $PythonExe (Join-Path $Root "scripts\seed_demo_jobs.py")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to seed demo jobs (exit code $LASTEXITCODE)."
    }
}

Write-Host ""
Write-Host "PitchVision AI" -ForegroundColor Green
Write-Host "  Backend API : http://127.0.0.1:8000"
Write-Host "  Frontend UI : http://127.0.0.1:5173"
Write-Host "  Press Ctrl+C to stop both servers." -ForegroundColor DarkGray
Write-Host ""

$BackendProc = Start-Process -FilePath $PythonExe `
    -ArgumentList "scripts\run_api.py", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root `
    -PassThru `
    -NoNewWindow

try {
    Push-Location (Join-Path $Root "frontend")
    npm run dev -- --host 127.0.0.1 --port 5173
} finally {
    Pop-Location -ErrorAction SilentlyContinue
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Write-Host "Stopping FastAPI backend (PID $($BackendProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
