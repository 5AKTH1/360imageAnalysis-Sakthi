# MUMMAS 360 AI Studio - PowerShell Launcher
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host " Starting MUMMAS 360 AI & Traffic Analytics Web Studio" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan

$CurrentDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $CurrentDir "..")
$VenvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Warning "Virtual environment python not found at $VenvPy, using system python."
    $VenvPy = "python"
}

Write-Host "[INFO] Opening http://127.0.0.1:8000 in your browser..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8000"

Set-Location $CurrentDir
& $VenvPy -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
