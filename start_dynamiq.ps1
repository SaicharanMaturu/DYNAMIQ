# Convenience launcher for DYNAMIQ Backend (FastAPI :8000) and Frontend (Next.js :3000)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting DYNAMIQ Backend on http://localhost:8000 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\backend'; .\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000 --reload"

Write-Host "Starting DYNAMIQ Frontend on http://localhost:3000 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\frontend'; npm run dev"
