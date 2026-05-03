$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root "runs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Start-Process -WindowStyle Hidden -WorkingDirectory $Root -FilePath "$Root\.venv\Scripts\python.exe" -ArgumentList "-m", "uvicorn", "app.main:app", "--reload", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8001" -RedirectStandardOutput (Join-Path $LogDir "backend-stdout.log") -RedirectStandardError (Join-Path $LogDir "backend-stderr.log")

Start-Process -WindowStyle Hidden -WorkingDirectory "$Root\frontend" -FilePath "npm.cmd" -ArgumentList "run", "dev" -RedirectStandardOutput (Join-Path $LogDir "frontend-stdout.log") -RedirectStandardError (Join-Path $LogDir "frontend-stderr.log")

Write-Host "Backend:  http://127.0.0.1:8001"
Write-Host "Frontend: http://127.0.0.1:5173"
Write-Host "Logs:     $LogDir"
