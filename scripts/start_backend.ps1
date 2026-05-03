$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force -Path "$Root\runs" | Out-Null
& "$Root\.venv\Scripts\python.exe" -m uvicorn app.main:app --reload --app-dir backend --host 127.0.0.1 --port 8001
