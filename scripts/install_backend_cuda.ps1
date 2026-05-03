$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (!(Test-Path "$Root\.venv\Scripts\python.exe")) {
    python -m venv .venv
}

& "$Root\.venv\Scripts\python.exe" -m pip install -r backend\requirements-cuda-cu128.txt
& "$Root\.venv\Scripts\python.exe" -m pip check
& "$Root\.venv\Scripts\python.exe" -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA')"
