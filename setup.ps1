$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3 -m venv .venv
} else {
    python -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed." }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
& .\.venv\Scripts\python.exe -c "import cv2, tkinter; from PIL import ImageTk; assert hasattr(cv2, 'face'); print('FaceTrack AI dependencies OK')"
if ($LASTEXITCODE -ne 0) { throw "Dependency check failed." }
Write-Host "Setup complete. Run: powershell -ExecutionPolicy Bypass -File .\start.ps1"
