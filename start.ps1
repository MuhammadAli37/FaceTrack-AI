$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    throw "Run setup.ps1 first."
}
& .\.venv\Scripts\python.exe app.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
