$ErrorActionPreference = "Stop"
$InputTaskRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $InputTaskRoot
try {
    python -m unittest test_core test_engineering -v
    if ($LASTEXITCODE -ne 0) { throw "Input data logic tests failed." }
    python run.py @args
    if ($LASTEXITCODE -ne 0) { throw "Input data build failed." }
    if (-not ($args -contains "--out")) {
        python verify_output.py
        if ($LASTEXITCODE -ne 0) { throw "Saved output verification failed." }
    }
    Write-Host "Done. Open input/output/sixviews.html"
} finally { Pop-Location }
