param([string]$Action = "all")
$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"
python "$PSScriptRoot\run.py" $Action
exit $LASTEXITCODE
