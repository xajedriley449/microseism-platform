param(
    [ValidateSet('run','audit')][string]$Action = 'run',
    [string]$Previous = 'output_6306_mining_v1/session_20261031_224956_978069',
    [string]$Output = '',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    python -m unittest discover -s risk_6306_geometry_control -p test_control.py
    if ($LASTEXITCODE -ne 0) { throw 'Control tests failed' }
    $controlArgs = @('risk_6306_geometry_control/run_control.py', $Action, '--previous', $Previous, '--device', $Device)
    if ($Output) { $controlArgs += @('--output', $Output) }
    python @controlArgs
    if ($LASTEXITCODE -ne 0) { throw 'Control experiment failed. Keep logs and partial output; do not delete previous results.' }
} finally { Pop-Location }
