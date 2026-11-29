param(
    [string]$Baseline = '',
    [string]$Output = '',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    python -m unittest discover -s risk_6306_temporal_diagnostics -p test_diagnostics.py
    if ($LASTEXITCODE -ne 0) { throw 'Temporal diagnostic tests failed' }
    $diagArgs = @('risk_6306_temporal_diagnostics/diagnose.py','--device',$Device)
    if ($Baseline) { $diagArgs += @('--baseline',$Baseline) }
    if ($Output) { $diagArgs += @('--output',$Output) }
    python @diagArgs
    if ($LASTEXITCODE -ne 0) { throw 'Diagnosis stopped. Preserve logs and source experiment; do not bypass reproduction checks.' }
} finally { Pop-Location }
