param(
    [ValidateSet('audit','run')][string]$Action = 'audit',
    [string]$Output = '',
    [string]$Rotated = 'data/6306_xyzet_rotated.csv',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    python -m unittest discover -s risk_6306_rotated -p test_rotated.py
    if ($LASTEXITCODE -ne 0) { throw 'Rotated-coordinate tests failed' }
    $rotatedArgs = @('risk_6306_rotated/run_rotated.py', $Action, '--rotated', $Rotated, '--device', $Device)
    if ($Output) { $rotatedArgs += @('--output', $Output) }
    python @rotatedArgs
    if ($LASTEXITCODE -ne 0) { throw 'Stopped: inspect the exception; keep original inputs and existing outputs unchanged.' }
} finally { Pop-Location }
