param(
    [ValidateSet('run','audit')][string]$Action = 'run',
    [string]$Output = '',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    python -m unittest discover -s risk_6306_views -p test_views.py
    if ($LASTEXITCODE -ne 0) { throw 'View tests failed' }
    $viewArgs = @('risk_6306_views/run_views.py', $Action, '--device', $Device)
    if ($Output) { $viewArgs += @('--output', $Output) }
    python @viewArgs
    if ($LASTEXITCODE -ne 0) { throw 'Experiment stopped. Keep logs and existing results; do not bypass source validation.' }
} finally { Pop-Location }
