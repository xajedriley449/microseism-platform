param(
    [ValidateSet('run','audit','check')][string]$Action = 'run',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [string]$Python = 'python',
    [string]$Project = '',
    [string]$Output = '',
    [switch]$ClearLock
)
$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($Project)) { $Project = Split-Path -Parent $PSScriptRoot }
$Project = [System.IO.Path]::GetFullPath($Project)
$moduleParent = Split-Path -Parent $PSScriptRoot
Push-Location $moduleParent
try {
    if ($Action -ne 'check') {
        & $Python -m risk_6306_intraday.run check
        if ($LASTEXITCODE -ne 0) { throw 'Synthetic checks failed. No real training was started.' }
    }
    $runArgs = @('-m','risk_6306_intraday.run',$Action,'--project',$Project,'--device',$Device)
    if (-not [string]::IsNullOrWhiteSpace($Output)) { $runArgs += @('--output',$Output) }
    if ($ClearLock) { $runArgs += '--clear-lock' }
    & $Python @runArgs
    if ($LASTEXITCODE -ne 0) { throw 'Run failed. Read the error / FAILED.json; rerun the same command after fixing it.' }
} finally { Pop-Location }
