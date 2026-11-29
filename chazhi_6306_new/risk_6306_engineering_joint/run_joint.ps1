param(
    [ValidateSet('run','audit','report','check')][string]$Action = 'run',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [ValidateSet('reuse','refit')][string]$Policy = 'reuse',
    [string]$Python = 'python',
    [string]$Baseline = '',
    [string]$SourceRun = '',
    [string]$Structure = '',
    [string]$Reports = '',
    [string]$Output = '',
    [switch]$SkipTests,
    [switch]$ClearLock
)
$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $PSScriptRoot
Push-Location $Project
try {
    & $Python -u -m risk_6306_engineering_joint.preflight
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed. Activate the existing env2.' }
    if (-not $SkipTests) {
        & $Python -u -m unittest risk_6306_engineering_joint.test_joint -v
        if ($LASTEXITCODE -ne 0) { throw 'Synthetic validation failed; no real training started.' }
    }
    if ($Action -ne 'check') {
        $RunArgs = @('-u','-m','risk_6306_engineering_joint.run',$Action,'--project',$Project,'--device',$Device,'--policy',$Policy)
        if ($Baseline) { $RunArgs += @('--baseline',$Baseline) }
        if ($SourceRun) { $RunArgs += @('--source-run',$SourceRun) }
        if ($Structure) { $RunArgs += @('--structure',$Structure) }
        if ($Reports) { $RunArgs += @('--reports',$Reports) }
        if ($Output) { $RunArgs += @('--output',$Output) }
        if ($ClearLock) { $RunArgs += '--clear-lock' }
        & $Python @RunArgs
        if ($LASTEXITCODE -ne 0) { throw 'Experiment stopped. Retain the output/checkpoints and read the first error above.' }
    }
} finally {
    Pop-Location
}
