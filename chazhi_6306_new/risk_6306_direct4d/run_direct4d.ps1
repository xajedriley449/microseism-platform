param(
    [ValidateSet('check','audit','run','report')][string]$Action = 'run',
    [string]$Python = 'python',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [ValidateSet('engineering','micro')][string]$Inputs = 'engineering',
    [ValidateSet('reuse','refit')][string]$Policy = 'reuse',
    [string]$Output = '',
    [string]$Joint = '',
    [string]$Baseline = '',
    [string]$SourceRun = '',
    [string]$Reports = '',
    [switch]$SkipTests,
    [switch]$ClearLock
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    if (-not $SkipTests -or $Action -eq 'check') {
        & $Python -u -m risk_6306_direct4d.run check
        if ($LASTEXITCODE -ne 0) { throw 'Dependency or synthetic checks failed. No real training started.' }
    }
    if ($Action -ne 'check') {
        $runArgs = @('-u','-m','risk_6306_direct4d.run',$Action,'--project',$projectRoot,
                     '--device',$Device,'--inputs',$Inputs,'--policy',$Policy)
        if ($Output) { $runArgs += @('--output',$Output) }
        if ($Joint) { $runArgs += @('--joint',$Joint) }
        if ($Baseline) { $runArgs += @('--baseline',$Baseline) }
        if ($SourceRun) { $runArgs += @('--source-run',$SourceRun) }
        if ($Reports) { $runArgs += @('--reports',$Reports) }
        if ($ClearLock) { $runArgs += '--clear-lock' }
        & $Python @runArgs
        if ($LASTEXITCODE -ne 0) { throw 'Direct4D stopped. Keep the output folder; inspect the error and rerun the same command to resume.' }
    }
} finally {
    Pop-Location
}
