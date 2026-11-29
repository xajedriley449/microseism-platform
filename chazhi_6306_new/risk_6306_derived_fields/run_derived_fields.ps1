param(
    [ValidateSet('full','quick','pilot')][string]$Profile = 'full',
    [ValidateSet('run','audit','train','report','status')][string]$Action = 'run',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [ValidateSet('voxel','block2','block4','day')][string]$AuxScope = 'voxel',
    [string]$Python = 'python',
    [int]$BatchSize = 8,
    [int]$Epochs = 15,
    [int]$Threads = 4,
    [string]$Output = '',
    [string]$SourceRun = '',
    [string]$Reports = '',
    [string]$PreviousBase = '',
    [switch]$SkipTests,
    [switch]$ClearLock,
    [switch]$NoFigures,
    [switch]$NoCombinations,
    [switch]$Synthetic
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    if ($Action -ne 'status') {
        & $Python -m risk_6306_derived_fields.preflight --device $Device
        if ($LASTEXITCODE -ne 0) { throw 'Preflight failed. Activate env2; inspect the message above.' }
        if (-not $SkipTests) {
            & $Python -m unittest risk_6306_derived_fields._base.test_core risk_6306_derived_fields.test_core -v
            if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed; no real experiment started.' }
        }
    }
    $runArgs = @('-m','risk_6306_derived_fields.run',$Action,'--profile',$Profile,'--aux-scope',$AuxScope,
        '--device',$Device,'--epochs',"$Epochs",'--batch-size',"$BatchSize",'--threads',"$Threads",'--project',$projectRoot)
    if ($Output) { $runArgs += @('--output',$Output) }
    if ($SourceRun) { $runArgs += @('--source-run',$SourceRun) }
    if ($Reports) { $runArgs += @('--reports',$Reports) }
    if ($PreviousBase) { $runArgs += @('--previous-base',$PreviousBase) }
    if ($ClearLock) { $runArgs += '--clear-lock' }
    if ($NoFigures) { $runArgs += '--no-figures' }
    if ($NoCombinations) { $runArgs += '--no-combinations' }
    if ($Synthetic) { $runArgs += '--synthetic' }
    & $Python @runArgs
    if ($LASTEXITCODE -ne 0) { throw 'Experiment stopped. Read traceback / FAILED.json; preparation failures have a separate diagnostic ZIP. Fix cause and rerun the SAME command. Never remove protocol.json.' }
} finally {
    Pop-Location
}
