param(
    [ValidateSet('full','quick','pilot')][string]$Profile = 'full',
    [ValidateSet('run','audit','train','report')][string]$Action = 'run',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [string]$Python = 'python',
    [int]$BatchSize = 8,
    [int]$Epochs = 15,
    [int]$Threads = 4,
    [string]$Output = '',
    [string]$SourceRun = '',
    [string]$Reports = '',
    [switch]$SkipTests,
    [switch]$ClearLock,
    [switch]$NoFigures
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    & $Python -m risk_6306_derived_grade.preflight --device $Device
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed. See the message above.' }
    if (-not $SkipTests) {
        & $Python -m unittest risk_6306_derived_grade._base.test_core risk_6306_derived_grade.test_core -v
        if ($LASTEXITCODE -ne 0) { throw 'Tests failed; no real experiment started.' }
    }
    $runArgs = @('-m','risk_6306_derived_grade.run',$Action,'--profile',$Profile,'--device',$Device,
                 '--epochs',"$Epochs",'--batch-size',"$BatchSize",'--threads',"$Threads",'--project',$projectRoot)
    if ($Output) { $runArgs += @('--output',$Output) }
    if ($SourceRun) { $runArgs += @('--source-run',$SourceRun) }
    if ($Reports) { $runArgs += @('--reports',$Reports) }
    if ($ClearLock) { $runArgs += '--clear-lock' }
    if ($NoFigures) { $runArgs += '--no-figures' }
    & $Python @runArgs
    if ($LASTEXITCODE -ne 0) { throw 'Experiment stopped. See traceback above. Preparation errors: *_preparation_failure_*.zip at the printed path. Training/report errors: FAILED.json in the output directory. Fix the cause, then rerun.' }
} finally {
    Pop-Location
}
