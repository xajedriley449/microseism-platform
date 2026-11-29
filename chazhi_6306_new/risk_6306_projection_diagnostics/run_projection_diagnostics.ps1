param(
    [ValidateSet('diagnose','retrain','all')][string]$Action='diagnose',
    [string]$Baseline='',
    [string]$Output='',
    [ValidateSet('cpu','cuda')][string]$Device='cuda',
    [int]$BatchSize=4,
    [int]$GradientDays=128,
    [int]$Epochs=45,
    [int]$TrainBatch=16,
    [string]$Python='python'
)
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    & $Python -m risk_6306_projection_diagnostics.test_diagnostics
    if($LASTEXITCODE -ne 0){throw 'Diagnostic invariant tests failed; real experiment has not started.'}
    $RunArgs=@('-u','-m','risk_6306_projection_diagnostics.run',$Action,'--device',$Device,
        '--batch-size',"$BatchSize",'--gradient-days',"$GradientDays",'--epochs',"$Epochs",'--train-batch',"$TrainBatch")
    if($Baseline){$RunArgs+=@('--baseline',$Baseline)}
    if($Output){$RunArgs+=@('--output',$Output)}
    & $Python @RunArgs
    if($LASTEXITCODE -ne 0){throw "Diagnostic process failed (exit $LASTEXITCODE). Preserve its output; see README for resume."}
} finally {Pop-Location}
