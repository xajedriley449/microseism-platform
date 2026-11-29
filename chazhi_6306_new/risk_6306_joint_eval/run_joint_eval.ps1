param(
    [ValidateSet('all','check','audit','run')][string]$Action='all',
    [ValidateSet('cuda','cpu')][string]$Device='cuda',
    [string]$Project='',
    [string]$Output='',
    [switch]$ClearLock
)
$ErrorActionPreference='Stop'
if (-not $Project) { $Project=Split-Path -Parent $PSScriptRoot }
Push-Location $Project
try {
    $env:PYTHONUTF8='1'
    if ($Action -eq 'all' -or $Action -eq 'check') {
        python -m risk_6306_joint_eval.run check
        if ($LASTEXITCODE -ne 0) { throw 'Tests failed. Evaluation was not started.' }
    }
    if ($Action -ne 'check') {
        $Step=if ($Action -eq 'all') {'run'} else {$Action}
        $RunArgs=@('-m','risk_6306_joint_eval.run',$Step,'--project',$Project,'--device',$Device)
        if ($Output) {$RunArgs+=@('--output',$Output)}
        if ($ClearLock) {$RunArgs+='--clear-lock'}
        python @RunArgs
        if ($LASTEXITCODE -ne 0) {throw 'Evaluation failed. Keep the log and FAILED.json; do not delete original models.'}
    }
} finally { Pop-Location }
