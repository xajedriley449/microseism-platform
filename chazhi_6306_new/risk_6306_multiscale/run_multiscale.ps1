param(
    [ValidateSet('check','smoke','audit','frozen','train','all','report','pack')]
    [string]$Action = 'audit',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [string]$Python = 'python',
    [string]$Project = (Split-Path $PSScriptRoot -Parent),
    [string]$Output = '',
    [string]$Direct = '',
    [string]$Joint = '',
    [string]$Baseline = '',
    [string]$Source = '',
    [string]$Reports = '',
    [string]$Intraday = '',
    [string]$JointEval = '',
    [switch]$ClearLock
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$arguments = @('-m','risk_6306_multiscale.run',$Action,'--project',$Project,'--device',$Device)
foreach ($entry in @(@('output',$Output),@('direct',$Direct),@('joint',$Joint),@('baseline',$Baseline),
                    @('source',$Source),@('reports',$Reports),@('intraday',$Intraday),@('joint-eval',$JointEval))) {
    if ($entry[1]) { $arguments += @(('--' + $entry[0]), $entry[1]) }
}
if ($ClearLock) { $arguments += '--clear-lock' }
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) { throw "Multiscale command failed with exit code $LASTEXITCODE. See FAILED.json if created." }
} finally { Pop-Location }
