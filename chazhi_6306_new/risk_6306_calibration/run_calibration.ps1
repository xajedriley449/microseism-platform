[CmdletBinding()]
param(
    [ValidateSet('run','audit','report','status')][string]$Mode = 'run',
    [string]$Python = 'python',
    [ValidateSet('auto','cuda','cpu')][string]$Device = 'auto',
    [string]$Project = (Split-Path -Parent $PSScriptRoot),
    [string]$Output = '',
    [string]$SourceRun = '',
    [string]$Reports = '',
    [string]$CountRun = '',
    [string]$FieldsRun = '',
    [string]$GradeRun = '',
    [string]$EnergyRun = '',
    [int]$BootstrapRepeats = 2000,
    [switch]$SaveFields,
    [switch]$ClearLock,
    [switch]$Synthetic
)
$ErrorActionPreference = 'Stop'
$oldPythonPath = $env:PYTHONPATH
$oldHashSeed = $env:PYTHONHASHSEED
$oldCublas = $env:CUBLAS_WORKSPACE_CONFIG
$oldEncoding = $env:PYTHONIOENCODING
try {
    $moduleRoot = Split-Path -Parent $PSScriptRoot
    $env:PYTHONPATH = $moduleRoot + [IO.Path]::PathSeparator + $oldPythonPath
    $env:PYTHONHASHSEED = '0'
    $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
    $env:PYTHONIOENCODING = 'utf-8'
    $cliArgs = @('-u','-m','risk_6306_calibration.run','--project',$Project,'--device',$Device,'--mode',$Mode,'--bootstrap-repeats',"$BootstrapRepeats")
    foreach ($pair in @(@('--output',$Output),@('--source-run',$SourceRun),@('--reports',$Reports),@('--count-run',$CountRun),@('--fields-run',$FieldsRun),@('--grade-run',$GradeRun),@('--energy-run',$EnergyRun))) {
        if ($pair[1]) { $cliArgs += $pair }
    }
    if ($SaveFields) { $cliArgs += '--save-fields' }
    if ($ClearLock) { $cliArgs += '--clear-lock' }
    if ($Synthetic) { $cliArgs += '--synthetic' }
    & $Python @cliArgs
    if ($LASTEXITCODE -ne 0) { throw 'Stopped. Inspect the error and FAILED.json. Rerun the SAME command to resume; do not delete original results.' }
} finally {
    $env:PYTHONPATH = $oldPythonPath
    $env:PYTHONHASHSEED = $oldHashSeed
    $env:CUBLAS_WORKSPACE_CONFIG = $oldCublas
    $env:PYTHONIOENCODING = $oldEncoding
}
