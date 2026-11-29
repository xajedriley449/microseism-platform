param(
    [ValidateSet('Audit','Run','Report')][string]$Stage = 'Run',
    [switch]$ThreeSeeds,
    [string]$Python = 'python',
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [string]$Session = 'output_6306_levels/finish_input_ablation_v1'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    & $Python 'risk_6306_levels/test_core.py'
    if ($LASTEXITCODE -ne 0) { throw 'Existing core tests failed.' }
    & $Python 'risk_6306_levels/test_finish_6306.py'
    if ($LASTEXITCODE -ne 0) { throw 'Supplement tests failed.' }
    $finishArgs = @('risk_6306_levels/finish_6306.py', $Stage.ToLowerInvariant(), '--session', $Session, '--device', $Device)
    if ($ThreeSeeds) { $finishArgs += '--three-seeds' }
    & $Python @finishArgs
    if ($LASTEXITCODE -ne 0) { throw 'Finish workflow stopped. Read the error; no old outputs were deleted.' }
} finally {
    Pop-Location
}
