param(
    [ValidateSet('audit','run')][string]$Action = 'audit',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [string]$SourceRun = '',
    [string]$Output = '',
    [ValidateSet(2,3,4,6,8,12,24)][int]$TimeBins = 4,
    [switch]$Seed42Only
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    python -m unittest risk_6306_projection_supervision.test_projection -v
    if ($LASTEXITCODE -ne 0) { throw 'Projection supervision tests failed; no real training started.' }
    $RunArgs = @('-m','risk_6306_projection_supervision.run',$Action,'--device',$Device,'--time-bins',"$TimeBins")
    if ($SourceRun) { $RunArgs += @('--source-run',$SourceRun) }
    if ($Output) { $RunArgs += @('--output',$Output) }
    if ($Seed42Only) { $RunArgs += '--seed42-only' }
    python @RunArgs
    if ($LASTEXITCODE -ne 0) { throw 'Projection supervision failed; inspect the first Python error above.' }
} finally {
    Pop-Location
}
