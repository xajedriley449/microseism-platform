param(
  [ValidateSet('all','prepare','train','evaluate','report','pack')][string]$Action = 'all',
  [string]$Root = '',
  [string]$Device = 'cuda:0',
  [ValidateSet('auto','fp32','bf16','fp16')][string]$Precision = 'auto',
  [ValidateSet('auto','off')][string]$CudaGraphs = 'auto',
  [ValidateSet('auto','cpu','gpu')][string]$Cache = 'auto',
  [ValidateSet('lag_assumption','verified_only')][string]$AvailabilityPolicy = 'lag_assumption',
  [ValidateRange(1,3)][int]$LagDays = 1,
  [string]$ReleaseFile = '',
  [switch]$Smoke,
  [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
$runArguments = @((Join-Path $PSScriptRoot 'run.py'), $Action, '--device', $Device,
  '--precision', $Precision, '--cuda-graphs', $CudaGraphs, '--cache', $Cache,
  '--availability-policy', $AvailabilityPolicy, '--lag-days', $LagDays)
if ($Root) { $runArguments += @('--root', $Root) }
if ($ReleaseFile) { $runArguments += @('--release-file', $ReleaseFile) }
if ($Smoke) { $runArguments += '--smoke' }
if (-not $SkipTests -and $Action -in @('all','train')) {
  Write-Host 'Running software tests (synthetic fixtures; not research results)...'
  Push-Location (Split-Path -Parent $PSScriptRoot)
  try {
    & python -m unittest stage13_production.test_core stage13_production.test_production -q
    if ($LASTEXITCODE -ne 0) { throw 'Stage13 tests failed. Training has not started.' }
    Write-Host 'Tests passed. Starting the requested real-data workflow...'
  } finally { Pop-Location }
}
& python @runArguments
exit $LASTEXITCODE
