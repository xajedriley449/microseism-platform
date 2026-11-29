param(
  [ValidateSet('all','prepare','train','evaluate','report','pack')][string]$Action = 'all',
  [string]$Device = 'cuda:0',
  [ValidateSet('auto','fp32','bf16','fp16')][string]$Precision = 'auto',
  [ValidateSet('auto','off')][string]$CudaGraphs = 'auto',
  [ValidateSet('conditional','verified_only','off')][string]$GeologyPolicy = 'conditional',
  [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runArguments = @((Join-Path $PSScriptRoot 'run.py'), $Action, '--root', $projectRoot, '--device', $Device,
  '--precision', $Precision, '--cuda-graphs', $CudaGraphs, '--geology-policy', $GeologyPolicy)
if ($Smoke) { $runArguments += '--smoke' }
& python @runArguments
exit $LASTEXITCODE
