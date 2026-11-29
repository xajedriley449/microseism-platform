param(
  [ValidateSet('all','prepare','train','evaluate','report','pack')][string]$Action = 'all',
  [string]$Device = 'cuda:0',
  [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runArguments = @((Join-Path $PSScriptRoot 'run.py'), $Action, '--root', $projectRoot, '--device', $Device)
if ($Smoke) { $runArguments += '--smoke' }
& python @runArguments
exit $LASTEXITCODE
