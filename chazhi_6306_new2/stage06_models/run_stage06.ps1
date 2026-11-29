param(
    [ValidateSet('all','smoke','doctor','prepare','train','evaluate','report','pack','forecast')]
    [string]$Action = 'all',
    [string]$Device = '',
    [string]$Config = '',
    [string]$Output = '',
    [string]$Date = ''
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runArgs = @((Join-Path $PSScriptRoot 'run.py'), $Action, '--root', $projectRoot)
if ($Device) { $runArgs += @('--device', $Device) }
if ($Config) { $runArgs += @('--config', $Config) }
if ($Output) { $runArgs += @('--output', $Output) }
if ($Date) { $runArgs += @('--date', $Date) }
& python @runArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Stage06 stopped. Re-run the same command to resume after fixing the reported issue.' -ForegroundColor Yellow
    exit $LASTEXITCODE
}
