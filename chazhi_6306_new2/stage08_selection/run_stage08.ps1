param([ValidateSet('all','doctor','smoke','test','report','pack')][string]$Action='all', [string]$Device='cuda')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path $PSScriptRoot -Parent
Push-Location $ProjectRoot
try {
  python "$PSScriptRoot/run.py" $Action --device $Device
  if ($LASTEXITCODE -ne 0) { throw "Stage08失败；检查outputs中的failure.txt和feedback.zip" }
} finally { Pop-Location }
