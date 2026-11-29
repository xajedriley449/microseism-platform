param(
    [ValidateSet('all','prepare','train','evaluate','report','pack')][string]$Action='all',
    [string]$Device='cuda:0',
    [switch]$Smoke,
    [string]$Output=''
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
$runArgs=@((Join-Path $PSScriptRoot 'run.py'),$Action,'--root',$projectRoot,'--device',$Device)
if($Smoke){$runArgs+='--smoke'}
if($Output){$runArgs+=@('--output',$Output)}
& python @runArgs
if($LASTEXITCODE -ne 0){throw "Stage10 exited with code $LASTEXITCODE. Existing checkpoints are preserved."}
