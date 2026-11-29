param([ValidateSet('all','preview','doctor','report','pack','test')][string]$Action='all',[string]$Device='')
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
$runArgs=@((Join-Path $PSScriptRoot 'run.py'),$Action,'--root',$projectRoot)
if($Device){$runArgs+=@('--device',$Device)}
& python @runArgs
if($LASTEXITCODE -ne 0){throw "Stage07 未完成，退出码 $LASTEXITCODE。请查看输出目录 failure.txt 和 feedback.zip。"}
