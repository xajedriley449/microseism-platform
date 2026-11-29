param(
    [ValidateSet('audit','run')][string]$Action = 'run',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [ValidateSet('reuse','refit')][string]$CommonPolicy = 'reuse',
    [string]$Baseline = '',
    [string]$SourceRun = '',
    [string]$Output = '',
    [string]$Python = 'python',
    [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if (-not $SkipTests) {
        & $Python -m unittest risk_6306_structure_control.test_structure -v
        if ($LASTEXITCODE -ne 0) { throw 'Synthetic tests failed. No real experiment started.' }
    }
    $RunArgs = @('-u','-m','risk_6306_structure_control.run',$Action,
                 '--project',$ProjectRoot,'--device',$Device,'--common-policy',$CommonPolicy)
    if ($Baseline) { $RunArgs += @('--baseline',$Baseline) }
    if ($SourceRun) { $RunArgs += @('--source-run',$SourceRun) }
    if ($Output) { $RunArgs += @('--output',$Output) }
    & $Python @RunArgs
    if ($LASTEXITCODE -ne 0) {
        throw 'Structure comparison failed. Read the first Python error above. Completed epochs are preserved.'
    }
} finally {
    Pop-Location
}
