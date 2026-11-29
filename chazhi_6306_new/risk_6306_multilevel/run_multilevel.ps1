param(
    [ValidateSet("run", "audit", "report")][string]$Action = "run",
    [ValidateSet("cuda", "cpu")][string]$Device = "cuda",
    [string]$JointRun = "",
    [string]$Reports = "",
    [string]$Output = "",
    [switch]$NoFigures,
    [switch]$SkipTests,
    [switch]$ClearLock
)
$ErrorActionPreference = "Stop"
$projectPath = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectPath
try {
    & python -c "import torch, numpy, pandas, scipy"
    if ($LASTEXITCODE -ne 0) { throw "Activate the existing env2; see requirements.txt for missing dependencies." }
    if (-not $NoFigures -and $Action -ne "audit") {
        & python -c "import matplotlib"
        if ($LASTEXITCODE -ne 0) { throw "Missing matplotlib. Install it or use -NoFigures." }
    }
    if (-not $SkipTests) {
        & python -m unittest risk_6306_multilevel.test_multilevel -v
        if ($LASTEXITCODE -ne 0) { throw "Self-tests failed; real training has not started." }
    }
    $runArgs = @("-m", "risk_6306_multilevel.run", $Action, "--project", $projectPath, "--device", $Device)
    if ($JointRun) { $runArgs += @("--joint-run", $JointRun) }
    if ($Reports) { $runArgs += @("--reports", $Reports) }
    if ($Output) { $runArgs += @("--output", $Output) }
    if ($NoFigures) { $runArgs += "--no-figures" }
    if ($ClearLock) { $runArgs += "--clear-lock" }
    & python @runArgs
    if ($LASTEXITCODE -ne 0) { throw "Experiment stopped. Read the first error. Completed epochs can be resumed with the same command." }
} finally {
    Pop-Location
}
