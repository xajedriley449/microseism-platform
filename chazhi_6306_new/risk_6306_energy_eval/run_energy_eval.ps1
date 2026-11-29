param(
    [string]$JointRun = "",
    [string]$Output = "",
    [switch]$AuditOnly,
    [switch]$NoFigures,
    [switch]$SkipTests
)
$ErrorActionPreference = "Stop"
$projectPath = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectPath
try {
    & python -c "import numpy, pandas"
    if ($LASTEXITCODE -ne 0) { throw "Activate env2. Missing dependencies: see requirements.txt." }
    if (-not $NoFigures -and -not $AuditOnly) {
        & python -c "import matplotlib"
        if ($LASTEXITCODE -ne 0) { throw "Missing matplotlib. Install requirements or pass -NoFigures." }
    }
    if (-not $SkipTests) {
        & python -m unittest risk_6306_energy_eval.test_eval -v
        if ($LASTEXITCODE -ne 0) { throw "Self-tests failed; evaluation has not started." }
    }
    $evalArgs = @("-m", "risk_6306_energy_eval.run", "--project", $projectPath)
    if ($JointRun) { $evalArgs += @("--joint-run", $JointRun) }
    if ($Output) { $evalArgs += @("--output", $Output) }
    if ($AuditOnly) { $evalArgs += "--audit-only" }
    if ($NoFigures) { $evalArgs += "--no-figures" }
    & python @evalArgs
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed. Read the first error; no models were trained or overwritten." }
} finally {
    Pop-Location
}
