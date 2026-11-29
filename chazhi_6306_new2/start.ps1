param(
    [string]$OldProject = (Join-Path $PSScriptRoot "..\chazhi_6306_new"),
    [ValidateSet("core", "all", "none")][string]$Materials = "core",
    [switch]$SkipMigration
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (-not $SkipMigration) {
        python -m src6306.migrate --old $OldProject --materials $Materials
        if ($LASTEXITCODE -ne 0) { throw "Migration failed; inspect the error above." }
    }
    python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Tests failed; audit was not started." }
    python -m src6306.audit --config config/project.json
    if ($LASTEXITCODE -ne 0) { throw "Audit failed; inspect the error and ERROR.json in the latest run." }
    Write-Host "Done. Open outputs/latest.json to locate REPORT.html and feedback.zip."
} finally {
    Pop-Location
}
