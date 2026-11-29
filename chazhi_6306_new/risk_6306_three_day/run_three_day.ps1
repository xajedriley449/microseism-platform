param([ValidateSet("run","audit","check")][string]$Action="run",
      [ValidateSet("auto","cpu","cuda")][string]$Device="auto")
$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $opts = @()
    if ($Device -ne "auto") { $opts = @("--device", $Device) }
    if ($Action -eq "run") {
        python -m risk_6306_three_day.run check
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    python -m risk_6306_three_day.run $Action @opts
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
