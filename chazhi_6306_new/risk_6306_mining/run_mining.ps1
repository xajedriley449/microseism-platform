param([switch]$AuditOnly, [switch]$Seed42Only, [string]$OutputPath = "")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
python risk_6306_mining/test_mining.py
if ($LASTEXITCODE -ne 0) { throw "Mining feature tests failed." }
$action = if ($AuditOnly) { "audit" } else { "run" }
$runArgs = @("risk_6306_mining/run_mining.py", $action, "--device", "cuda")
if ($Seed42Only) { $runArgs += "--seed42-only" }
if ($OutputPath) { $runArgs += @("--output", $OutputPath) }
python @runArgs
if ($LASTEXITCODE -ne 0) { throw "Mining supplement did not complete. Preserve the output and inspect the error." }
