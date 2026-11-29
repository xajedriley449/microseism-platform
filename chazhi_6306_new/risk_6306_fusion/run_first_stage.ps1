$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
python -m risk_6306_fusion.test_core
if ($LASTEXITCODE -ne 0) { throw 'Self-tests failed' }
python -m risk_6306_fusion.audit_raw
if ($LASTEXITCODE -ne 0) { throw 'Raw audit failed' }
python -m risk_6306_fusion.prepare
if ($LASTEXITCODE -ne 0) { throw 'Prepare failed' }
python -m risk_6306_fusion.run baseline --output output_6306_fusion/baseline_development
if ($LASTEXITCODE -ne 0) { throw 'Baseline evaluation failed' }
Write-Host 'Completed. Inspect input_6306_fusion/level_audit.csv before starting training.'
