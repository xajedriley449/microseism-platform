param(
    [string]$SourcePath = '',
    [string]$OutputPath = '',
    [string]$Python = 'python',
    [switch]$NoOffice
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
if (-not $SourcePath) { $SourcePath = Join-Path $project 'data\4.23东滩' }
if (-not $OutputPath) { $OutputPath = Join-Path $project 'output_6306_materials_v1' }
$arguments = @((Join-Path $PSScriptRoot 'extract_materials.py'), '--root', $SourcePath, '--out', $OutputPath)
if ($NoOffice) { $arguments += '--no-office' }
& $Python @arguments
if ($LASTEXITCODE -ne 0) { throw "Extraction failed with exit code $LASTEXITCODE" }
