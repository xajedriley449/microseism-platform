param(
    [string]$Project = (Split-Path -Parent $PSScriptRoot),
    [string]$Run = '',
    [string]$Output = '',
    [int]$Seed = 42,
    [ValidateSet(1,2,3)][int]$Band = 3,
    [string[]]$Dates = @(),
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$arguments = @((Join-Path $PSScriptRoot 'replot_cases.py'), '--project', $Project, '--seed', "$Seed", '--band', "$Band")
if ($Run) { $arguments += @('--run', $Run) }
if ($Output) { $arguments += @('--output', $Output) }
if ($Dates.Count -gt 0) { $arguments += '--dates'; $arguments += $Dates }
if ($CheckOnly) { $arguments += '--check-only' }
& python @arguments
if ($LASTEXITCODE -ne 0) { throw 'Redraw failed. Read the error above. Original training and predictions were not modified.' }
