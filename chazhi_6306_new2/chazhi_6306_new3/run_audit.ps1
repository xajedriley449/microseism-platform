$ErrorActionPreference="Stop"
$Root=Split-Path -Parent $MyInvocation.MyCommand.Path
python "$Root\scripts\audit_data.py" --write-processed
python -m unittest discover -s "$Root\tests" -p "test_domain_data.py"
python "$Root\scripts\verify_migration.py"