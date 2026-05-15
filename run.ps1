# Windows PowerShell helper (mirrors Makefile targets for hosts without `make`).
#   .\run.ps1 demo
#   .\run.ps1 run
#   .\run.ps1 verify-deterministic
#   .\run.ps1 test
param([Parameter(Position=0)] [string] $Target = "run")

$ErrorActionPreference = "Stop"
$py = "python"

switch ($Target) {
    "demo" {
        & $py -m prospectiq generate --seed 42 --companies 2 --industries saas,healthcare --out output
    }
    "run" {
        & $py -m prospectiq generate --seed 42 --companies 15 --out output
    }
    "run-llm" {
        & $py -m prospectiq generate --seed 42 --companies 15 --llm --out output
    }
    "verify-deterministic" {
        if (Test-Path output_a) { Remove-Item -Recurse -Force output_a }
        if (Test-Path output_b) { Remove-Item -Recurse -Force output_b }
        & $py -m prospectiq generate --seed 42 --companies 4 --out output_a --quiet
        & $py -m prospectiq generate --seed 42 --companies 4 --out output_b --quiet
        & $py -c @"
import filecmp,sys
d = filecmp.dircmp('output_a','output_b')
diff = [f for f in d.common_files if f in d.diff_files]
print('OK: outputs identical' if not diff else f'DIFFERING: {diff}')
sys.exit(0 if not diff else 1)
"@
    }
    "test" {
        & $py -m pytest -q tests/
    }
    "clean" {
        foreach ($p in @("output", "output_a", "output_b", ".cache", ".pytest_cache", ".hypothesis")) {
            if (Test-Path $p) { Remove-Item -Recurse -Force $p }
        }
    }
    default {
        Write-Host "Unknown target: $Target"
        Write-Host "Available: demo | run | run-llm | verify-deterministic | test | clean"
        exit 1
    }
}
