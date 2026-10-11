<#
=============================================================================
 sim/run_all.ps1 - regression: run every testbench (at every relevant N) and
                   print a PASS/FAIL summary table.
=============================================================================
 Usage (from the repo root):
   powershell -ExecutionPolicy Bypass -File sim\run_all.ps1

 Exit code: 0 if everything passed, 1 otherwise.
 Add new testbenches to the $Runs list below.
=============================================================================
#>
$ErrorActionPreference = 'Stop'

# Ordered bottom-up: if a low-level block fails, fix it before looking higher.
$Runs = @(
  @{ Test = 'tb_pe';           N = 4 },
  @{ Test = 'tb_requant_relu'; N = 4 },
  @{ Test = 'tb_matmul_unit';  N = 4 },
  @{ Test = 'tb_matmul_unit';  N = 8 },
  @{ Test = 'tb_tpu_core';     N = 4 },
  @{ Test = 'tb_tpu_core';     N = 8 },
  # trained network from mem/*.hex (python/build_all.py) vs. the Python golden model
  @{ Test = 'tb_tpu_core_trained'; N = 4 },
  @{ Test = 'tb_tpu_core_trained'; N = 8 }
)

$runner  = Join-Path $PSScriptRoot 'run_sim.ps1'
$results = @()
$start   = Get-Date

Write-Host "=== GestureTPU regression : $($Runs.Count) runs ===" -ForegroundColor Cyan
foreach ($r in $Runs) {
  & $runner -Test $r.Test -N $r.N -NoWaves -Quiet
  $results += [pscustomobject]@{ Test = $r.Test; N = $r.N; Result = $(if ($LASTEXITCODE -eq 0) { 'PASS' } else { 'FAIL' }) }
}

$elapsed = [int]((Get-Date) - $start).TotalSeconds
Write-Host ""
Write-Host "=== Summary ($elapsed s) ===" -ForegroundColor Cyan
$results | Format-Table -AutoSize | Out-String | Write-Host

$failed = @($results | Where-Object { $_.Result -ne 'PASS' }).Count
if ($failed -eq 0) {
  Write-Host "ALL $($results.Count) RUNS PASSED" -ForegroundColor Green
  exit 0
} else {
  Write-Host "$failed RUN(S) FAILED - open sim\work\<test>_N<n>\xsim.log" -ForegroundColor Red
  exit 1
}
