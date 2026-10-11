<#
=============================================================================
 sim/run_sim.ps1 - compile, elaborate and run ONE testbench with Vivado xsim.
=============================================================================
 Usage (from the repo root, in PowerShell):
   powershell -ExecutionPolicy Bypass -File sim\run_sim.ps1 -Test tb_pe
   powershell -ExecutionPolicy Bypass -File sim\run_sim.ps1 -Test tb_tpu_core -N 8
   powershell -ExecutionPolicy Bypass -File sim\run_sim.ps1 -Test tb_matmul_unit -Gui

 Parameters:
   -Test     testbench name = file name in tb\ without .sv   (required)
   -N        systolic array size passed to the testbench       (default 4)
   -Gui      open the xsim GUI with waveforms instead of batch mode
   -NoWaves  do not record a waveform database (faster)
   -Quiet    hide tool output, print only the result line (used by run_all)

 Steps:  xvlog (compile SV)  ->  xelab (elaborate + set N)  ->  xsim (run)
 Output: sim\work\<Test>_N<N>\   (logs, snapshot, waves.wdb, csv dumps)
 Data  : mem\*.hex (trained network + test vectors) is copied into the work
         dir, because $readmemh opens files relative to the simulator's cwd.
 Exit code: 0 = TEST PASSED, 1 = failed / error
=============================================================================
#>
param(
  [Parameter(Mandatory = $true)][string]$Test,
  [int]$N = 4,
  [switch]$Gui,
  [switch]$NoWaves,
  [switch]$Quiet
)

$ErrorActionPreference = 'Stop'
$SimDir  = $PSScriptRoot
$RepoDir = Split-Path -Parent $SimDir

# ---------------------------------------------------------------------------
# 1. Locate the Vivado simulator tools
# ---------------------------------------------------------------------------
$candidates = @()
if ($env:XILINX_VIVADO) { $candidates += (Join-Path $env:XILINX_VIVADO 'bin') }
$candidates += 'C:\Xilinx\2025.1\Vivado\bin'
$candidates += 'C:\Xilinx\Vivado\2025.1\bin'
$candidates += 'C:\AMDDesignTools\2025.1\Vivado\bin'
$VivadoBin = $candidates | Where-Object { Test-Path (Join-Path $_ 'xvlog.bat') } | Select-Object -First 1
if (-not $VivadoBin) {
  Write-Host "ERROR: Vivado not found. Set XILINX_VIVADO, e.g.  `$env:XILINX_VIVADO = 'C:\Xilinx\2025.1\Vivado'" -ForegroundColor Red
  exit 1
}

$TbFile = Join-Path $RepoDir "tb\$Test.sv"
if (-not (Test-Path $TbFile)) {
  Write-Host "ERROR: testbench not found: $TbFile" -ForegroundColor Red
  exit 1
}

# ---------------------------------------------------------------------------
# 2. Prepare a clean work directory and the source list.
#    All tool paths are RELATIVE (the repo path contains spaces).
# ---------------------------------------------------------------------------
$RunName = "${Test}_N$N"
$WorkDir = Join-Path $SimDir "work\$RunName"
if (Test-Path $WorkDir) {
  # Rename first: Windows refuses to rename a folder while a file inside is open
  # (e.g. an xsim GUI still showing this run), so nothing gets half-deleted.
  $OldDir = "$WorkDir.old"
  if (Test-Path $OldDir) { Remove-Item -Recurse -Force $OldDir -ErrorAction SilentlyContinue }
  try { Rename-Item $WorkDir (Split-Path -Leaf $OldDir) -ErrorAction Stop }
  catch {
    Write-Host "ERROR: $WorkDir is in use. Is an xsim GUI for $RunName still open? Close it and re-run." -ForegroundColor Red
    exit 1
  }
  Remove-Item -Recurse -Force $OldDir -ErrorAction SilentlyContinue
}
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

$Rel = '..\..\..'     # sim\work\<run>\  ->  repo root
$Sources = Get-Content (Join-Path $SimDir 'rtl_files.f') |
  ForEach-Object { $_.Trim() } |
  Where-Object { $_ -and -not $_.StartsWith('#') } |
  ForEach-Object { "$Rel\" + ($_ -replace '/', '\') }
$Sources += "$Rel\tb\common\tpu_ref_pkg.sv"
$Sources += "$Rel\tb\$Test.sv"

function Invoke-Tool([string]$Tool, [string[]]$ToolArgs) {
  $exe = Join-Path $VivadoBin "$Tool.bat"
  if ($Quiet) { & $exe @ToolArgs | Out-Null } else { & $exe @ToolArgs }
  if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: $Tool failed (exit $LASTEXITCODE) - see $WorkDir\$Tool.log" -ForegroundColor Red
    Pop-Location
    exit 1
  }
}

# $readmemh data files (trained network, test vectors) are opened from the
# simulation working directory, so copy mem\*.hex next to the snapshot.
$MemDir = Join-Path $RepoDir 'mem'
if (Test-Path $MemDir) { Copy-Item (Join-Path $MemDir '*.hex') $WorkDir }

if (-not $Quiet) { Write-Host "=== $RunName : compiling with $VivadoBin ===" -ForegroundColor Cyan }

Push-Location $WorkDir

# ---------------------------------------------------------------------------
# 3. Compile -> elaborate -> simulate
# ---------------------------------------------------------------------------
Invoke-Tool 'xvlog' (@('--sv') + $Sources + @('--log', 'xvlog.log'))

# xelab.bat runs through cmd.exe, which splits "N=4" at the '=', so the
# options go through an options file instead of the command line.
@(
  $Test,
  "--generic_top N=$N",
  '--debug typical',
  '--timescale 1ns/1ps',
  "--snapshot ${Test}_snap"
) | Set-Content -Encoding ascii 'xelab_opts.f'
Invoke-Tool 'xelab' @('-f', 'xelab_opts.f', '--log', 'xelab.log')

# (Tcl paths use forward slashes - Tcl treats '\' as an escape character)
if ($Gui) {
  Invoke-Tool 'xsim' @("${Test}_snap", '--gui', '--tclbatch', '../../xsim_gui.tcl', '--log', 'xsim.log')
} elseif ($NoWaves) {
  Invoke-Tool 'xsim' @("${Test}_snap", '--tclbatch', '../../xsim_nowave.tcl', '--log', 'xsim.log')
} else {
  Invoke-Tool 'xsim' @("${Test}_snap", '--tclbatch', '../../xsim_batch.tcl', '--wdb', 'waves.wdb', '--log', 'xsim.log')
}

Pop-Location

# ---------------------------------------------------------------------------
# 4. Verdict (parsed from the simulation log)
# ---------------------------------------------------------------------------
$log = Get-Content (Join-Path $WorkDir 'xsim.log') -Raw
if ($log -match '\*\*\* TEST PASSED \*\*\*') {
  Write-Host ("PASS  {0,-24} N={1}" -f $Test, $N) -ForegroundColor Green
  if (-not $Quiet -and -not $NoWaves -and -not $Gui) {
    Write-Host "      waves: $WorkDir\waves.wdb   (view: run_sim.ps1 -Test $Test -N $N -Gui)"
  }
  exit 0
} else {
  Write-Host ("FAIL  {0,-24} N={1}   (log: {2}\xsim.log)" -f $Test, $N, $WorkDir) -ForegroundColor Red
  exit 1
}
