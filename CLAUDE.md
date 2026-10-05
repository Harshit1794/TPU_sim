# CLAUDE.md: GestureTPU (ELP305 Computer Architecture project)

## What this project is
An INT8 **weight-stationary systolic-array accelerator** (mini-TPU) in SystemVerilog that runs a tiny MLP
(**16 → 16 ReLU → 5**, output padded to 8) to classify **ultrasonic hand gestures: IDLE, HOLD, PUSH, PULL, WAVE**.
An ESP32 reads an HC-SR04 sensor (16-sample window, distance mapped to INT8 0..127, "no echo" = 127), sends it to
the FPGA over UART and shows the result on an I2C OLED + 16x2 LCD. Simulation demo first; a real-hardware demo earns +10 bonus.

- **Scope rule:** 80 % TPU, 20 % peripherals. Keep peripherals (I2C, displays, sensor) on the ESP32, **never in RTL**.
- **Deadline:** about 2–3 weeks from 2026-10-06. Prefer simple and working over clever.
- **Board:** lab board **unknown**. RTL must stay board-agnostic; default part = Basys 3 (`xc7a35tcpg236-1`).
- **Student:** has Vivado (GUI) experience and a robotics/Arduino background; new to HDL verification and quantisation.
  Explain things, offer options before big decisions, keep files neatly labelled and modular.

## Read first
- `architecture_vivado.md`: full architecture, memory map, FSM, cycle counts, how to run and verify.
- `logs/` : one log per session (`logN.md`), and the **latest log ends with the plan for the next prompt**.

## Commands (PowerShell, repo root)
```powershell
powershell -ExecutionPolicy Bypass -File sim\run_all.ps1                       # regression, must say ALL 6 RUNS PASSED
powershell -ExecutionPolicy Bypass -File sim\run_sim.ps1 -Test tb_tpu_core -N 8 # one TB (-Gui, -NoWaves, -Quiet)
vivado -mode batch -source vivado/create_project.tcl                           # GUI project in vivado/build/
```
Vivado 2025.1 is at `C:\Xilinx\2025.1\Vivado\bin` (not on PATH; the scripts find it).

## Conventions (follow them in new files)
- Header block in every file (purpose, ports, latency). Ports `_i/_o`, registers `_q`, comb temps `_c`,
  instances `u_<role>`, generate blocks `g_<role>`. `clk_i`, `rst_i` (**synchronous, active-high**).
- Global clock-enable `en_i` on every register (single-step demo mode). **Never gate clocks.**
- No vendor primitives under `rtl/`. Memories: `sync_ram` (sync read, optional `$readmemh` INIT_FILE).
  Memory arrays written by an `initial` block use plain `always`, not `always_ff`.
- New RTL file → add it to `sim/rtl_files.f` (compile order; the GUI project script reads it too).
- New testbench → `tb/tb_<name>.sv` with `parameter int N = 4`, self-checking via `tpu_ref_pkg::check()`,
  ending in `report()` (prints `*** TEST PASSED ***`). Add it to `sim/run_all.ps1`.
- Bit-exactness contract: RTL == `tb/common/tpu_ref_pkg.sv` == (future) Python golden model. Requant formula and the
  weight/bias/layer-descriptor memory layout are specified in `architecture_vivado.md` §6. Don't change them silently.

## Known gotchas
- xelab via `.bat`: `N=4` on the command line breaks (cmd splits at `=`), so `run_sim.ps1` uses an options file.
- Tcl paths need `/`, not `\`. Tcl list-taking commands (`read_verilog`) need `[list "$path"]` because the repo path has spaces.
- xsim: pass queue `pop_front()` results via a local variable before calling a function with a wider argument.
- If GUI "Run Simulation" fails with `Spawn failed`, clear env var `NoDefaultCurrentDirectoryInExePath`.
- Synthesis: meets 50 MHz, not 100 MHz (critical path = serial `argmax_stream` chain). Tree arg-max planned.

## Git
Remote `origin` = github.com/Harshit1794/TPU_sim, branch `main`. `sim/work/` and `vivado/build/` are generated (ignored).
