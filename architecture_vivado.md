# GestureTPU: Vivado Architecture, File Guide and How to Run / Verify

> **What this is:** a small **INT8 weight-stationary systolic-array accelerator** (a mini-TPU) written in
> SystemVerilog and simulated with **Vivado 2025.1 (xsim)**. It runs a tiny neural network
> (**16 → 16 (ReLU) → 5 classes**) that will classify ultrasonic hand gestures
> (**IDLE / HOLD / PUSH / PULL / WAVE**) sent from an ESP32.
> ELP305 Computer Architecture course project.

| Milestone | Status |
|---|---|
| RTL compute core (PE → array → MXU → controller → `tpu_core`) | ✅ done |
| Self-checking testbenches (PE, requant, MXU at N=4/8, full core at N=4/8) | ✅ all 6 runs pass |
| Script flow (`sim/run_all.ps1`) + Vivado GUI project flow (`vivado/create_project.tcl`) | ✅ both verified |
| Python golden model + trained weights (`.hex`) | ⏭ next prompt |
| UART host interface, board top + constraints, ESP32 firmware | ⏭ later |

---

## 1. Quick start (3 commands)

Open **PowerShell** in the repo folder (`TPU_sim\`) and run:

```powershell
# 1) run the whole regression (6 runs, about 30-40 s) -> must end with "ALL 6 RUNS PASSED"
powershell -ExecutionPolicy Bypass -File sim\run_all.ps1

# 2) run one testbench (with waveform recording), e.g. the full core with an 8x8 array
powershell -ExecutionPolicy Bypass -File sim\run_sim.ps1 -Test tb_tpu_core -N 8

# 3) open one testbench in the xsim GUI with waveforms
powershell -ExecutionPolicy Bypass -File sim\run_sim.ps1 -Test tb_matmul_unit -Gui
```

Prefer clicking? See **§9.2 Vivado GUI project flow**.

---

## 2. Repository layout (Vivado-related files)

```
TPU_sim/
├── architecture_vivado.md      <- this document
├── CLAUDE.md                   <- context for future Claude Code sessions
├── logs/log1.md                <- session log + plan for the next prompt
├── .gitignore                  <- ignores sim/work/, vivado/build/, Vivado logs
│
├── rtl/                        <- SYNTHESISABLE design (board-independent, no vendor primitives)
│   ├── pkg/
│   │   └── tpu_pkg.sv          <- widths, memory sizes, cfg_sel_e enum, layer_desc_t struct
│   ├── core/                   <- DATAPATH
│   │   ├── pe.sv               <- 1 processing element: INT8 x INT8 + INT32 MAC, weight register
│   │   ├── systolic_array.sv   <- N x N grid of PEs (generate loops)
│   │   ├── skew_buffer.sv      <- input triangle delay (row k delayed k cycles)
│   │   ├── deskew_buffer.sv    <- output triangle delay (col n delayed N-1-n cycles)
│   │   ├── matmul_unit.sv      <- "MXU" = skew + array + deskew   (y = x · W_tile)
│   │   ├── accumulator.sv      <- N x INT32 accumulators across K-tiles
│   │   ├── requant_relu.sv     <- INT32 -> INT8 (bias, scale m0/2^shift, round, clamp, ReLU)
│   │   └── argmax_stream.sv    <- running arg-max over the final layer -> class
│   ├── mem/                    <- STORAGE
│   │   ├── sync_ram.sv         <- generic 1W/1R RAM, sync read, optional $readmemh INIT_FILE
│   │   └── act_buffer.sv       <- ping-pong activation buffer (2 banks of sync_ram)
│   ├── ctrl/                   <- CONTROL
│   │   ├── tpu_controller.sv   <- FSM: layers -> output tiles -> input tiles
│   │   ├── layer_table.sv      <- per-layer descriptors (sizes, base addresses, scales)
│   │   └── perf_counters.sv    <- cycles, active PE-cycles, tiles
│   └── tpu_core.sv             <- TOP of the compute core: wires everything + config bus
│
├── tb/                         <- TESTBENCHES (simulation only)
│   ├── common/
│   │   └── tpu_ref_pkg.sv      <- independent reference model (requant_ref) + scoreboard
│   ├── tb_pe.sv                <- unit test: one PE
│   ├── tb_requant_relu.sv      <- unit test: requantiser (5000+ random + edge cases)
│   ├── tb_matmul_unit.sv       <- block test: MXU, latency + streaming (N = 4 and 8)
│   └── tb_tpu_core.sv          <- system test: full 2-layer network, bit-exact (N = 4 and 8)
│
├── sim/                        <- SCRIPTED SIMULATION FLOW (xvlog / xelab / xsim)
│   ├── rtl_files.f             <- RTL compile order (single source of truth)
│   ├── run_sim.ps1             <- run ONE testbench   (-Test, -N, -Gui, -NoWaves, -Quiet)
│   ├── run_all.ps1             <- regression: all testbenches, PASS/FAIL table
│   ├── xsim_batch.tcl          <- batch run + record all waves
│   ├── xsim_nowave.tcl         <- batch run, no waves (fast)
│   ├── xsim_gui.tcl            <- GUI run: add top-level waves, run all
│   └── work/                   <- GENERATED per run: sim/work/<tb>_N<n>/ (git-ignored)
│
└── vivado/
    ├── create_project.tcl      <- builds the Vivado GUI project from rtl/ + tb/
    └── build/                  <- GENERATED project (git-ignored, re-create any time)
```

**Labelling convention:** every file starts with a header block (purpose, ports, latency).
Ports use `_i` / `_o` suffixes, registers `_q`, combinational temporaries `_c`.
Instances are named `u_<role>` (`u_mxu`, `u_ctrl`, …) and generate blocks `g_<role>`.

---

## 3. Module hierarchy

```
tpu_core                         (rtl/tpu_core.sv)
├── u_layer_table   : layer_table      layer descriptors
├── u_weight_mem    : sync_ram         1024 x (N x INT8)   - one weight-tile row per word
├── u_bias_mem      : sync_ram           64 x (N x INT32)
├── u_act_buffer    : act_buffer       2 banks x 64 x (N x INT8)
│   ├── u_bank0     : sync_ram
│   └── u_bank1     : sync_ram
├── u_mxu           : matmul_unit
│   ├── u_skew      : skew_buffer
│   ├── u_array     : systolic_array
│   │   └── g_r[r].g_c[c].u_pe : pe     (N x N instances)
│   └── u_deskew    : deskew_buffer
├── u_acc           : accumulator
├── g_lane[j].u_requant : requant_relu (N instances, one per output lane)
├── u_argmax        : argmax_stream
├── u_ctrl          : tpu_controller   (FSM, the only "brain")
└── u_perf          : perf_counters
```

### Block diagram (datapath in bold arrows, control dashed)

```
           cfg bus (host / testbench / later UART)
   ┌──────────────┬──────────────┬──────────────┬───────────────┐
   v              v              v              v               │
layer_table   weight_mem      bias_mem     act_buffer (bank0/1) │
   │              │ w_row[N]     │ bias[N]      │ x[N]    ^      │
   │              v              │              v         │      │
   │        ┌──────────────── matmul_unit ────────────┐   │      │
   │        │ skew ─> N x N PE array ─> deskew        │   │      │
   │        └───────────────────┬─────────────────────┘   │      │
   │                            │ y[N] (INT32)            │      │
   │                            v                         │      │
   │                       accumulator ──> requant_relu x N ──> argmax ──> class_o
   │                            ^             │ INT8      │
   └ - - - - - - - - - - tpu_controller (FSM) - - - - - - ┘   (write-back to the other bank)
```

---

## 4. How the systolic array computes (weight-stationary)

**Goal:** `y[n] = Σ_k x[k] · W[k][n]` for an N-element input slice and an N×N weight tile.

* `PE[k][n]` permanently holds `W[k][n]` (that's what *weight-stationary* means, like Google's TPU v1).
* Activations `x[k]` enter **row k from the left** and move **right**, one PE per clock.
* Partial sums enter **column n from the top** (starting at 0) and move **down**, one PE per clock.
  Each PE does `psum_out = psum_in + x · w`.
* The bottom of column n therefore outputs `y[n]`.

For the partial sum and the activation to meet in the right PE at the right time, the inputs
are **skewed**: row k receives `x[k]` k cycles late. The result for column n comes out n cycles
after column 0, so the outputs are **de-skewed** (column n is delayed N-1-n cycles) to line up again.

### Wavefront for N = 4 (input vector issued at cycle T)

| Cycle | PEs doing a MAC (row,col) | Notes |
|---|---|---|
| T   | (0,0) | x[0] enters row 0 |
| T+1 | (1,0) (0,1) | |
| T+2 | (2,0) (1,1) (0,2) | |
| T+3 | (3,0) (2,1) (1,2) (0,3) | the diagonal "wave" |
| T+4 | (3,1) (2,2) (1,3) | y[0] leaves column 0 |
| T+5 | (3,2) (2,3) | |
| T+6 | (3,3) | |
| T+7 | — | **all four y[n] valid after de-skew (latency 2N−1 = 7)** |

You can *see* this diagonal wave in the waveform (`dut/pe_active_o`) and in
`sim/work/tb_tpu_core_N4/pe_activity.csv` (one row per cycle, one column per PE).
Vectors can be issued every cycle (the next wave follows right behind), and
`tb_matmul_unit` tests exactly that.

### Weight loading
`w_load_i` is held for N cycles while tile rows are presented in the order **W[N−1], …, W[0]**.
Every PE copies the weight from the PE above, so the first row presented sinks to the bottom row.

---

## 5. Running a whole layer: tiling + the controller FSM

A layer with K inputs and M outputs is cut into **N×N weight tiles**:
`k_tiles = K/N`, `m_tiles = M/N` (M is padded up to a multiple of N, e.g. 5 classes → 8 outputs).

```
for each layer L:                                   S_LAYER   (1 cycle, latch descriptor)
  for mt in 0..m_tiles-1:                           S_TILE    (1, clear accumulators)
    for kt in 0..k_tiles-1:
      load weight tile (mt,kt)                      S_WLOAD   (N+1)
      stream x[kt*N .. kt*N+N-1] from act bank L%2  S_XSTREAM (1)
      wait for y, acc += y                          S_WAITY   (2N-1)
    requant(acc + bias) -> INT8 (+ReLU)             S_REQ + S_RQWAIT (1 + 3)
    write N INT8 values -> act bank (L+1)%2, word mt   (last layer: also -> argmax)
done                                                S_DONE    (1)
```

**Cycle count** (matches the simulation exactly):

| | per K-tile | per output tile | layer 1 (16→16) | layer 2 (16→8) | **total** |
|---|---|---|---|---|---|
| N = 4 | 5+1+7 = 13 | 1 + 13·4 + 4 = 57 | 1 + 4·57 = 229 | 1 + 2·57 = 115 | **345 cycles = 3.45 µs @ 100 MHz** |
| N = 8 | 9+1+15 = 25 | 1 + 25·2 + 4 = 55 | 1 + 2·55 = 111 | 1 + 1·55 = 56 | **168 cycles = 1.68 µs** |

**PE utilisation** is low (7.0 % at N=4, 3.6 % at N=8) because we process **one input vector at a time
(batch = 1)**. Every weight tile is loaded (N+1 cycles) and drained (2N−1 cycles) to be used by just one vector.
This is a deliberate, honest talking point for the report. It is exactly why real TPUs **batch** many inputs
per weight load and **double-buffer** weights. Both are possible stretch goals for this design.

---

## 6. Memory map and data formats (the contract with Python / the UART host)

All storage is written through one **config bus** on `tpu_core`:
`cfg_we_i`, `cfg_sel_i` (`SEL_WEIGHT / SEL_BIAS / SEL_ACT / SEL_LAYER`), `cfg_addr_i`, `cfg_wdata_i[N*32-1:0]`.

| Target | Word = | Address | Packing of `cfg_wdata_i` |
|---|---|---|---|
| `SEL_WEIGHT` | one tile row, N × INT8 | `w_base + (mt·k_tiles + kt)·N + r` | element j = `W[kt·N + r][mt·N + j]` at bits `[j*8 +: 8]` |
| `SEL_BIAS` | N × INT32 | `b_base + mt` | element j = `bias[mt·N + j]` at `[j*32 +: 32]` |
| `SEL_ACT` | N × INT8 input values (bank 0) | `w` | element j = `x[w·N + j]` at `[j*8 +: 8]` |
| `SEL_LAYER` | one `layer_desc_t` | layer index 0..3 | bits `[78:0]`, see below |

`layer_desc_t` (79 bits, from `tpu_pkg.sv`):

| bits | field | meaning |
|---|---|---|
| `[7:0]` | `k_tiles` | K / N |
| `[15:8]` | `m_tiles` | M_padded / N |
| `[31:16]` | `w_base` | first weight word of the layer |
| `[39:32]` | `b_base` | first bias word of the layer |
| `[71:40]` | `m0` | requant multiplier (unsigned) |
| `[77:72]` | `shift` | requant right shift (0..63) |
| `[78]` | `relu` | 1 = apply ReLU |

**Run control:** `num_layers_i` (1..4), `num_classes_i`, `start_i` → `busy_o`, `done_o`, `class_o`, `class_score_o`.
**Results:** after `done_o`, read the final INT8 outputs via `res_addr_i` → `res_rdata_o` (1-cycle latency).
They live in act bank `num_layers % 2`; the core selects that bank automatically when idle.
**Preloading:** `tpu_core` has `W_INIT_FILE`, `B_INIT_FILE`, `LT_INIT_FILE` parameters (`$readmemh`, one hex word per line).
These let the trained network be baked into the bitstream, with no upload needed.

### Requantisation (identical in RTL, SV reference and future Python)
```
sum = acc + bias                               (33-bit signed)
p   = sum * m0                                 (m0 unsigned 32-bit, product 66-bit)
q   = (p + 2^(shift-1)) >> shift               (arithmetic shift = floor; skip rounding if shift == 0)
q   = clamp(q, -128, 127);   if relu: q = max(q, 0)
```
This implements `q ≈ round(real_value × m0 / 2^shift)`, the standard integer-only inference trick
(as in TensorFlow Lite): the floating-point scale is replaced by an integer multiply plus a shift.

---

## 7. Module reference

| Module | Key ports | Latency / behaviour |
|---|---|---|
| `pe` | `w_load_i, w_i→w_o`, `a_i→a_o`, `psum_i→psum_o`, `active_o` | 1 cycle; `psum_o = psum_i + a_i·w` |
| `systolic_array #(N)` | `w_top_i[N]`, `a_left_i[N]`, `psum_bottom_o[N]`, `pe_active_o[N*N]` | column n done N+n cycles after x[0] |
| `skew_buffer #(N,W)` | `d_i[N], valid_i → d_o[N], valid_o[N]` | lane i delayed i |
| `deskew_buffer #(N,W)` | `d_i[N], valid_i[N] → d_o[N], valid_o` | lane i delayed N-1-i |
| `matmul_unit #(N)` | `w_load_i, w_row_i[N], x_i[N], x_valid_i → y_o[N], y_valid_o` | **2N−1**, 1 vector/cycle |
| `accumulator #(N)` | `clear_i, acc_en_i, y_i[N] → acc_o[N]` | 1 cycle |
| `requant_relu` | `valid_i, acc_i, bias_i, m0_i, shift_i, relu_i → valid_o, q_o` | **3**, 1/cycle |
| `argmax_stream #(N)` | `clear_i, valid_i, base_idx_i, num_classes_i, d_i[N] → idx_o, max_o` | ties → lowest index |
| `sync_ram #(WIDTH,DEPTH,INIT_FILE)` | `we_i, waddr_i, wdata_i, raddr_i → rdata_o` | read 1 cycle (en-gated); write not en-gated |
| `act_buffer #(N)` | host write (bank 0), core write (any bank), read (bank select) | read 1 cycle |
| `layer_table` | write port, combinational read | no reset (keeps INIT_FILE data) |
| `tpu_controller #(N)` | control only (addresses, strobes) | see §5 |
| `perf_counters #(N)` | `cycles_o, active_o, tiles_o` | counts only enabled cycles |

**Clock-enable `en_i`:** every register in the core honours `en_i`. Holding it low freezes the whole
TPU. Pulsing it once per button press gives the planned **single-step "slow-motion" demo**,
where you watch the wave move through the LEDs. No gated clocks are used (FPGA-safe).

---

## 8. Verification strategy

**Bottom-up ladder:** each level is trusted before the next one is built on it.

| Testbench | What it proves | Checks |
|---|---|---|
| `tb_pe` | MAC arithmetic incl. −128·−128, weight shift/hold, `en=0` freezes state | 2 079 |
| `tb_requant_relu` | rounding (incl. negative .5 cases), saturation, ReLU, extreme INT32/m0, 3-cycle latency | 10 025 |
| `tb_matmul_unit` N=4 / N=8 | correct `x·W` for 6 random tiles, latency exactly 2N−1, back-to-back + random-gap streaming | 1 951 / 3 511 |
| `tb_tpu_core` N=4 / N=8 | full 16→16→8 network, 60 random inputs, **all outputs + class + score bit-exact**; tile count; odd inferences run with **random clock-enable stalls** and must give identical results **and** cycle counts | 719 / 719 |

**Reference model:** `tb/common/tpu_ref_pkg.sv` uses wide 128-bit arithmetic with no pipelining. It is written
independently from the RTL, so a bug can't hide in shared code. The Python golden model (next
prompt) must agree with it bit-for-bit.

**Are the tests strong enough?** We deliberately injected bugs, and both were caught immediately:

* reversing the weight-row load order → `tb_tpu_core` FAIL
* changing the rounding constant by one bit (outputs off by ±1) → `tb_tpu_core` FAIL on the very first vector

**What the testbench prints** (N = 4):
```
=== tb_tpu_core : N = 4, network 16 -> 16 -> 8 (5 classes) ===
  inference cycles      : 345 (= 3.45 us @ 100 MHz)
  MACs per inference    : 384 (incl. padding)
  active PE-cycles      : 384
  PE utilisation        : 7.0 %
  weight tiles          : 24
  class histogram       : IDLE=16 HOLD=35 PUSH=3 PULL=6 WAVE=0     (random weights - meaningless for now)
  pe_activity.csv written (first inference, 345 rows)
*** TEST PASSED *** tb_tpu_core (N=4) : 719 checks
```
Every testbench ends with exactly one line `*** TEST PASSED ***` or `*** TEST FAILED ***`.
The scripts grep for that line.

---

## 9. How to run and verify

### 9.1 Script flow (recommended, fast and repeatable)

Run from the repo root in PowerShell. `-ExecutionPolicy Bypass` avoids Windows' "running scripts is disabled" error.

| Command | Does |
|---|---|
| `powershell -ExecutionPolicy Bypass -File sim\run_all.ps1` | all 6 runs + summary table, exit code 0/1 |
| `... sim\run_sim.ps1 -Test tb_pe` | one testbench, records `waves.wdb` |
| `... sim\run_sim.ps1 -Test tb_tpu_core -N 8` | change array size (any N ≥ 3 dividing 16 and 8 → 4 or 8) |
| `... sim\run_sim.ps1 -Test tb_matmul_unit -N 8` | MXU at N = 8 (any N ≥ 2 works here) |
| `... sim\run_sim.ps1 -Test tb_tpu_core -Gui` | opens xsim GUI, top-level waves added, runs to the end |
| `... sim\run_sim.ps1 -Test tb_pe -NoWaves` | faster, no waveform database |

What `run_sim.ps1` does internally (the same three steps Vivado runs behind "Run Simulation"):
1. **`xvlog --sv`**: compile `rtl_files.f` + `tb/common/tpu_ref_pkg.sv` + `tb/<Test>.sv`
2. **`xelab`**: elaborate the testbench top, set `N` (`--generic_top N=<N>`), build a snapshot
3. **`xsim`**: run with `sim/xsim_*.tcl`, then check `xsim.log` for `TEST PASSED`

Outputs land in `sim\work\<Test>_N<N>\`: `xvlog.log`, `xelab.log`, `xsim.log` (all `$display` output),
`waves.wdb` (waveforms), and for `tb_tpu_core` also `pe_activity.csv`.

### 9.2 Vivado GUI project flow (if you prefer clicking)

1. Open Vivado 2025.1 → **Tools → Run Tcl Script…** → choose `vivado/create_project.tcl`.
   (or in a shell: `vivado -mode batch -source vivado/create_project.tcl`, then open `vivado/build/gesture_tpu.xpr`)
2. Flow Navigator → **SIMULATION → Run Simulation → Run Behavioral Simulation**.
   The default top is `tb_tpu_core`. The Tcl console shows the same printout as above; scroll to `*** TEST PASSED ***`.
3. **Another testbench:** *Sources → Simulation Sources → sim_1* → right-click e.g. `tb_matmul_unit.sv` → **Set as Top** → run again.
4. **Array size:** *Settings → Simulation → Elaboration → Generics/Parameters* → `N=8`
   (or Tcl console: `set_property generic N=8 [get_filesets sim_1]`).
5. The project only *references* `rtl/` and `tb/`, so edits in the GUI change the real files.
   `vivado/build/` is disposable: delete it and re-run the script any time.

Pass another FPGA part when the lab board is known:
`vivado -mode batch -source vivado/create_project.tcl -tclargs xc7a100tcsg324-1`

### 9.3 Reading the waveforms: what to look at

| To see… | Add these signals (in `tb_tpu_core`) |
|---|---|
| the FSM walking through layers/tiles | `dut/u_ctrl/state_q`, `layer_q`, `mt_q`, `kt_q` |
| the diagonal wave in the array | `dut/pe_active_o` (expand it, 16 bits = PE[r][c] at bit r·N+c) |
| weights shifting in | `dut/u_mxu/w_load_i`, `dut/u_mxu/w_row_i` |
| inputs entering skewed | `dut/u_mxu/u_skew/d_o` |
| results leaving + being accumulated | `dut/u_mxu/y_o`, `y_valid_o`, `dut/u_acc/acc_o` |
| INT8 outputs + write-back | `dut/rq_q`, `dut/act_we`, `dut/act_waddr` |
| final answer | `dut/class_o`, `dut/done_o` |

In the xsim GUI: select a scope in the *Scope* panel, then drag signals from *Objects* to the wave window.
Use **Radix → Signed Decimal** for data buses.

### 9.4 Definition of "verified"
`run_all.ps1` prints **`ALL 6 RUNS PASSED`** and exits with code 0. Run it after **every** RTL change.

---

## 9.5 Synthesis sanity check (already done once, not part of the sim flow)

`tpu_core` (N = 4) was synthesised out-of-context for the Basys 3 part (`xc7a35tcpg236-1`) to make sure
the RTL is real hardware, not just simulation code:

| Resource | Used | Available | % |
|---|---|---|---|
| Slice LUTs | 3 293 | 20 800 | 15.8 % |
| Slice registers | 1 168 | 41 600 | 2.8 % |
| DSP48 | 16 | 90 | 17.8 % |
| Block RAM tiles | 4 | 50 | 8 % |

0 errors, 0 critical warnings. The only warnings are unused upper address bits.
**Timing:** the post-synthesis estimate meets **50 MHz** but misses 100 MHz by 3.7 ns. The critical path is the
serial compare chain in `argmax_stream` (15 logic levels). **Planned fix for the hardware milestone:** a 2-stage
tree arg-max, or simply clock the TPU at 50 MHz (still 6.9 µs per inference).

---

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `running scripts is disabled on this system` | always launch with `powershell -ExecutionPolicy Bypass -File ...` |
| `ERROR: Vivado not found` | set `$env:XILINX_VIVADO = 'C:\Xilinx\2025.1\Vivado'` (folder containing `bin\xvlog.bat`) |
| `Cannot find design unit work.4` | `N=4` was passed on the xelab *command line*; cmd.exe splits at `=`. `run_sim.ps1` already uses an options file (`xelab_opts.f`) |
| `couldn't read file "....xsim_*.tcl"` | backslashes in a Tcl path. Tcl paths must use `/` (already handled) |
| GUI "Run Simulation" fails with `Spawn failed: The system cannot find the file specified` | the env var `NoDefaultCurrentDirectoryInExePath` is set (some tools set it). Start Vivado from a normal Start-menu shortcut, or clear it: `$env:NoDefaultCurrentDirectoryInExePath = $null` |
| Mismatch values like `545460846597` | xsim quirk: queue `pop_front()` results passed straight into a wider function argument get garbage upper bits. Pop into a local `int` first (done in all TBs) |
| A test fails | open `sim\work\<Test>_N<N>\xsim.log` (first 20 mismatches are printed), then re-run with `-Gui` |
| Spaces in the repo path | fine for both flows (tested). Moving the repo to e.g. `C:\ELP305\TPU_sim` is still the safest choice for Vivado in general |

---

## 11. What comes next
See **`logs/log1.md` → "Plan for the next prompt"**: Python synthetic-gesture generator, numpy training, INT8 quantisation,
bit-exact golden model, `.hex` export into the `INIT_FILE`s, a trained-network testbench, and a wavefront animation
built from `pe_activity.csv`. After that come the UART host interface, board top + constraints, and the ESP32 firmware.
