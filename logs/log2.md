# Session log 2 (2026-10-08): trained network, Python golden model, animations, explainer docs

## 1. Goal of this prompt
Carry out the 7-step plan from `log1.md`:
1. synthetic gestures
2. numpy training
3. INT8 quantisation
4. bit-exact golden model
5. `.hex` export
6. trained-network testbench
7. wavefront GIF

Also write a big concept document (`TPU_explained.md`) and viva questions (`vivaprep1.md`).

## 2. Built this session

| Area | Files |
|---|---|
| Python flow | `python/requirements.txt`, `gtpu_common.py`, `gesture_synth.py`, `train_mlp.py`, `quantize.py`, `golden_model.py`, `export_hex.py`, `build_all.py`, `visualize_wavefront.py` |
| Generated data | `data/synthetic/{train,test}.npz`, `data/model/{float_model.npz, int8_model.npz, int8_model.json, golden_results.json}` |
| Memory images | `mem/{weights,biases,layers}_n4.hex`, `mem/{weights,biases,layers}_n8.hex`, `mem/test_vectors.hex`, `mem/test_golden.hex` |
| RTL testbench | `tb/tb_tpu_core_trained.sv` (network via `INIT_FILE`s, 1000 gestures, bit-exact vs Python, accuracy + confusion matrix, `pe_trace.csv`) |
| Flow changes | `run_sim.ps1` copies `mem/*.hex` into the work dir and renames the old work dir before deleting it (an open xsim GUI no longer gets half-deleted); `run_all.ps1` now runs 8 tests; `create_project.tcl` adds `mem/*.hex` as Memory Initialization Files |
| Figures | `docs/figures/gesture_examples.png`, `training_curve.png`, `confusion_int8.png`, `wavefront_{detail,overview}_N{4,8}.gif`, `wavefront_spacetime_N{4,8}.png` |
| Docs | `TPU_explained.md` (new), `vivaprep1.md` (new), `architecture_vivado.md` and `CLAUDE.md` updated |

## 3. Results
- **Accuracy (1000 synthetic test gestures):** float 97.9 %, INT8 golden 97.8 %. 99.7 % of predictions are identical between float and INT8.
- **Quantisation:**
  - layer 1: M = 0.0057577 ≈ 1 582 657 881 / 2^38
  - layer 2: M = 0.0093366 ≈ 1 283 218 010 / 2^37
  - Biases are INT32, at most about ±12 700.
- **`tb_tpu_core_trained`, N = 4 and N = 8:** PASS with 12 000 checks each. Every logit, class and score matches Python bit-exactly. RTL accuracy is 978/1000, the same as Python.
- **GUI project flow:** `tb_tpu_core_trained` (N = 8) passes through Vivado project-mode `launch_simulation`; Vivado copies the hex files as Memory Initialization Files.
- **Regression:** 7 of 8 runs passed through the scripts. `tb_tpu_core` N=4 could not be re-run in its usual folder because an xsim GUI window that was already open at the start of this session holds `sim/work/tb_tpu_core_N4`. Run in a separate folder, it passes (719 checks). That RTL and testbench are unchanged since milestone 1.
- **Python self-checks:**
  - requant self-test: 22 012 cases, 0 errors
  - `export_hex` read-back through the controller model: 0 mismatches at N = 4 and N = 8
  - `build_all.py` is reproducible: the `.hex` checksums are identical after a re-run
- **Synthesis detail:** all 16 DSPs are in the requant multipliers (4 lanes × 4); the INT8 PE multipliers use LUTs.

## 4. Decisions and notes
- The `.hex` files are flat in `mem/`, with N in the name, because both Vivado flows copy them into one sim directory.
  The plan's `sim/vectors/` location was merged into `mem/`.
- The input scale is fixed at 1/128 (the sensor code is the INT8 input). Quantisation is symmetric and per-tensor, with max calibration.
- **Dying ReLU:** 2 of 16 hidden neurons are dead (their weights are 0). Starting b1 at 0.1 reduced this from 4. It is noted in the docs as a viva point.
- **N = 8 trace:** right after power-up the trace contains X data in slots whose valid bit is 0 (uninitialised act RAM read into the skew buffer). This is harmless; the visualiser maps X to 0. FPGA BRAM powers up at 0.

## 5. Plan for the next prompt (prompt 3: hardware wrapper, UART, board files)
Goal: a bitstream that classifies gestures sent over UART. It should first be testable from a PC (so the hardware works before the ESP32 firmware exists).

1. `rtl/io/sync_2ff.sv`, `rtl/io/debounce.sv` (button debounce + one-shot pulse).
2. `rtl/io/uart_rx.sv`, `rtl/io/uart_tx.sv`: parameters `CLK_HZ` and `BAUD` (115200), 8N1, double-flop synchroniser, mid-bit sampling.
3. `rtl/io/host_if.sv`: a packet protocol.
   - **Request:** `0xA5` followed by 16 input bytes. The host interface writes the `SEL_ACT` words and pulses `start`.
   - **Response:** `0x5A`, class, score, logits[0..4], cycles (16-bit), then an XOR checksum.
   - Optional command `0xA6`: read the performance counters.
4. `rtl/core/argmax_stream.sv`: tree or pipelined compare (timing fix for 100 MHz). Re-run all 8 tests.
5. `rtl/tpu_top.sv`, board-agnostic:
   - inputs: clk, reset button, UART
   - LEDs = `pe_active` + done + class
   - step mode: a switch plus a debounced step button producing `en` pulses
   - `tpu_core` with the trained `INIT_FILE`s
6. `boards/basys3/basys3_top.sv` + `basys3.xdc` (100 MHz clock, USB-UART pins, LEDs, buttons, a Pmod header for the ESP32), plus `vivado/build_bitstream.tcl`.
7. `tb/tb_tpu_top.sv`: a UART bus-functional model sends test gestures as real serial frames and checks the response bytes against `test_golden.hex`.
8. `python/host_uart.py` (adds pyserial): send test vectors to the board over its USB-UART and compare with golden. This is a PC-only hardware test.
9. Synthesis, implementation and timing report. Update the docs and add `vivaprep2.md`.

**Before prompt 3, please find out:** the lab FPGA board model (it decides the XDC and the clock), whether the board has a USB-UART,
and which header pins can go to the ESP32 (3.3 V).

**Later prompts:**
- **Prompt 4:** ESP32 firmware.
  - Sensing: HC-SR04 at 20 Hz, sliding 16-sample window, UART protocol.
  - Displays: SSD1306 OLED (gesture icon + logit bars), I2C LCD (cycles, µs, accuracy stats).
  - A C version of the network on the ESP32, to compare CPU and TPU latency.
  - A recording mode for real data, plus a real-data fine-tune.
- **Prompt 5:** demo polish, report figures, final docs, video.

## 6. How to resume
- **Same conversation:** `cd` into the repo, then `claude --continue` (or `claude --resume` and pick it from the list).
- **Fresh session:** `CLAUDE.md` loads automatically. Then say: *"Read logs/log2.md and start the next-prompt plan."*
