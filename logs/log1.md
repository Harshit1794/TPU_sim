# Session log 1 (2026-09-25 → 2026-10-06): kickoff, ideation, simulation core

## 1. Ideation and decisions
**Starting point:** proposal for a parameterised 4×4/8×8 INT8 systolic array with MAC PEs, buffers, a software reference, and an optional AXI4-Lite wrapper.

**Options discussed:**
- IMU gesture recognition
- 8×8 digits → thermal camera
- vibration / ECG anomaly detection
- pure accelerator + visualiser
- later re-scoped (user has only about 2–3 weeks; the TPU must be the main ~80 % of the work, peripherals only ~20 %):
  - "Neural Radar" (ultrasonic + servo)
  - digit TPU + IR remote
  - line-follower brain
  - ultrasonic hand gestures

**Chosen:**

| Decision | Choice | Why |
|---|---|---|
| Application | **Ultrasonic hand gestures, 5 classes: IDLE / HOLD / PUSH / PULL / WAVE** | user's pick; simple sensor, visual demo |
| IDLE vs HOLD | IDLE = no hand (flat at max distance); HOLD = hand steady at 8–40 cm (flat at a near level) | separable by level |
| Network | 16 samples → 16 (ReLU) → 5 (padded to 8) | all dims multiples of 4 → clean tiling |
| Training data | synthetic gesture generator first (Python), optional real ESP32 recordings later | removes data-collection risk |
| Dataflow | **weight-stationary** (TPU v1 style) | fits batch-1 sensor inference, good report story |
| Array | parameter N, default 4 (also tested 8) | |
| Peripherals | ESP32 does sensor + OLED + I2C LCD; FPGA ↔ ESP32 over UART (3.3 V) | keeps RTL = TPU only |
| Board | lab board, model unknown → board-agnostic RTL, Basys 3 default | |
| Interface | plain UART (AXI4-Lite dropped) | portable, no Zynq needed |
| Toolchain | Vivado 2025.1 xsim, scripted + GUI project | user knows Vivado |

## 2. Built and verified this session
- **RTL** (`rtl/`): `tpu_pkg`, `pe`, `systolic_array`, `skew_buffer`, `deskew_buffer`, `matmul_unit`, `accumulator`,
  `requant_relu`, `argmax_stream`, `sync_ram`, `act_buffer`, `layer_table`, `perf_counters`, `tpu_controller`, `tpu_core`.
- **Testbenches** (`tb/`): `tpu_ref_pkg` (independent reference), `tb_pe`, `tb_requant_relu`, `tb_matmul_unit`, `tb_tpu_core`.
- **Flow:** `sim/run_sim.ps1`, `sim/run_all.ps1`, `sim/rtl_files.f`, xsim tcl scripts, `vivado/create_project.tcl`.
- **Docs:** `architecture_vivado.md`, `CLAUDE.md`, this log.

**Results:**
- `run_all.ps1` → **ALL 6 RUNS PASSED** (tb_pe, tb_requant_relu, tb_matmul_unit N=4/8, tb_tpu_core N=4/8).
- The GUI-project flow was also verified (Behavioral Simulation of `tb_tpu_core` N=4 and `tb_matmul_unit` N=8).
- One inference takes **345 cycles at N=4** (3.45 µs @ 100 MHz) and **168 at N=8**. PE utilisation is 7.0 % / 3.6 % (batch-1, weight-load dominated, a report talking point).
- Fault injection confirmed the tests catch a wrong weight order and a 1-LSB rounding error.
- Out-of-context synthesis (Basys 3) uses 3.3k LUT, 1.2k FF, 16 DSP and 4 BRAM. It meets 50 MHz; 100 MHz fails because of the serial `argmax_stream` chain.

**Issues hit and fixed:**
- xelab `.bat` splitting `N=4` (fixed with an options file)
- Tcl backslash paths
- xsim queue-argument quirk
- `NoDefaultCurrentDirectoryInExePath` breaking project-mode simulation (sandbox env only; documented)

## 3. Plan for the next prompt (prompt 2: Python golden model + trained network)
Goal: replace random weights with a **trained, quantised gesture network** and prove RTL == Python bit-for-bit.

1. `python/requirements.txt`: numpy, matplotlib (pyserial later). Install: `python -m pip install -r python/requirements.txt`.
2. `python/gesture_synth.py`: synthetic 16-sample distance windows for IDLE/HOLD/PUSH/PULL/WAVE, with randomised
   level, speed, timing offset, tremor noise and HC-SR04 dropout glitches. INT8 mapping: 0.5 cm units, clamp 0..127.
   Writes `data/synthetic/{train,test}.npz`, plus a plot of examples per class.
3. `python/train_mlp.py`: numpy-only 16→16→5 MLP (softmax cross-entropy, Adam). Report float accuracy + confusion matrix.
4. `python/quantize.py`: post-training INT8 quantisation:
   - symmetric per-tensor weights
   - INT32 biases
   - per-layer `m0`/`shift`, using the exact requant formula of `architecture_vivado.md` §6
   - pad the output layer to 8
5. `python/golden_model.py`: integer-only inference, bit-exact with `tpu_ref_pkg::requant_ref`. Report INT8 accuracy vs float.
6. `python/export_hex.py`: write `mem/weights.hex`, `mem/biases.hex`, `mem/layers.hex` (weight/bias/descriptor layout of §6),
   plus `sim/vectors/test_inputs.hex` and `expected_outputs.hex`.
7. `tb/tb_tpu_core_trained.sv`: `tpu_core` with `W_INIT_FILE/B_INIT_FILE/LT_INIT_FILE`. It runs the whole test set, checks every
   output against Python's expected file, and prints accuracy and a confusion matrix. Add it to `run_all.ps1`.
8. `python/visualize_wavefront.py`: turn `pe_activity.csv` into an animated GIF/MP4 of the systolic wave (for slides and the sim demo).
9. Optional if time allows: the tree `argmax_stream` (timing fix for 100 MHz).

**Later prompts:**
- **Prompt 3:** `uart_rx`, `uart_tx`, `host_if` (packet `0xA5 + 16 B` in → `0x5A + class + 5 logits + cycles` out),
  board-agnostic `tpu_top`, step-mode/debounce, `boards/basys3/` top + XDC, `tb_top` end-to-end UART test.
- **Prompt 4:** ESP32 firmware (HC-SR04 sliding window, UART link, SSD1306 OLED graphics, I2C LCD stats, CPU-vs-TPU timing),
  board bring-up, optional real-data fine-tune.
- **Prompt 5:** demo polish, report figures, final docs and video.

## 4. How to resume
- **Same conversation:** `cd` into the repo, then `claude --continue` (latest session in this folder) or `claude --resume` (pick from a list).
- **Fresh session:** Claude reads `CLAUDE.md` automatically. Then say: *"Read logs/log1.md and start the next-prompt plan."*
