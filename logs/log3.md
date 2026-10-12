# Session log 3 (2026-10-12): simulation dashboard

## 1. Goal
The user asked for "a dashboard to see how the TPU is working in simulation, generate inputs and see the output, and get stats
like how much time it took and how accurate it is".

Choices (asked up front):
- **Form:** a local web page in the browser.
- **Engine:** both. The Python golden model gives an instant preview, and a "Run on TPU" button runs the real RTL in xsim with a bit-exact check.
- **Features:**
  - input generator and editor
  - animated array replay
  - batch accuracy and stats
  - N=4 vs N=8 comparison

## 2. Built
| Area | Files |
|---|---|
| Git | the milestone-2 state was committed first on branch `dashboard` (`24d5bac`); at the end everything was merged into `main` and pushed |
| TB | `tb/tb_tpu_core_trained.sv` changes (the regression output text is unchanged):<br>• writes `results.csv` (one row per vector: RTL logits, class, score, cycles, active PE-cycles, tiles, stalled, match)<br>• label `0xFE` means unlabelled: still checked bit-exact, but excluded from accuracy and the confusion matrix |
| RTL engine | `python/tpu_sim_runner.py`:<br>• compiles once per N into `sim/work/dashboard_N<N>/`, cache keyed on a sha1 of the RTL/TB sources<br>• each run: write `test_vectors.hex` + `test_golden.hex`, run xsim, parse the log, `results.csv` and `pe_trace.csv`<br>• on timeout it kills the whole process tree, so no `xsimk.exe` is left behind<br>• also has a CLI |
| Server | `python/dashboard_server.py`:<br>• stdlib HTTP server on 127.0.0.1:8305 with a JSON API (status, model, generate, predict, run, batch, trace, last, compile)<br>• background warm-up compile at start-up<br>• checks that `mem/*.hex` matches the model, using `export_hex.emulate_tpu`<br>• options `--selftest`, `--python-only`, `--no-browser` |
| Web UI | `dashboard/index.html`, `style.css`, `js/{api,charts,editor,array_view,app}.js`:<br>• vanilla JS + SVG/canvas, works offline, dark theme from the dataviz palette<br>• `?demo=1[&n=8]` runs every panel automatically |
| Shared constants | `gtpu_common.py`: `UNLABELLED`, `NO_ENTRY`, `TB_MAX_VEC`, `CLOCKS_MHZ`, `DASH_PORT`, and `STATE_NAMES`/`STATE_TEXT` (moved here from `visualize_wavefront.py`) |
| Docs | `architecture_vivado.md` (new §9.7 Dashboard, repo tree, troubleshooting), `CLAUDE.md`, `docs/figures/dashboard.png` |

## 3. Verified
- `sim\run_all.ps1` → **ALL 8 RUNS PASSED**. The trained TB still prints 978/1000, 345 / 168 cycles and 7.0 / 3.6 %.
- **`results.csv`:** 1000 rows, `match=1` everywhere, 100 stalled rows, every row at 345 cycles, negative logits present.
- **Runner CLI:**
  - The first run compiled in 6.2 s and ran xsim in 4.2 s for 100 vectors; the next run used the cached snapshot (xsim alone about 3.9 s, even for one vector).
  - `--unlabelled` passes.
  - `--timeout 1` fails cleanly and leaves no `xsimk.exe` behind.
- **`dashboard_server.py --selftest`:** PASSED, 25 checks.
  - Static files are served with the correct MIME types, and path traversal is blocked.
  - The golden model equals `test_golden.hex`, generate works for every class and noise level, and bad input is rejected.
  - `/api/run` at N=4 and N=8 is bit-exact, with 345/168 cycles and 24/6 tiles.
  - Every MAC in the trace obeys Σ = Σ_above + a·w, and the logits written back in the trace equal the RTL logits.
  - Both arrays give the same logits.
  - An RTL batch of 100 gives RTL == golden 100/100 and accuracy equal to golden.
  - A noisy synthetic batch at N=8 matches 50/50, and a hand-drawn unlabelled input passes.
- **Headless Chrome screenshots** of `?demo=1` (N=4 and N=8) and of Python-only mode: every panel renders.
  Layout fixes after the first look: grid size and row labels, logits table width, editor band label.

## 4. Notes
- In headless Chrome (virtual time) the stopwatches read "done in 0.0 s"; in a real browser they show real seconds.
- One xsim run costs about 3–4 s of fixed start-up even for a single input. A batch of 1000 takes about 6 s, so use batches for statistics.
- The dashboard and `run_all.ps1` use different work directories (`dashboard_N*` vs `tb_tpu_core_trained_N*`), so they don't clash.

## 5. Plan for the next prompt (unchanged: prompt 3, UART + board files; see log2.md §5)
1. UART RX/TX, `host_if` packet protocol, board-agnostic `tpu_top` with step mode and LEDs.
2. Tree argmax for 100 MHz.
3. `boards/basys3/` top + XDC + bitstream script; `tb_tpu_top` end-to-end UART test.
4. `python/host_uart.py` (pyserial). **Dashboard tie-in:** add an `engine="fpga"` path in `dashboard_server.py` that sends the
   same inputs to the real board, so the dashboard compares RTL simulation, Python and the FPGA side by side.

Before prompt 3 the user should find out the lab board model, whether it has a USB-UART, and the free 3.3 V header pins.

## 6. How to resume
`claude --continue` in the repo, or in a fresh session say: *"Read logs/log3.md and start the next-prompt plan."*
Everything was committed, fast-forwarded into `main` and pushed to GitHub at the end of this session.
