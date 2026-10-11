# Viva Prep 1: GestureTPU (ELP305 Computer Architecture)

> How to use this: cover the answer and say your own answer out loud first, then compare.
> Answers are kept short on purpose, so speak them, don't recite them. ⭐ = very likely to be asked.
> The details behind every answer are in `TPU_explained.md` (concepts) and `architecture_vivado.md` (files, running).

---

## 0. Numbers to have at your fingertips

| What | Value |
|---|---|
| Network | 16 → 16 (ReLU) → 5 classes (padded to 8) |
| Classes | IDLE, HOLD, PUSH, PULL, WAVE |
| Input | 16 HC-SR04 samples @ 20 Hz = 0.8 s window, 1 LSB = 0.5 cm, 127 = no echo |
| MACs per inference | 336 real (384 incl. padding) |
| Array | N × N, N = 4 default (8 also tested), weight-stationary |
| Latency | **345 cycles (N=4)**, 168 cycles (N=8). 3.45 µs @ 100 MHz, 6.9 µs @ 50 MHz |
| MXU latency | 2N − 1 = 7 cycles; weight load N + 1 = 5 cycles; per input tile 3N + 1 = 13 cycles |
| PE utilisation | 7.0 % (N=4), 3.6 % (N=8), batch 1 |
| Accuracy | float 97.9 %, INT8 97.8 % (1000 synthetic test gestures) |
| Requant layer 1 / 2 | m0 = 1 582 657 881, shift 38 / m0 = 1 283 218 010, shift 37 |
| Resources (Basys 3, N=4) | ~3.3 k LUT, 1.2 k FF, 16 DSP, 4 BRAM; meets 50 MHz, not 100 MHz |
| Verification | 8 regression runs; 12 000 checks in the trained-network test, all bit-exact with Python |

---

## A. Basics: TPU, systolic arrays, why

**A1. ⭐ What is a TPU, and how is yours one?**
A Tensor Processing Unit is an accelerator specialised for the matrix multiplications in neural networks. Google's TPU v1 is a 256×256
systolic array of INT8 MACs. Ours is the same architecture in miniature: an N×N INT8 weight-stationary systolic array with
accumulators, a requantisation/ReLU unit, on-chip buffers and a controller. It runs a real (small) network end to end.

**A2. ⭐ What is a systolic array?**
A grid of identical processing elements that pass data to their neighbours on every clock beat, like a heart pumping blood (hence "systolic").
Each PE does one small operation (a MAC) and forwards its operands. Communication is purely local, with no shared bus.

**A3. Why are systolic arrays efficient?**
Data reuse. Each input value is read from memory once but used by N PEs as it travels along a row, and each weight is used for every
input that passes it. Memory accesses cost far more energy than MACs, so cutting them is the main win. Local wires also allow high clock rates and easy scaling.

**A4. CPU vs GPU vs TPU in one sentence each?**
A CPU is flexible, with high control overhead per operation. A GPU has thousands of threads, good for parallel float maths. A TPU is a fixed-function
matrix engine with almost no control per MAC and an INT8 datapath, so it gets the most operations per joule for inference.

**A5. Why do neural networks map so well onto matrix hardware?**
A fully connected layer is `y = x·W + b`, a vector-matrix product. Convolutions can also be rewritten as matrix multiplies. So more than 90 % of the work is MACs.

**A6. What does Google's TPU v1 look like?**
256×256 = 65 536 8-bit MACs at 700 MHz (about 92 TOPS), weight-stationary, 24 MiB unified buffer plus 4 MiB accumulators, a PCIe card,
inference only (ISCA 2017 paper, in datacentres since 2015).

**A7. What is an "Edge AI" accelerator, and why does it matter here?**
It runs inference next to the sensor instead of in the cloud: low latency, no network needed, privacy, low power. Our gesture classifier is
a tiny edge-AI example: sensor → TPU → answer locally.

---

## B. Dataflow and microarchitecture

**B1. ⭐ What does "weight-stationary" mean?**
Each PE holds one weight (PE[k][n] = W[k][n]) for the whole time a tile is used. Activations move right, partial sums move down.
The alternatives are output-stationary (sums stay in place) and input-stationary (activations stay in place).

**B2. Why did you choose weight-stationary?**
For inference the weights are constant, and it is the TPU v1 dataflow, so it is well documented. Each tile is loaded once and every
input that streams through reuses it. It also makes a clean, explainable wave.

**B3. ⭐ What does one PE compute?**
`psum_out <= psum_in + a_in × w` and `a_out <= a_in`, both registered (1-cycle latency). It is INT8 × INT8 into a 32-bit sum.
It also has a weight register loaded by shifting down the column, a valid bit and an `active` flag.

**B4. ⭐ Why do you need the skew buffer?**
The partial sum takes 1 cycle per row to fall down a column. For x[k] to meet the partial sum that already contains rows 0..k−1, it must
enter row k exactly k cycles after x[0] entered row 0. The skew buffer delays lane k by k cycles.

**B5. And the de-skew buffer?**
Column n finishes n cycles after column 0. Delaying column n by N−1−n cycles realigns all N outputs into one vector.

**B6. ⭐ What is the latency of your MXU, and why?**
2N − 1 cycles. The last input enters N−1 cycles late, then it needs N rows to fall through, and de-skew aligns everything to the last column.
For N = 4 that is 7 cycles. Throughput is still one vector per cycle (pipelined).

**B7. How are weights loaded?**
`w_load` is held for N cycles, and each PE copies the weight from the PE above. Rows are presented bottom-first (row N−1 first), so after
N shifts row r sits in PE row r. With 1 cycle of RAM read latency the load takes N + 1 cycles.

**B8. Why 32-bit accumulators for 8-bit data?**
One product is 16 bits. Summing K of them needs 16 + log2(K) bits. 32 bits leaves plenty of headroom (our worst case is ≈ 2^18) and matches the TPU and TFLite.

**B9. What is the accumulator module for, if the PEs already add?**
The array only sums N inputs (one tile). A 16-input layer needs 4 tiles, and the accumulator adds the 4 partial results.

**B10. ⭐ How do you run a 16×16 layer on a 4×4 array?**
Tiling. Cut W into 4×4 tiles (k_tiles = 4, m_tiles = 4, 16 tiles). For each output tile: clear the accumulators, then for each input tile
load the weights, stream 4 inputs, accumulate. Then requantise and write 4 outputs. The controller is this loop nest in hardware.

**B11. Does the order of tile accumulation change the answer?**
No. Integer addition is exact and associative, and the 32-bit accumulator cannot overflow for this network. So tiled hardware and one-shot
Python give identical bits. (Floating-point addition is not associative.)

**B12. What is the ping-pong activation buffer?**
Two banks. Layer L reads bank L%2 and writes bank (L+1)%2, so a layer never overwrites its own inputs and no copying is needed.
The final layer's results end up in bank num_layers%2.

**B13. Why synchronous-read memories?**
FPGA block RAM has a registered read (data the cycle after the address). Coding `sync_ram` that way lets Vivado infer BRAM with no vendor primitives,
so the design stays portable. The controller accounts for the 1-cycle latency.

**B14. What is in a layer descriptor?**
79 bits: k_tiles, m_tiles, w_base, b_base, m0, shift, relu. The controller is generic: any network of up to 4 layers that fits the
memories just needs different descriptors and weights. No RTL change is needed.

**B15. ⭐ Explain your controller FSM.**
IDLE → LAYER (latch descriptor) → TILE (clear acc) → WLOAD (N+1) → XSTREAM (1) → WAITY (2N−1, then acc += y), looping over input tiles.
Then REQ → RQWAIT (3-cycle requant, write-back, argmax on the last layer), looping over output tiles and then layers, then DONE.
It only produces addresses and strobes: a pure control/datapath split.

**B16. How is the final class computed?**
`argmax_stream` keeps a running maximum over the final layer's outputs as they arrive N at a time. It ignores padding indices
(≥ num_classes), and ties go to the lowest index.

**B17. Why pad the output layer from 5 to 8?**
So that M is a multiple of N (4 or 8) and the layer tiles cleanly. The padded weights and biases are zero, so the padded logits are always 0, and
argmax ignores them anyway via `num_classes`.

**B18. What does the config bus do?**
One write port with a 2-bit select (weight / bias / activation / layer table), an address and data. The testbench uses it now, and the UART host
interface will use it later. The network can also be preloaded with `INIT_FILE`s.

---

## C. Quantisation and arithmetic

**C1. ⭐ What is quantisation?**
Representing real numbers as integers times a scale, `r ≈ s·q`. We use INT8 for weights and activations and INT32 for biases and accumulators.

**C2. ⭐ Why INT8 instead of float?**
An INT8 multiply costs about 0.2 pJ vs 3.7 pJ for FP32 (Horowitz, 45 nm), so roughly 18× less energy and much less area. It needs 4× less memory
and bandwidth and maps onto one FPGA DSP slice. Accuracy loss for us: 97.9 % → 97.8 %.

**C3. Symmetric vs asymmetric quantisation? Which did you use?**
Symmetric: zero maps to integer 0, with no zero-point, so the hardware is simpler (no zero-point correction terms). Asymmetric adds a zero-point
for better range use on skewed data. We used symmetric, per-tensor.

**C4. How did you choose the scales?**
Weights: max |W| / 127. Activations: the maximum value seen on the training set / 127 ("max calibration"). Input: fixed 1/128 because the sensor code is already 0..127.

**C5. ⭐ Why is the bias INT32 and not INT8?**
It is added to the accumulator, so it must be on the accumulator's scale `s_x·s_w`: `b_q = round(b / (s_x·s_w))`. That scale is tiny, so
the integers are large (e.g. 12 659) and need 32 bits.

**C6. ⭐ What is requantisation, and why is it needed?**
The accumulator is INT32 on scale s_acc, but the next layer needs INT8 on scale s_out. We multiply by M = s_acc/s_out (< 1), round, and clamp
to INT8. Without it, values would overflow INT8 or lose all precision.

**C7. ⭐ How do you multiply by a real number M without floating point?**
Write M ≈ m0 / 2^shift with m0 a 31-bit integer (in [2^30, 2^31)). Then `q = (sum × m0 + 2^(shift−1)) >> shift`. That is one integer
multiply and one shift. For layer 1, M = 0.0057577 ≈ 1 582 657 881 / 2^38 (relative error ~1e-10). This is the TFLite / gemmlowp approach.

**C8. Why add 2^(shift−1) before shifting?**
A right shift alone is floor (rounding toward −∞). Adding half of the divisor first makes it round-half-up, which halves the average error and removes bias.

**C9. Why is your product 66 bits?**
sum = acc + bias is 33 bits signed and m0 is 32 bits unsigned (33 bits as a signed number), so the product needs 66 bits. That makes overflow impossible for any inputs.

**C10. What is saturation, and why not let it wrap?**
Clamp to [−128, 127]. Wrapping would turn +130 into −126, a huge sign flip. Saturating gives the nearest representable value.

**C11. How is ReLU implemented in hardware?**
After the clamp, `if (q < 0) q = 0`: one comparator (just the sign bit) and a mux, enabled by the layer's relu flag.

**C12. Does argmax need softmax?**
No. Softmax is monotonic, so the largest logit is also the largest probability. Softmax is only used in training (cross-entropy loss).

**C13. Why did accuracy barely drop after quantisation?**
The network is small and well-conditioned, weights use the full INT8 range per layer, the requant multiplier has ~31-bit precision, and
rounding is unbiased. 99.7 % of predictions are identical to the float model.

**C14. What is post-training quantisation vs quantisation-aware training?**
PTQ (ours) quantises a trained float model using calibration data. QAT simulates quantisation during training so the network adapts to
it. QAT is better for tiny bit-widths or hard models; PTQ was enough here.

**C15. Per-tensor vs per-channel scales?**
Per-channel gives each output neuron its own weight scale, which is more accurate but needs an m0/shift per output column. We used per-tensor
(one m0/shift per layer) for simpler hardware; extending the bias word to carry per-column m0 is possible.

---

## D. Verification

**D1. ⭐ How do you know your hardware is correct?**
Self-checking testbenches compare every output **bit-exactly** against independent reference models:
1. a SystemVerilog reference with 128-bit maths, for random networks
2. a Python integer golden model, for the trained network (1000 gestures × 8 logits + class + score)

The tests go bottom-up: PE → requant → MXU → full core → trained core. `run_all.ps1` must print "ALL 8 RUNS PASSED".

**D2. What is a golden model?**
A trusted, simple implementation of the same function (here: Python with unbounded integers) that the RTL is compared against. It is written
independently, so the same bug cannot hide in both.

**D3. ⭐ What does "bit-exact" mean, and why insist on it?**
Every output bit is identical, not "within tolerance". The hardware is integer-only, so there is no excuse for any difference, and any mismatch is a
real bug (wrong rounding, order, sign extension, …).

**D4. How do you know your tests can actually find bugs?**
Fault injection. We deliberately reversed the weight-load order, and separately changed the rounding constant by 1 LSB. Both were caught
immediately by the system test.

**D5. What corner cases did you test in the requantiser?**
shift = 0; saturation both ways; negative .5 rounding (−2.5 → −2); ReLU on/off; INT32 extremes with m0 = 2^32−1 (no overflow); m0 = 0;
plus 5000 random cases streamed with bubbles; and the 3-cycle latency.

**D6. How did you test the clock-enable / single-step mode?**
Some inferences run with `en` randomly toggling. The results and the cycle counts must be identical to free-running mode.

**D7. How do you know the .hex files have the right layout?**
`export_hex.py` reads them back and replays the controller's exact loop nest and addresses in Python (0 mismatches on 1000 vectors at N = 4 and 8).
Then the RTL itself, loaded from those files, matches Python bit-for-bit.

**D8. Why random testing as well as directed?**
Directed tests cover the corners you thought of; random tests find the ones you didn't. Both are self-checking against the reference.

**D9. Any simulator quirk you hit?**
In xsim, passing a queue's `pop_front()` result directly into a wider function argument gave garbage upper bits. We pop into a local variable first.
We also hit the Windows `.bat` command-line splitting `N=4` at `=`, fixed with an options file.

---

## E. Performance and design trade-offs

**E1. ⭐ Your PE utilisation is only 7 %. Isn't that bad?**
It is expected for batch-1 inference on a weight-stationary array. Per tile, the array does N² MACs but spends N+1 cycles loading, 1 streaming
and 2N−1 draining: utilisation ≈ 1/(3N+1) ≈ 7.7 % for N = 4. Real TPUs fix this by batching many inputs per weight load and by double-buffering weights.
For us, 3.45 µs per gesture is about 230 000× faster than the 0.8 s window, so clarity was the right trade-off.

**E2. ⭐ How would you improve throughput?**
* **Batching:** utilisation ≈ B/(B+3N), so B = 16 gives about 57 %. Our MXU already accepts one vector per cycle.
* **Weight double-buffering:** load the next tile into shadow registers while computing, which hides the N+1 load cycles.
* **Overlap requant with the next tile's load.**
* **A tree argmax,** for 100 MHz.

**E3. Why does N = 8 have lower utilisation than N = 4?**
Fill and drain grow with N (3N+1 cycles per tile) but there is still only one vector per tile, so 1/25 vs 1/13. Bigger arrays only pay off with batching or large layers.

**E4. Why is N = 8 faster overall then?**
Fewer tiles (6 instead of 24), so less total overhead. 168 vs 345 cycles. It costs 4× the PEs and DSPs.

**E5. ⭐ What limits your clock frequency?**
The serial comparator chain in `argmax_stream`: each lane compares against the previous lane's winner, which gives 15 logic levels. It meets 50 MHz,
not 100 MHz. Fix: a 2-level tree comparison or pipelining it, or simply run at 50 MHz.

**E6. How many DSP slices, and why 16?**
16 for N = 4, and **all 16 are in the requantisers**: 4 lanes × 4 DSP48s each, because a 33 × 32-bit multiply is wider than one DSP's 25 × 18 multiplier.
The 16 INT8 × INT8 PE multipliers were built from LUTs (the array uses about 1.1 k LUTs), since they are small. (Checked in the hierarchical
utilisation report.) A follow-up point: the "TPU" maths is cheap, while the 32-bit scaling is the expensive part, which is why some designs
use a shorter m0 (16-bit).

**E7. Peak throughput of your array?**
N² MACs/cycle = 16 MAC/cycle. At 100 MHz that is 1.6 GMAC/s = 3.2 GOPS peak. Achieved: 384 MACs / 345 cycles ≈ 1.1 MAC/cycle.

**E8. Why a clock enable instead of clock gating?**
Gating an FPGA clock with logic causes glitches and skew. A clock enable is the safe, synthesisable way to freeze or single-step the design,
and FPGA flip-flops have a dedicated CE pin.

**E9. Why synchronous active-high reset?**
It is the Xilinx-recommended style (it maps to the FF's synchronous set/reset, avoids async timing issues), and it is consistent across all modules.

**E10. What would change for a bigger network (e.g. CNN)?**
More/larger memories, im2col or a convolution address generator in the controller, more layer descriptors, possibly batching. The PE array
itself would not change; that is the point of a generic matrix engine.

---

## F. Application, data and training

**F1. ⭐ Why ultrasonic gestures?**
Simple, cheap sensor (HC-SR04), visually clear demo, naturally 1-D time series (16 samples), fits a tiny MLP. It lets the TPU be 80 % of the project.

**F2. ⭐ What is the difference between IDLE and HOLD?**
IDLE = no hand (no echo → 127, or a far wall). HOLD = a hand held still at 8–40 cm: a flat but near level. The level separates them.

**F3. How is the sensor reading turned into an input?**
Distance = echo time × 0.0343 / 2 cm. Code = round(distance / 0.5 cm), clamped to 0..127, and no echo = 127. 16 consecutive codes at 20 Hz form one input.

**F4. Why synthetic data?**
It removes data-collection risk and gives unlimited, labelled, balanced data with controlled variation (speed, level, tremor, dropouts, spurious
echoes). Real recordings can fine-tune it later. Limitation: the real sensor may differ, which is the domain gap.

**F5. Why an MLP and not a CNN or RNN?**
16 inputs and 5 classes: an MLP gets 97.9 % and maps directly onto matrix multiplies. A 1-D CNN would also map (via im2col) but adds controller complexity.

**F6. How did you train it?**
Numpy only: He initialisation, ReLU, softmax cross-entropy, back-propagation by hand, Adam (lr 0.01 with step decay), 200 epochs, small L2
weight decay. 5000 training and 1000 test windows.

**F7. Which gestures get confused?**
PUSH/PULL with small or slow movement vs HOLD (a slowly moving hand looks almost still), and a few IDLE vs WAVE (short blips vs spurious echoes). See the confusion matrix.

**F8. What are "dead neurons"?**
Hidden neurons whose ReLU output is 0 for every input. Their gradient is 0, so they never recover, and weight decay drives their weights to 0. We have 2.
A slightly positive initial bias reduced them. They cost nothing extra in hardware.

**F9. Is the test set accuracy trustworthy?**
It is a separate random draw (a different seed) from the training set. But it is synthetic, so the real-world accuracy must be measured with real recordings in the hardware milestone.

---

## G. FPGA, tools and implementation

**G1. How do you run the simulation?**
`powershell -ExecutionPolicy Bypass -File sim\run_all.ps1` (xvlog → xelab → xsim for every testbench) or the Vivado GUI project from
`vivado/create_project.tcl` → Run Behavioral Simulation.

**G2. How does the trained network get into the hardware?**
`export_hex.py` writes `mem/*.hex`. The `tpu_core` parameters `W_INIT_FILE / B_INIT_FILE / LT_INIT_FILE` make the memories `$readmemh` them at
time 0. In synthesis these become BRAM initial contents in the bitstream.

**G3. Why no vendor IP or primitives?**
The lab board is unknown, so pure RTL keeps it portable to any FPGA (or even an ASIC flow). Vivado infers BRAM and DSPs from plain code.

**G4. What is the role of the ESP32?**
The peripherals only (20 % of the project): read the HC-SR04, build the 16-sample window, send it over UART, display the result on an OLED and LCD.
All peripheral drivers stay out of the RTL.

**G5. What are the next hardware steps?**
UART RX/TX and a host-interface packet protocol, a board top level with constraints (XDC), step-mode button debounce, LEDs showing `pe_active`,
ESP32 firmware, and possibly the tree argmax for 100 MHz.

**G6. How big is the design on the FPGA?**
N = 4 on Basys 3: about 16 % LUTs, 3 % FFs, 18 % DSPs, 8 % BRAM. Lots of headroom, so N = 8 would also fit.

---

## H. "Gotcha" and follow-up questions

**H1. If I change one weight in the hex file, what happens?**
Nothing breaks structurally, but the outputs change. `tb_tpu_core_trained` would then report mismatches against `test_golden.hex`, because the golden
file was generated from the original weights. You must regenerate both with `build_all.py`.

**H2. What happens if the accumulator overflowed?**
It would wrap (two's complement) and give a wrong result. That is impossible here: the bound is 16 × 128 × 127 ≈ 2^18 ≪ 2^31. For bigger K you would check
`K × 2^14 < 2^31`, i.e. K < 131 072.

**H3. Can your TPU run a different network without new RTL?**
Yes, if it has up to 4 layers, its dimensions are multiples of N, and it fits the memories (1024 weight words, 64 bias words, 64 activation words per bank).
You only need new descriptors, weights and biases.

**H4. Why is the score (class_score) not a probability?**
It is the winning INT8 logit (a scaled log-odds-like value). A probability would need softmax (exponentials), which is not needed for the decision.

**H5. Why is `done_o` held until the next start instead of a pulse?**
So a slow host (UART, or a single-stepping human) cannot miss it. It clears when the next `start` is accepted.

**H6. What is the difference between latency and throughput here?**
Latency is the time for one gesture (345 cycles). Throughput is gestures per second. Without batching, throughput = 1/latency. With pipelining
or batching, throughput can rise without changing latency.

**H7. Where exactly is the "intelligence" in the chip?**
Nowhere special: it is in the numbers (weights). The hardware is a generic matrix engine. Change the weights and the same silicon recognises different gestures.

**H8. What would you do differently with more time?**
Batching plus weight double-buffering for utilisation, a tree argmax for 100 MHz, per-channel quantisation, real sensor data and fine-tuning,
an AXI interface for a Zynq board, and a 1-D CNN.

**H9. What did you personally learn?**
Prepare your own honest answer: systolic dataflow and timing, why integers and quantisation, bit-exact verification against a golden model,
the control/datapath split, and the performance trade-offs (batching, utilisation).
