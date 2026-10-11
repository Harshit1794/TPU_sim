# GestureTPU Explained: From a Hand Wave to an Answer

> **Who this is for:** you, the person who has to present and defend this project.
> It starts from "what is a TPU at all?" and ends with the exact numbers the chip produces in the simulation.
> Every number in this document comes from our own design, trained network and RTL simulation, not from a textbook.
>
> **Companion documents**
> * `architecture_vivado.md`: file-by-file reference and how to run and verify things in Vivado.
> * `vivaprep1.md`: viva questions with answers.
> * Animations: `docs/figures/wavefront_detail_N4.gif`, `docs/figures/wavefront_overview_N4.gif`.

---

## Contents

0. [The whole story on one page](#0-the-whole-story-on-one-page)
1. [What is a TPU?](#1-what-is-a-tpu)
2. [Our system: the big picture](#2-our-system-the-big-picture)
3. [The application and the neural network](#3-the-application-and-the-neural-network)
4. [Turning real numbers into integers (quantisation)](#4-turning-real-numbers-into-integers-quantisation)
5. [Inside the chip: architecture overview](#5-inside-the-chip-architecture-overview)
6. [Step 1: getting data in (memories and the config bus)](#6-step-1-getting-data-in-memories-and-the-config-bus)
7. [Step 2: doing the maths (PE and systolic array)](#7-step-2-doing-the-maths-pe-and-systolic-array)
8. [Step 3: layers bigger than the array (tiling and accumulation)](#8-step-3-layers-bigger-than-the-array-tiling-and-accumulation)
9. [Step 4: from raw INT32 back to INT8 (requantisation)](#9-step-4-from-raw-int32-back-to-int8-requantisation)
10. [Step 5: getting the answer out](#10-step-5-getting-the-answer-out)
11. [The conductor: the controller FSM](#11-the-conductor-the-controller-fsm)
12. [Timing and performance](#12-timing-and-performance)
13. [Single-step mode (clock enable)](#13-single-step-mode-clock-enable)
14. [How we know it is correct](#14-how-we-know-it-is-correct)
15. [Full worked example: one PUSH gesture, end to end](#15-full-worked-example-one-push-gesture-end-to-end)
16. [Where each idea lives in the code](#16-where-each-idea-lives-in-the-code)
17. [Glossary](#17-glossary)

---

## 0. The whole story on one page

```
 hand moves         HC-SR04            ESP32               FPGA: GestureTPU                      ESP32
 in front of   -->  echo time  -->  16 distances   -->  16 x INT8  -->  [ 16 -> 16 -> 5 MLP  ] --> class --> OLED / LCD
 the sensor         (us)           (0.8 s window)      over UART       [ on a 4x4 systolic  ]      0..4      "PUSH!"
                                    0.5 cm / LSB                       [ array, INT8 maths  ]
```

1. **Sense.** The ultrasonic sensor measures distance 20 times per second. Sixteen readings (0.8 s) form one *window*.
2. **Encode.** Each distance is stored as an 8-bit integer: `code = round(distance_cm / 0.5)`, and 127 means "no echo".
3. **Compute.** The TPU runs a tiny neural network on those 16 numbers. A layer is a matrix multiply, and the
   **systolic array** does that multiply as a grid of multiply-accumulate cells, with data flowing through it like a wave.
4. **Convert.** The INT32 results are scaled back to INT8 by **requantisation** (multiply by an integer, then shift), then ReLU is applied.
5. **Decide.** **Argmax** picks the biggest of the 5 outputs. That is the gesture: IDLE, HOLD, PUSH, PULL or WAVE.

| Quantity | Value |
|---|---|
| Inference time | **345 clock cycles** (N = 4), i.e. 3.45 µs at 100 MHz or 6.9 µs at 50 MHz |
| Accuracy on 1000 test gestures | float 97.9 %, **INT8 TPU 97.8 %** |
| Agreement with the Python golden model | RTL output equals Python output **bit-for-bit** on every logit of every test gesture |

---

## 1. What is a TPU?

### 1.1 Neural networks are mostly multiply-and-add

A neuron computes a weighted sum of its inputs plus a bias: `y = w0·x0 + w1·x1 + … + w15·x15 + b`.
A whole **layer** of M neurons that share the same K inputs is a **vector × matrix** product:

```
   y[m] = Σ_k x[k] · W[k][m] + b[m]          (K inputs, M outputs, W is K x M)
```

Each `x·w` followed by `+` is one **MAC** (multiply-accumulate). Our network needs
16·16 + 16·5 = **336 MACs** per gesture (384 including the padding of the last layer).
Large networks need billions. So **an AI accelerator is mostly a MAC machine plus a way to feed it data fast enough.**

### 1.2 CPU vs GPU vs TPU

| | CPU | GPU | TPU (systolic) |
|---|---|---|---|
| Built for | anything (general control flow) | many parallel threads | dense matrix multiply only |
| MACs per cycle | a few (SIMD: tens) | thousands | N² (Google TPU v1: 65 536) |
| Where operands come from | registers and cache, every time | registers and shared memory | **from the neighbour PE**, so very little memory traffic |
| Control overhead per MAC | high (fetch, decode, …) | medium | almost none: one FSM drives the whole grid |
| Number format | FP32/FP64 | FP32/FP16 | **INT8** (inference) |

The key cost in a chip is not the multiply, it is **moving data** (reading SRAM and DRAM costs far more energy than a MAC).
A systolic array reuses every value many times as it passes from cell to cell, so each value is read from memory **once**.

### 1.3 What "systolic" means

*Systolic* comes from the heart: blood is pumped in rhythmic beats. A **systolic array** (H. T. Kung and C. Leiserson, 1978)
is a grid of identical **processing elements (PEs)**. On every clock beat, each PE
1. takes data from its neighbours,
2. does one small calculation (here: one MAC), and
3. passes data on to its other neighbours.

There is no global bus and no shared memory inside the grid, only **short, local wires**. That is why it can be large and fast.

### 1.4 Google's TPU, which our design copies in miniature

Google's first Tensor Processing Unit (TPU v1, in datacentres since 2015 and published at ISCA 2017):

* a **256 × 256 systolic array of 8-bit MACs** (65 536 MACs) at 700 MHz, about 92 TOPS peak
* **weight-stationary**: weights are loaded into the array and stay there while activations stream through
* INT8 inputs, 32-bit accumulators, then an "activation unit" that applies ReLU and similar functions
* driven by a host CPU over PCIe, inference only

| | Google TPU v1 | GestureTPU (ours) |
|---|---|---|
| Array | 256 × 256 | **N × N, N = 4 (also 8)**, a parameter |
| Dataflow | weight-stationary | weight-stationary |
| Data types | INT8 × INT8 → INT32 | INT8 × INT8 → INT32 |
| After the array | accumulators → activation pipeline | `accumulator` → `requant_relu` (scale, round, clamp, ReLU) |
| On-chip memory | 24 MiB unified buffer + 4 MiB accumulators | weight / bias / ping-pong activation RAMs (a few kB) |
| Host link | PCIe | UART from an ESP32 (planned) |
| Control | CISC instructions from the host | one FSM plus a small layer table |

---

## 2. Our system: the big picture

```
 ┌───────────────────────── ESP32 (peripherals, 20 %) ─────────────────────────┐
 │ HC-SR04 ──trigger/echo──> measure echo time t ──> d = t·0.0343/2 cm        │
 │                           code = round(d / 0.5), clamp 0..127 (127 = none)  │
 │ sliding window of 16 codes ──UART──────────────────────────────┐            │
 │ OLED (big gesture icon)  <── class + 5 logits + cycle count ───┼──┐         │
 │ 16x2 LCD (stats)                                               │  │         │
 └────────────────────────────────────────────────────────────────┼──┼─────────┘
                                                                  v  │
 ┌───────────────────────── FPGA (the TPU, 80 %) ───────────────────┼─────────┐
 │  [UART + host interface: next milestone]                         │         │
 │        │ cfg bus (write inputs)          start / done / class ───┘         │
 │        v                                                                   │
 │  tpu_core:  memories ─> systolic array ─> accumulators ─> requant ─> argmax│
 └────────────────────────────────────────────────────────────────────────────┘
```

**Today (simulation milestone):** the testbench plays the ESP32. It writes 16 sensor codes into the TPU, pulses `start`, waits for `done`,
and reads the answer. The trained network is **baked into the memories at time 0** (from `.hex` files), exactly as it will be in the FPGA bitstream.

---

## 3. The application and the neural network

### 3.1 The five gestures

| id | Class | What the hand does | What the 16 distance samples look like |
|---|---|---|---|
| 0 | **IDLE** | no hand | all 127 (no echo), or a far wall at 55–70 cm |
| 1 | **HOLD** | hand held still at 8–40 cm | flat line at a near level, small tremor |
| 2 | **PUSH** | hand moves towards the sensor | distance falls by ≥ 10 cm |
| 3 | **PULL** | hand moves away | distance rises by ≥ 10 cm |
| 4 | **WAVE** | hand sweeps across the beam | short "blips" of near distance between 127s |

![gesture examples](docs/figures/gesture_examples.png)

The training data is **synthetic** (`python/gesture_synth.py`). It has random levels, speeds and start times, hand tremor, slow drift,
missed echoes (a sample suddenly reads 127) and rare spurious echoes. This removes the risk of "we have no dataset".
Real ESP32 recordings can be added later.

### 3.2 Input encoding: from echo time to INT8

The HC-SR04 returns an echo pulse whose length `t` is the round-trip time of sound (343 m/s):

```
distance_cm = t_us × 0.0343 / 2          (≈ t_us / 58)
code        = round(distance_cm / 0.5)   clamp to 0..127   (1 LSB = 0.5 cm, so 127 ≈ 63.5 cm)
no echo     = 127                        (treated as "very far / nothing")
```

So **the input is already an 8-bit integer**. The network sees `x = code / 128` as a real number in [0, 1),
and the TPU uses the code directly. This is the first quantisation trick: the input scale is fixed at `s_x = 1/128`.

### 3.3 The network: a multilayer perceptron (MLP)

```
 16 inputs           16 hidden neurons            5 outputs ("logits")
 x0 ──┐            ┌─> h0  = ReLU(Σ x·W1 + b1)    ┌─> z0 (IDLE)
 x1 ──┼── W1 ──────┼─> h1                  ──W2──┼─> z1 (HOLD)      argmax ──> class
 ...  │ (16 x 16)  │   ...                (16x5) ├─> z2 (PUSH)
 x15 ─┘            └─> h15                       ├─> z3 (PULL)
                                                  └─> z4 (WAVE)
```

* **Layer 1:** `h = ReLU(x · W1 + b1)`. ReLU(v) = max(v, 0) is the non-linearity that lets the network learn shapes, not just straight lines.
* **Layer 2:** `z = h · W2 + b2`, giving 5 scores. The **largest score wins** (argmax). Softmax is only needed during training.
* **Why so small?** 16 → 16 → 5 is enough for 5 simple shapes (97.9 % float accuracy). Every dimension is a multiple of 4,
  so it tiles perfectly onto a 4 × 4 array. The 5 outputs are **padded to 8** with zero weights, so they fit 4 × 4 (and 8 × 8) tiles.
* **Weight orientation:** `W[k][m]` connects input k to output m (so y = x·W). That is exactly how the array holds it: **PE[k][m] = W[k][m]**.

### 3.4 Training

`python/train_mlp.py` is plain numpy: forward pass, softmax cross-entropy loss, hand-written back-propagation, the Adam optimiser and 200 epochs.
There is no PyTorch, so every line of maths is visible.

![training curve](docs/figures/training_curve.png)

Result: **97.9 % test accuracy (float)**. Most errors are PUSH or PULL confused with HOLD when the movement is small or very slow.

> A viva-worthy detail: a few of the 16 hidden neurons end up **"dead"**: their ReLU output is 0 for every input, and their weights decay to 0
> (hidden neurons 9 and 10: the `00 00` middle bytes of every `mt=2` line in `mem/weights_n4.hex`). This is the classic *dying ReLU* effect. Starting b1 slightly positive reduced it.
> The hardware does not care: it multiplies by zero just as fast.

---

## 4. Turning real numbers into integers (quantisation)

### 4.1 Why INT8?

| Operation (45 nm, approximate energy, Horowitz 2014) | Energy |
|---|---|
| 8-bit integer add | 0.03 pJ |
| 8-bit integer multiply | 0.2 pJ |
| 32-bit float add | 0.9 pJ |
| 32-bit float multiply | 3.7 pJ |

An INT8 multiplier is roughly **18× cheaper in energy** and far smaller in area than an FP32 one. On an FPGA, one DSP slice handles an
8 × 8 multiply easily, and 4× less memory is needed for the weights. Neural networks tolerate the small rounding errors: ours lost only
0.1 % accuracy.

### 4.2 The one idea: a real number ≈ scale × integer

```
   real value r  ≈  s · q          s = scale (a real number), q = INT8 integer in [-127, 127]
```

We use **symmetric, per-tensor** scales with no zero-point (simplest hardware):

| Tensor | Scale | How it is chosen | Our value |
|---|---|---|---|
| input x | `s_x` | fixed: code / 128 | 0.0078125 |
| W1 (16 × 16) | `s_w1` | max abs(W1) / 127 | 0.041238 |
| hidden h | `s_h` | max h seen on training data / 127 ("max calibration") | 0.055955 |
| W2 (16 × 5) | `s_w2` | max abs(W2) / 127 | 0.051349 |
| logits z | `s_z` | max abs(z) on training data / 127 | 0.307737 |

Example: the float weight `W1[0][0] = 0.53247` becomes `round(0.53247 / 0.041238) = round(12.91) = 13`.
That is the `13` you see in PE[0][0] in the animation.

### 4.3 Why the integer maths still works

For one output of layer 1:

```
  h_real = Σ x_real · w_real + b_real
         = Σ (s_x·x_q)(s_w1·w_q) + b_real
         = (s_x·s_w1) · [ Σ x_q·w_q  +  b_real/(s_x·s_w1) ]
         =   s_acc    · [   acc      +       b_q          ]
```

* `acc = Σ x_q · w_q` is **pure integer maths**: the systolic array computes it exactly (INT8 × INT8 summed into INT32).
* The bias is stored **already divided by s_acc**, as an INT32: `b_q = round(b / s_acc)`.
  Example: `b1[8] = 4.0783`, `s_acc1 = 0.00032217`, so `b_q = 12659`. Now the bias simply **adds** to the accumulator.
* To get the INT8 hidden value we need `h_q = h_real / s_h = (s_acc / s_h) · (acc + b_q) = M · (acc + b_q)`.

### 4.4 Requantisation: multiplying by M without floating point

`M = s_acc / s_h` is a real number (layer 1: **M1 = 0.0057576758**). Hardware has no floating point, so we write

```
   M ≈ m0 / 2^shift          with m0 a 31-bit integer in [2^30, 2^31)

   layer 1:  M1 = 0.0057576758  ≈  1 582 657 881 / 2^38   (relative error 1.4e-10)
   layer 2:  M2 = 0.0093366398  ≈  1 283 218 010 / 2^37
```

Multiplying by m0 and shifting right by `shift` bits is "multiply by a real number" using one integer multiplier and wiring.
Choosing m0 ≥ 2^30 keeps about 31 significant bits.

**The exact rule used everywhere (RTL, SystemVerilog reference and Python):**

```
sum = acc + bias                       33-bit signed (cannot overflow)
p   = sum × m0                         66-bit signed product
q   = (p + 2^(shift-1)) >> shift       add one half, then arithmetic shift  =  round half up
q   = clamp(q, -128, 127)              saturate to INT8
q   = max(q, 0)  if ReLU               layer 1 only
```

**Worked example** (test gesture 0, hidden neuron 8):

```
acc = -3697, bias = 12659            ->  sum = 8962
p   = 8962 × 1 582 657 881           =  14 183 779 929 522
(p + 2^37) >> 38                     ->  52        (exact value 51.600, rounded)
ReLU(52) = 52                        ->  h[8] = 52
```

### 4.5 What quantisation cost us

![confusion matrices](docs/figures/confusion_int8.png)

| | Test accuracy (1000 gestures) |
|---|---|
| Float network (numpy) | 97.9 % |
| INT8 network (golden model = the TPU) | **97.8 %** |
| Predictions identical between float and INT8 | 99.7 % |

---

## 5. Inside the chip: architecture overview

```
                    cfg bus  (cfg_we, cfg_sel, cfg_addr, cfg_wdata)   <- testbench now, UART later
          ┌──────────────┬───────────────┬───────────────┬──────────────────┐
          v              v               v               v                  │
   ┌────────────┐ ┌─────────────┐ ┌─────────────┐ ┌───────────────────┐     │
   │layer_table │ │ weight_mem  │ │  bias_mem   │ │ act_buffer        │     │
   │4 x 79 bit  │ │1024 x N·8 b │ │ 64 x N·32 b │ │ bank0 | bank1     │<─┐  │
   └─────┬──────┘ └──────┬──────┘ └──────┬──────┘ └─────────┬─────────┘  │  │
         │ desc          │ w_row[N]      │ bias[N]          │ x[N]       │  │
         v               v               │                  v            │  │
   ┌───────────┐   ┌──────────────── matmul_unit ("MXU") ─────────────┐  │  │
   │   tpu_    │   │ skew_buffer ─> N x N PE systolic array ─> deskew │  │  │
   │controller │──>│     (row k delayed k)         (col n delayed N-1-n)│  │  │
   │  (FSM)    │   └──────────────────────────┬───────────────────────┘  │  │
   │           │                              │ y[N]  INT32               │  │
   │ addresses,│                              v                           │  │
   │ strobes   │──────────────────────>  accumulator  (N x INT32)         │  │
   │           │                              │ acc[N]                    │  │
   │           │                              v                           │  │
   │           │──────────────────────>  requant_relu x N  ── INT8 ───────┘  │
   │           │                              │                (write-back,  │
   │           │──────────────────────>  argmax_stream ──> class_o, score    │
   └───────────┘                                            other bank)      │
   perf_counters: cycles, active PE-cycles, tiles              done_o, busy_o
```

**Control/datapath split:** the controller never touches data. It only produces addresses and enable strobes.
Data flows memory → MXU → accumulator → requant → memory or argmax. This is the classic textbook split, and it keeps every block simple.

**Number widths through the pipeline:**

| Signal | Width | Why |
|---|---|---|
| activations x, weights w | 8-bit signed | INT8 |
| one product x·w | 16-bit | 8 + 8 bits |
| partial sums and accumulators | 32-bit signed | room for millions of products (our worst case: 16 × 128 × 127 ≈ 2^18) |
| acc + bias | 33-bit | the sum of two 32-bit numbers |
| × m0 | 66-bit | 33-bit signed × 32-bit unsigned (one guard bit) |
| output | 8-bit signed | clamped back to INT8 for the next layer |

---

## 6. Step 1: getting data in (memories and the config bus)

### 6.1 One bus loads everything

`tpu_core` has a single write port, the **config bus**. `cfg_sel` selects which memory is written:

| `cfg_sel` | Target | One word = |
|---|---|---|
| `SEL_WEIGHT` (0) | weight memory | one row of an N × N weight tile (N × INT8) |
| `SEL_BIAS` (1) | bias memory | N × INT32 biases |
| `SEL_ACT` (2) | activation bank 0 | N input values (N × INT8) |
| `SEL_LAYER` (3) | layer table | one 79-bit layer descriptor |

The network (weights, biases, layer table) can **instead be preloaded at power-up** through the `W_INIT_FILE`, `B_INIT_FILE` and
`LT_INIT_FILE` parameters (`$readmemh` of `mem/*.hex`). The trained testbench does exactly that, so **per gesture only the 16 inputs are written**
(4 words when N = 4).

### 6.2 How a layer is stored: tiles

A 16 × 16 weight matrix does not fit a 4 × 4 array, so it is cut into **4 × 4 tiles**: k_tiles = 16/4 = 4 along the inputs and
m_tiles = 16/4 = 4 along the outputs, giving 16 tiles. Each memory word holds **one row of one tile**:

```
address = w_base + (mt · k_tiles + kt) · N + r          element j of that word = W[kt·N + r][mt·N + j]

layer 1 (N=4):  addr 0..3  = tile (mt=0,kt=0) rows 0..3   <- the first tile the controller uses
                addr 4..7  = tile (mt=0,kt=1)
                ...
                addr 60..63 = tile (mt=3,kt=3)
layer 2:        addr 64..95 (w_base = 64)
```

**Decoding one word.** The first data line of `mem/weights_n4.hex` is `FC1B470D   // mt=0 kt=0 r=0`. Element 0 sits in the
**least-significant** byte, so read the hex pairs from the right:

```
FC 1B 47 0D   ->   element 3 = 0xFC = -4,  element 2 = 0x1B = 27,  element 1 = 0x47 = 71,  element 0 = 0x0D = 13
               =   W1[0][3], W1[0][2], W1[0][1], W1[0][0]   ->  13, 71, 27, -4 = the top row of PEs in the animation
```

Negative numbers are stored in two's complement (0xFC = 252 − 256 = −4). `python/export_hex.py` re-reads every file and replays the
controller's exact address sequence in Python to prove the layout (0 mismatches on all 1000 test gestures, for N = 4 and N = 8).

The **bias memory** holds one word (N × INT32) per output tile at `b_base + mt`. The **layer table** holds one descriptor per layer:

| bits | field | layer 1 | layer 2 |
|---|---|---|---|
| [7:0] | k_tiles | 4 | 4 |
| [15:8] | m_tiles | 4 | 2 |
| [31:16] | w_base | 0 | 64 |
| [39:32] | b_base | 0 | 4 |
| [71:40] | m0 | 1 582 657 881 | 1 283 218 010 |
| [77:72] | shift | 38 | 37 |
| [78] | relu | 1 | 0 |

### 6.3 Activations: ping-pong buffer

The activation buffer has **two banks**. Layer L **reads** bank L % 2 and **writes** bank (L+1) % 2:

```
 host writes input x ──> bank 0 ──read──> layer 0 ──write──> bank 1 ──read──> layer 1 ──write──> bank 0 (logits)
```

A layer never overwrites the data it is still reading, and no copying is needed. The final logits end up in bank `num_layers % 2`,
where the host reads them through `res_addr_i / res_rdata_o`.

All memories have **synchronous read** (address in this cycle, data next cycle), which is how FPGA block RAM works. Vivado infers BRAM
from `sync_ram.sv`, and no vendor primitives are used.

---

## 7. Step 2: doing the maths (PE and systolic array)

### 7.1 One processing element (PE)

```
                 w_i (from PE above, only used while loading weights)
                  │          psum_i (partial sum from PE above)
                  v            │
            ┌───────────┐      │
  a_i ─────>│  w_q (8b) │      v
 (from left)│  a_i × w_q ──>(+)──> psum_o register ──> to PE below
            │           │
            │ a_o reg ──┼──────────────────────────────> to PE on the right
            └───────────┘
   every clock (if en):  psum_o <= psum_i + a_i · w_q ;   a_o <= a_i ;   (w_q <= w_i while w_load)
```

That one line, `psum_o <= psum_i + a_i * w_q`, **is the entire arithmetic of the TPU**. Everything else exists to feed it the right
numbers at the right time.

### 7.2 Weight-stationary dataflow

* **Weights stay** in the PEs (loaded once per tile). PE[k][n] holds W[k][n].
* **Activations move right.** Row k carries input x[k] across all N columns, so each x is reused N times.
* **Partial sums move down.** Column n collects `x[0]·W[0][n] + x[1]·W[1][n] + …` as it falls, and the bottom of column n is `y[n]`.

```
           col 0         col 1         col 2         col 3
 x[0] ──> [W00] ──────> [W01] ──────> [W02] ──────> [W03]
            │             │             │             │
 x[1] ──> [W10] ──────> [W11] ──────> [W12] ──────> [W13]
            │             │             │             │
 x[2] ──> [W20] ──────> [W21] ──────> [W22] ──────> [W23]
            │             │             │             │
 x[3] ──> [W30] ──────> [W31] ──────> [W32] ──────> [W33]
            v             v             v             v
           y[0]          y[1]          y[2]          y[3]        y[n] = Σ_k x[k]·W[k][n]
```

Other dataflows exist. **Output-stationary** keeps the sums in place and moves both inputs. **Input-stationary** keeps the activations.
Weight-stationary suits inference: the weights are fixed, and a tile is reused for every input that passes through.

### 7.3 Why skew and de-skew?

A partial sum needs one clock to fall from row k−1 to row k. So **x[k] must arrive at row k exactly k cycles after x[0] arrives at row 0**,
or it would meet the wrong partial sum. The **skew buffer** is a triangle of registers that delays input lane k by k cycles.

Results then leave the bottom staggered: column n finishes n cycles after column 0. The **de-skew buffer** delays column n by N−1−n cycles,
so all N results come out **together**. Total MXU latency: **2N − 1 = 7 cycles** for N = 4.

```
 skew (inputs)          array          de-skew (outputs)
 lane0 ─────────>                      ──[R][R][R]──> y0
 lane1 ──[R]────>     the wave         ──[R][R]─────> y1
 lane2 ──[R][R]──>    moves along      ──[R]────────> y2
 lane3 ──[R][R][R]>   the diagonal     ─────────────> y3
```

### 7.4 The real thing: cycles 0–14 of our first test gesture

This trace is taken directly from the RTL simulation (`pe_trace.csv`, gesture 0 = a HOLD at ≈ 21 cm). The first input slice is
x[0..3] = **42, 42, 40, 42** and the first weight tile's column 0 is W1[0..3][0] = **13, 17, 9, 1**.

| Cycle | FSM state | What happens | PEs doing a MAC |
|---|---|---|---|
| 0 | LAYER | latch layer 1's descriptor | – |
| 1 | TILE | clear the 4 accumulators (output tile mt = 0) | – |
| 2–6 | WLOAD | weight rows shift down one row per clock. Column 0 holds `0,0,0,0 → 1,0,0,0 → 9,1,0,0 → 17,9,1,0 → 13,17,9,1` | – |
| 7 | XSTREAM | input word 0 (x0..x3) enters the skew buffer; x0 = 42 goes straight to row 0 | – |
| 8 | WAITY | | (0,0) |
| 9 | WAITY | | (0,1) (1,0) |
| 10 | WAITY | | (0,2) (1,1) (2,0) |
| 11 | WAITY | **the anti-diagonal: all 4 rows busy**. PE[3][0] outputs Σ = **1662** | (0,3) (1,2) (2,1) (3,0) |
| 12 | WAITY | | (1,3) (2,2) (3,1) |
| 13 | WAITY | | (2,3) (3,2) |
| 14 | WAITY | last column done; de-skewed result valid (y_valid) | (3,3) |
| 15 | WLOAD | accumulators = **1662, 4460, 5168, 1240**; the next tile (kt = 1) starts loading | – |

**Check column 0 by hand:** 42·13 + 42·17 + 40·9 + 42·1 = 546 + 714 + 360 + 42 = **1662**. ✔
That is the number in PE[3][0] at cycle 11 and in accumulator 0 at cycle 15.

![detail animation](docs/figures/wavefront_detail_N4.gif)

*(Orange = PE doing a MAC that cycle, blue = loading weights. Each cell shows its stationary weight w, the activation a and the partial sum Σ.)*

### 7.5 Weight loading in detail

The controller reads tile rows **bottom-first** (address `wptr + N−1−cnt` for cnt = 0..N−1) while `w_load` is high. On every clock,
every PE copies the weight from the PE above it. The first row read (row N−1) is pushed down the column N−1 times and lands in the
**bottom** row, and the last row read (row 0) stays in the top row. Loading takes N cycles plus 1 cycle of RAM latency, so **N + 1 = 5 cycles**.
That matches the column-0 sequence in the table above.

---

## 8. Step 3: layers bigger than the array (tiling and accumulation)

Layer 1 is 16 × 16 and the array is 4 × 4. The controller runs this loop nest:

```
for mt in 0..3:                      # which 4 outputs (output tile)
    acc[0..3] = 0                    # S_TILE
    for kt in 0..3:                  # which 4 inputs  (input tile)
        load W tile (mt, kt)         # S_WLOAD   5 cycles
        stream x[4kt .. 4kt+3]       # S_XSTREAM 1 cycle
        acc += y                     # S_WAITY   7 cycles  (MXU result -> accumulator)
    h[4mt .. 4mt+3] = requant(acc + bias)      # S_REQ + S_RQWAIT, 4 cycles
```

The **accumulator** adds the 4 partial results of the 4 input tiles, so after the last kt, `acc[n] = Σ over all 16 inputs`.

**Real numbers:** for gesture 0, output tile 0, the accumulators after kt = 0..3 end at **−908, −159, −1376, 148**.
The Python golden model's full 16-input dot products for neurons 0–3 are **−908, −159, −1376, 148**. ✔

**Does the order of additions matter?** No. Integer addition is exact and associative, and the 32-bit accumulator cannot overflow here
(max |acc| ≈ 260 000 ≪ 2^31). So summing tile by tile (hardware) gives exactly the same bits as one long sum (Python).
(With floating point this would not be true, which is another reason accelerators like integers.)

---

## 9. Step 4: from raw INT32 back to INT8 (requantisation)

### 9.1 The requant pipeline (one per output lane, N in parallel)

```
           stage 1               stage 2                    stage 3 (comb, then reg)
 acc ──┐                                              ┌──> + 2^(shift-1)   (round)
       (+)──> sum (33b) ──reg──> × m0 ──> p (66b) ─reg┤──> >>> shift       (scale)
 bias ─┘                                              ├──> clamp -128..127 (saturate)
                                                      └──> ReLU (if relu)  ──reg──> q (INT8)
```

* **3 pipeline stages, so the latency is 3 cycles and the throughput is 1 per cycle.** The multiply has its own stage so the 33 × 32-bit
  multiplier (DSP blocks) does not sit in the same clock period as the adder and the rounding logic.
* "multiply by m0, shift by `shift`" turns the INT32 accumulator into the INT8 scale of the next layer (§4.4).
* **Clamp (saturation):** values outside −128..127 are pinned to the limits instead of wrapping around (wrap-around would turn
  +130 into −126, which is catastrophic).
* **ReLU** in hardware is a single comparator and mux: `if (q < 0) q = 0`.

**Real numbers (gesture 0, output tile 0):** accumulators **−908, −159, −1376, 148**; biases **9824, −929, 5686, 985**.

| neuron | acc + bias | × M1 (= m0/2^38) | rounded | ReLU → h |
|---|---|---|---|---|
| 0 | 8916 | 51.33 | 51 | **51** |
| 1 | −1088 | −6.26 | −6 | **0** |
| 2 | 4310 | 24.82 | 25 | **25** |
| 3 | 1133 | 6.52 | 7 | **7** |

The RTL wrote exactly **51, 0, 25, 7** into activation bank 1 at cycle 57 of the trace. ✔

### 9.2 Write-back

The N INT8 results form one word, written to the **other** activation bank at address mt. After 4 output tiles, bank 1 holds all 16
hidden values: the input of layer 2.

---

## 10. Step 5: getting the answer out

### 10.1 Argmax over a stream

The last layer's INT8 outputs (the logits) arrive N at a time, one output tile per word. `argmax_stream` keeps a running "best value so far" and its index:

* indices ≥ `num_classes` (5, 6, 7 = padding) are **ignored**
* **ties go to the lowest index** (strict `>` comparison); the Python model uses `np.argmax`, which does the same
* the result `class_o` and `class_score_o` are valid when `done_o` rises

### 10.2 Outputs of `tpu_core`

| Output | Meaning |
|---|---|
| `done_o`, `busy_o` | run status (`done` stays high until the next `start`) |
| `class_o` | 0..4, the predicted gesture |
| `class_score_o` | the winning INT8 logit, a rough confidence |
| `res_addr_i → res_rdata_o` | read all final logits (1-cycle latency) |
| `perf_cycles_o, perf_active_o, perf_tiles_o` | performance counters (for the LCD and the report) |
| `pe_active_o` | N² bits: which PEs did a MAC on this cycle (for LEDs and the animations) |

In the next milestone the UART host interface will send `class`, the 5 logits and the cycle count back to the ESP32.

---

## 11. The conductor: the controller FSM

```
            start
   IDLE ───────────> LAYER ──> TILE ──> WLOAD ──> XSTREAM ──> WAITY ─┐
    ^                  ^        ^      (N+1)       (1)       (2N-1)  │ y_valid
    │                  │        │        ^                           │
    │                  │        │        └─── more input tiles? ─────┤ (kt++)
    │                  │        │                                    v
    │                  │        └──── more output tiles? ──── RQWAIT <── REQ
    │                  │              (mt++)                   (3)      (1)
    │                  └────────────── more layers? (layer++) ───┘
    └── DONE <──────────────────────── last layer, last tile ────┘
```

| State | Cycles | Does |
|---|---|---|
| LAYER | 1 | latch the layer descriptor, set the weight pointer to `w_base` |
| TILE | 1 | clear the accumulators |
| WLOAD | N + 1 | read N tile rows (bottom-first) and shift them into the array |
| XSTREAM | 1 | push one input word into the MXU |
| WAITY | 2N − 1 | wait for the MXU result, then `acc += y` |
| REQ | 1 | send the accumulators and biases to requant |
| RQWAIT | 3 | wait for the requant pipeline, write the INT8 word back (and feed argmax on the last layer) |
| DONE | 1 | set `done` |

**Cycle formula** (N = 4):
per input tile `(N+1) + 1 + (2N−1) = 3N + 1 = 13`; per output tile `1 + 13·k_tiles + 4`; per layer `1 + m_tiles·(that)`.

| | Layer 1 (16 → 16) | Layer 2 (16 → 8) | Total |
|---|---|---|---|
| N = 4 | 1 + 4·(1 + 4·13 + 4) = 229 | 1 + 2·57 = 115 | 229 + 115 + 1 (DONE) = **345** |
| N = 8 | 1 + 2·(1 + 2·25 + 4) = 111 | 1 + 1·55 = 56 | 111 + 56 + 1 (DONE) = **168** |

These equal the simulated `perf_cycles` exactly.

---

## 12. Timing and performance

### 12.1 The whole inference at a glance

![space-time diagram](docs/figures/wavefront_spacetime_N4.png)

Top strip: the FSM state on every cycle. Below it: each of the 16 PEs (one row each), dark when it does a MAC.
Each diagonal stripe is one input slice rippling through one weight tile. There are **24 tiles** (16 for layer 1, 8 for layer 2).

![overview animation](docs/figures/wavefront_overview_N4.gif)

### 12.2 Numbers

| Metric | N = 4 | N = 8 |
|---|---|---|
| cycles per inference | 345 | 168 |
| time @ 100 MHz / 50 MHz | 3.45 µs / 6.9 µs | 1.68 µs / 3.36 µs |
| peak MACs per cycle (N²) | 16 | 64 |
| MACs done (incl. padding) | 384 | 384 |
| PE utilisation = MACs / (cycles · N²) | **7.0 %** | **3.6 %** |
| resources (Basys 3, N = 4, synthesis) | 3.3 k LUT, 1.2 k FF, 16 DSP (all in the 4 requant multipliers; the 16 INT8 PE multipliers use LUTs), 4 BRAM | – |

### 12.3 Why is utilisation so low, and why is that fine to say out loud?

Per input tile the array is busy for N² PE-cycles but the tile costs `3N + 1` cycles (load N+1, stream 1, drain 2N−1):

```
utilisation (batch 1)  ≈  1 / (3N + 1)       N = 4: 7.7 %   N = 8: 4 %   (measured 7.0 % / 3.6 % incl. requant overhead)
```

Only **one** input vector uses each weight tile before the tile is replaced. A bigger array makes this **worse**, because the fill and
drain time grows with N. Real TPUs fix this by:

1. **Batching:** stream B input vectors through the same weight tile back-to-back (our MXU already supports one vector per cycle):
   `utilisation ≈ B / (B + 3N)`. With B = 16 and N = 4 this is 57 %.
2. **Double-buffering weights:** load the next tile into shadow registers while the current one computes, which hides the N+1 load cycles.
3. **Large K per tile,** so the fill and drain cost is amortised.

For a gesture every 0.8 s, 3.45 µs is already about **230 000× faster than needed**. Our design optimises for *clarity and correctness*,
and we can show exactly where a production design would go next.

### 12.4 Timing closure

Synthesis meets **50 MHz** but not 100 MHz. The longest path is the serial compare chain in `argmax_stream` (each class compares against the
result of the previous one, so 15 logic levels). Fixes: a 2-level tree comparator, or a 50 MHz clock (6.9 µs is still plenty).

---

## 13. Single-step mode (clock enable)

Every register in the design is written only when `en_i = 1`, and there is **no gated clock** (gating clocks on FPGAs causes skew and glitches).

* `en_i = 1` all the time: normal full-speed operation.
* `en_i` pulsed once per button press: the whole TPU advances **one clock per press**, so you can watch the wave move on LEDs (`pe_active_o`).
  This is the planned "slow-motion" demo.

The testbenches prove this works: some inferences run with `en` randomly toggling, and they must give **identical results and identical
cycle counts** (the performance counters only count enabled cycles).

---

## 14. How we know it is correct

```
                       ┌─────────────────────────────────────────────┐
                       │ Python golden model (integer-only)          │
                       │  python/golden_model.py                     │
                       └───────────────┬─────────────────────────────┘
                     bit-exact on all  │ 1000 test gestures, 8 logits each
                       ┌───────────────v─────────────────────────────┐
  random networks      │ RTL  (tpu_core, N = 4 and N = 8)            │    trained network
  bit-exact on 60  ───>│                                             │<── from mem/*.hex
  inputs each          └───────────────^─────────────────────────────┘
                       ┌───────────────┴─────────────────────────────┐
                       │ SystemVerilog reference (tb/common/         │
                       │ tpu_ref_pkg.sv, 128-bit maths)              │
                       └─────────────────────────────────────────────┘
```

| Level | Testbench | What it proves |
|---|---|---|
| unit | `tb_pe` (2 079 checks) | one MAC, including −128 × −128; weight shift; `en = 0` freezes everything |
| unit | `tb_requant_relu` (10 025) | rounding (including negative .5), saturation, ReLU, extreme values, 3-cycle latency |
| block | `tb_matmul_unit` N = 4/8 | correct x·W, latency exactly 2N−1, back-to-back streaming |
| system | `tb_tpu_core` N = 4/8 (719) | full random network, every output bit-exact vs the SV reference, step mode |
| system | **`tb_tpu_core_trained` N = 4/8 (12 000)** | trained network from `.hex`; every logit, class and score equals Python; RTL accuracy = Python accuracy |
| software | `golden_model.py` self-test (22 012) | the Python requant equals an independent fraction-based formula and the 12 directed RTL cases |
| software | `export_hex.py` read-back | the `.hex` files, replayed through a model of the controller, reproduce the golden outputs |

**Fault injection** (done in milestone 1): a reversed weight-load order and a 1-LSB rounding change were each caught immediately, which shows the tests have teeth.

---

## 15. Full worked example: one PUSH gesture, end to end

Output of `python python/golden_model.py --explain 10` (test gesture 10, true class PUSH). The RTL produces identical numbers.

**1. Sensor → INT8**
```
x  = [70, 68, 69, 70, 69, 70, 67, 61, 127, 44, 41, 41, 40, 38, 40, 40]
cm = 35.0 34.0 34.5 35.0 34.5 35.0 33.5 30.5  --  22.0 20.5 20.5 20.0 19.0 20.0 20.0
```
The hand moves from 35 cm to 20 cm. Sample 8 is a **missed echo** (127), which the network must ignore.

**2. Layer 1 (16 → 16), on the array: 16 tiles, 229 cycles**
```
acc1 = [1162, 1256, 2108, 1627, -3116, -3916, 11466, 5639, -4369, 0, 0, 10330, 1397, -6347, -662, -3181]
b1q  = [9824, -929, 5686, 985, -1267, 5405, -7854, -5779, 12659, -793, -47, -9192, -3086, 7192, 842, 2327]
h    = [63, 2, 45, 15, 0, 9, 21, 0, 48, 0, 0, 7, 0, 5, 1, 0]          (requant m0=1582657881, shift=38, ReLU)
```
e.g. neuron 0: (1162 + 9824) × 1 582 657 881 = 17 387 079 480 666, then +2^37 and >> 38 = **63** (exact 63.254).
Neurons 9 and 10 have acc = 0: those are dead neurons whose weights are all zero.

**3. Layer 2 (16 → 8), on the array: 8 tiles, 115 cycles**
```
acc2   = [-2941, 1502, 3476, -3072, -2765, 0, 0, 0]
logits = [-32, 18, 34, -23, -32, 0, 0, 0]            (requant m0=1283218010, shift=37, no ReLU)
float network's logits / s_z = [-32.5, 18.9, 34.5, -22.0, -32.3]   <- INT8 tracks the float model closely
```

**4. Argmax** over the first 5 → index 2 = **PUSH** (score 34). HOLD (18) comes second, which makes sense: before and after the push the hand is still.

---

## 16. Where each idea lives in the code

| Concept | File |
|---|---|
| widths, memory sizes, layer descriptor | `rtl/pkg/tpu_pkg.sv` |
| the MAC | `rtl/core/pe.sv` |
| the grid | `rtl/core/systolic_array.sv` |
| skew / de-skew | `rtl/core/skew_buffer.sv`, `rtl/core/deskew_buffer.sv` |
| MXU = skew + grid + de-skew | `rtl/core/matmul_unit.sv` |
| accumulate over input tiles | `rtl/core/accumulator.sv` |
| INT32 → INT8, ReLU | `rtl/core/requant_relu.sv` |
| class decision | `rtl/core/argmax_stream.sv` |
| memories | `rtl/mem/sync_ram.sv`, `rtl/mem/act_buffer.sv`, `rtl/ctrl/layer_table.sv` |
| loop nest, addresses | `rtl/ctrl/tpu_controller.sv` |
| top level, config bus | `rtl/tpu_core.sv` |
| gesture data | `python/gesture_synth.py` |
| training | `python/train_mlp.py` |
| quantisation (scales, m0, shift) | `python/quantize.py` |
| bit-exact model | `python/golden_model.py` |
| `.hex` files | `python/export_hex.py` → `mem/` |
| animations | `python/visualize_wavefront.py` → `docs/figures/` |
| tests | `tb/*.sv`, run by `sim/run_all.ps1` |

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **MAC** | multiply-accumulate: `acc = acc + a·b`, the basic operation of neural networks |
| **PE** | processing element: one MAC cell of the array |
| **Systolic array** | grid of PEs that pass data to their neighbours every clock beat |
| **Weight-stationary** | dataflow where weights stay in the PEs and activations and partial sums move |
| **MXU** | matrix-multiply unit (Google's name): here skew + array + de-skew |
| **Tile** | an N × N block of a weight matrix that fits the array |
| **Skew / de-skew** | triangular delays that line data up with the diagonal wave, and back again |
| **Activation** | a value flowing between layers (input or hidden neuron output) |
| **Logit** | a raw class score before softmax; the largest one wins |
| **Quantisation** | representing real numbers as integers × a scale |
| **Scale (s)** | the real value of one integer step |
| **Requantisation** | rescaling an INT32 accumulator to the INT8 scale of the next layer (`× m0 >> shift`) |
| **m0, shift** | integer multiplier and right shift that together approximate the real factor M |
| **Saturation / clamp** | limiting to −128..127 instead of overflowing |
| **ReLU** | max(x, 0) |
| **Argmax** | index of the largest value |
| **Ping-pong buffer** | two banks used alternately for reading and writing |
| **Golden model** | trusted reference implementation that the hardware is compared against |
| **Bit-exact** | identical in every bit, not just "close" |
| **Utilisation** | fraction of PE-cycles doing useful MACs |
| **Batching** | processing several inputs per weight load to raise utilisation |
| **Clock enable** | a signal that lets registers update only when allowed; used instead of clock gating |
| **INIT_FILE / $readmemh** | preloading memory contents from a hex text file at time 0 or in the bitstream |
