"""
=============================================================================
 python/export_hex.py - write the trained INT8 network as $readmemh .hex files
=============================================================================
 The RTL preloads its memories from these files at time 0 (tpu_core parameters
 W_INIT_FILE / B_INIT_FILE / LT_INIT_FILE -> sync_ram / layer_table
 $readmemh). On an FPGA they become the BRAM initial contents, i.e. the trained
 network is baked into the bitstream - no upload needed at power-up.

 Memory layout = the contract in architecture_vivado.md §6 (do not change):
   weights : word = one N x N tile row (N x INT8), element j at bits [8j +: 8]
             address = w_base + (mt*k_tiles + kt)*N + r ; element j = W[kt*N + r][mt*N + j]
   biases  : word = N x INT32, element j at bits [32j +: 32], address = b_base + mt
   layers  : one 79-bit layer_desc_t per line
             {relu[78], shift[77:72], m0[71:40], b_base[39:32], w_base[31:16],
              m_tiles[15:8], k_tiles[7:0]}

 Files (in mem/, one set per supported array size N because the word width
 and tiling depend on N):
   weights_n4.hex  biases_n4.hex  layers_n4.hex
   weights_n8.hex  biases_n8.hex  layers_n8.hex
   test_vectors.hex   one test input per line: 16 x INT8, x[k] at bits [8k +: 8]
   test_golden.hex    one line per test vector: {label[79:72], class[71:64],
                      logits[63:0] (8 x INT8, logit j at bits [8j +: 8])}
                      label = true gesture, class/logits = golden-model output

 Before finishing, the files are READ BACK and run through a cycle-free model
 of the TPU controller (same loop nest, same address arithmetic, same tile
 loading order) to prove the layout is right without needing Vivado.

 Usage:  python python/export_hex.py
=============================================================================
"""
import numpy as np

from gtpu_common import (B_DEPTH, CLASSES, HID_DIM, IN_DIM, MEM_DIR, NUM_CLASSES,
                         OUT_DIM, SUPPORTED_N, SYNTH_DIR, W_DEPTH, ensure_dirs)
from golden_model import infer, load_int8_model, requant


# ---------------------------------------------------------------------------
# packing helpers (two's complement, element 0 = least-significant)
# ---------------------------------------------------------------------------
def pack(values, width):
    word = 0
    for j, v in enumerate(values):
        word |= (int(v) & ((1 << width) - 1)) << (j * width)
    return word


def unpack(word, n, width):
    out = []
    for j in range(n):
        v = (word >> (j * width)) & ((1 << width) - 1)
        out.append(v - (1 << width) if v >> (width - 1) else v)
    return out


def hexw(word, bits):
    return f"{word:0{(bits + 3) // 4}X}"


def layer_desc(k_tiles, m_tiles, w_base, b_base, m0, shift, relu):
    return (k_tiles | m_tiles << 8 | w_base << 16 | b_base << 32 |
            m0 << 40 | shift << 72 | relu << 78)


# ---------------------------------------------------------------------------
# network -> memory images for one array size N
# ---------------------------------------------------------------------------
def build_images(q, N):
    layers = [(q["W1q"], q["b1q"], 0), (q["W2q"], q["b2q"], 1)]
    w_lines, b_lines, descs = [], [], []
    w_base = b_base = 0
    for W, b, L in layers:
        K, M = W.shape
        assert K % N == 0 and M % N == 0, f"layer {L}: {K}x{M} not divisible by N={N}"
        kt_n, mt_n = K // N, M // N
        w_lines.append(f"// ---- layer {L}: {K} -> {M}, k_tiles={kt_n}, m_tiles={mt_n}, "
                       f"w_base={w_base} ----")
        w_lines.append(f"@{w_base:X}")
        for mt in range(mt_n):
            for kt in range(kt_n):
                for r in range(N):
                    row = [W[kt * N + r, mt * N + j] for j in range(N)]
                    w_lines.append(f"{hexw(pack(row, 8), 8 * N)}   // mt={mt} kt={kt} r={r}")
        b_lines.append(f"// ---- layer {L}: b_base={b_base} ----")
        b_lines.append(f"@{b_base:X}")
        for mt in range(mt_n):
            b_lines.append(f"{hexw(pack(b[mt * N:(mt + 1) * N], 32), 32 * N)}   // mt={mt}")
        m0, sh, relu = int(q["m0"][L]), int(q["shift"][L]), int(q["relu"][L])
        descs.append((layer_desc(kt_n, mt_n, w_base, b_base, m0, sh, relu),
                      f"layer {L}: k_tiles={kt_n} m_tiles={mt_n} w_base={w_base} "
                      f"b_base={b_base} m0={m0} shift={sh} relu={relu}"))
        w_base += kt_n * mt_n * N
        b_base += mt_n
    assert w_base <= W_DEPTH and b_base <= B_DEPTH, "network does not fit the memories"
    return w_lines, b_lines, descs


def write_file(path, header, lines):
    with open(path, "w", newline="\n") as f:
        for h in header:
            f.write(f"// {h}\n")
        for line in lines:
            f.write(line + "\n")


# ---------------------------------------------------------------------------
# read-back + controller model (independent check of the files)
# ---------------------------------------------------------------------------
def read_mem(path):
    """Minimal $readmemh reader: '//' comments, '@addr' jumps, one word per line."""
    mem, addr = {}, 0
    for line in open(path):
        line = line.split("//")[0].strip()
        if not line:
            continue
        if line.startswith("@"):
            addr = int(line[1:], 16)
            continue
        mem[addr] = int(line, 16)
        addr += 1
    return mem


def emulate_tpu(N, wmem, bmem, descs, x, num_layers=2, num_classes=NUM_CLASSES):
    """Same loop nest / addresses as rtl/ctrl/tpu_controller.sv (no cycles)."""
    banks = [{}, {}]
    for w in range(IN_DIM // N):                       # host writes the input to bank 0
        banks[0][w] = [int(v) for v in x[w * N:(w + 1) * N]]
    best_idx, best_val = 0, None
    for L in range(num_layers):
        d = descs[L]
        kt_n, mt_n = d & 0xFF, (d >> 8) & 0xFF
        wptr, b_base = (d >> 16) & 0xFFFF, (d >> 32) & 0xFF
        m0, sh, relu = (d >> 40) & 0xFFFFFFFF, (d >> 72) & 0x3F, (d >> 78) & 1
        src, dst = banks[L % 2], banks[(L + 1) % 2]
        for mt in range(mt_n):
            acc = [0] * N                              # S_TILE: clear accumulators
            for kt in range(kt_n):
                # S_WLOAD: rows presented N-1..0 shift down -> PE row r holds word wptr + r
                tile = [unpack(wmem[wptr + r], N, 8) for r in range(N)]
                xs = src[kt]                           # S_XSTREAM: act word kt
                for n in range(N):                     # the systolic array: y[n] = sum_r x[r]*W[r][n]
                    acc[n] += sum(xs[r] * tile[r][n] for r in range(N))
                wptr += N
            bias = unpack(bmem[b_base + mt], N, 32)
            out = [requant(acc[n], bias[n], m0, sh, relu) for n in range(N)]
            dst[mt] = out                              # write-back to the other bank
            if L == num_layers - 1:                    # argmax_stream (ties -> lowest index)
                for j in range(N):
                    c = mt * N + j
                    if c < num_classes and (best_val is None or out[j] > best_val):
                        best_idx, best_val = c, out[j]
    logits = sum((banks[num_layers % 2][w] for w in range(OUT_DIM // N)), [])
    return logits, best_idx


def main():
    ensure_dirs()
    q = load_int8_model()
    te = np.load(SYNTH_DIR / "test.npz")
    X, y = te["X"], te["y"]
    g = infer(q, X)

    # ---- per-N weight / bias / layer-table images
    for N in SUPPORTED_N:
        w_lines, b_lines, descs = build_images(q, N)
        common = [f"GestureTPU trained network for an {N}x{N} array - generated by "
                  f"python/export_hex.py, do not edit",
                  f"network {IN_DIM} -> {HID_DIM} (ReLU) -> {NUM_CLASSES} (padded to {OUT_DIM})"]
        write_file(MEM_DIR / f"weights_n{N}.hex",
                   common + [f"word = one tile row, {N} x INT8, element j at bits [8j +: 8] "
                             f"(leftmost hex pair = element {N - 1})"], w_lines)
        write_file(MEM_DIR / f"biases_n{N}.hex",
                   common + [f"word = {N} x INT32, element j at bits [32j +: 32]"], b_lines)
        write_file(MEM_DIR / f"layers_n{N}.hex",
                   common + ["one 79-bit layer_desc_t per line: {relu, shift[5:0], m0[31:0], "
                             "b_base[7:0], w_base[15:0], m_tiles[7:0], k_tiles[7:0]}"],
                   [f"{hexw(d, 79)}   // {c}" for d, c in descs])

    # ---- test vectors + golden results (independent of N)
    vec_lines = [hexw(pack(X[i], 8), 128) for i in range(len(y))]
    gold_lines = [hexw((int(y[i]) << 72) | (int(g["cls"][i]) << 64) | pack(g["logits"][i], 8), 80)
                  for i in range(len(y))]
    write_file(MEM_DIR / "test_vectors.hex",
               [f"{len(y)} synthetic test gestures - generated by python/export_hex.py",
                "one input per line: 16 x INT8 sensor codes, x[k] at bits [8k +: 8] "
                "(leftmost pair = x[15])"], vec_lines)
    write_file(MEM_DIR / "test_golden.hex",
               [f"golden-model results for test_vectors.hex ({len(y)} lines)",
                "{label[79:72], class[71:64], logits[63:0]}  logit j at bits [8j +: 8]",
                "classes: " + ", ".join(f"{i}={c}" for i, c in enumerate(CLASSES))],
               gold_lines)

    # ---- read everything back and run the controller model
    errors = 0
    for N in SUPPORTED_N:
        wmem = read_mem(MEM_DIR / f"weights_n{N}.hex")
        bmem = read_mem(MEM_DIR / f"biases_n{N}.hex")
        lt = read_mem(MEM_DIR / f"layers_n{N}.hex")
        descs = [lt[i] for i in range(len(lt))]
        for i in range(len(y)):
            logits, cls = emulate_tpu(N, wmem, bmem, descs, X[i])
            if logits != g["logits"][i].tolist() or cls != int(g["cls"][i]):
                errors += 1
        print(f"[export_hex] N={N}: {len(wmem)} weight words, {len(bmem)} bias words, "
              f"{len(descs)} layer descriptors")
    print(f"[export_hex] {len(y)} test vectors written; read-back through the controller "
          f"model at N={SUPPORTED_N}: {errors} mismatches -> {'PASS' if errors == 0 else 'FAIL'}")
    print(f"[export_hex] files in {MEM_DIR}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
