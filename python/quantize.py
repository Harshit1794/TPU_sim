"""
=============================================================================
 python/quantize.py - post-training INT8 quantisation of the gesture MLP
=============================================================================
 Turns the float network into the integers the TPU actually stores:

   real value  r  ~=  scale * q          (q = small integer, symmetric, no zero-point)

   input     : s_x  = 1/128  (fixed: the sensor code 0..127 IS the INT8 input)
   weights   : s_w  = max|W| / 127,  W_q = round(W / s_w)          INT8 per layer
   biases    : s_acc = s_in * s_w,   b_q = round(b / s_acc)        INT32 (same scale
               as the accumulator, so the hardware can simply add it)
   outputs   : s_out = max(calibration activations) / 127           (max calibration)
   requant   : M = s_acc / s_out  (a real number < 1)  ->  M ~= m0 / 2^shift
               with m0 in [2^30, 2^31) so it fits the 32-bit unsigned m0 field
               and keeps ~31 bits of precision.

 The hardware then computes per output:  q = clamp(round((acc + b_q) * m0 / 2^shift))
 (see golden_model.requant, rtl/core/requant_relu.sv, architecture_vivado.md §6).

 The output layer (5 classes) is padded to 8 columns with ZERO weights and
 biases, so the padded logits are always exactly 0 and argmax ignores them.

 Inputs : data/model/float_model.npz, data/synthetic/train.npz (calibration)
 Outputs: data/model/int8_model.npz   (W1q, b1q, W2q, b2q, m0, shift, relu, scales)
          data/model/int8_model.json  (same, human-readable)

 Usage:  python python/quantize.py
=============================================================================
"""
import json
import math

import numpy as np

from gtpu_common import (HID_DIM, IN_DIM, INPUT_SCALE, MODEL_DIR, NUM_CLASSES,
                         OUT_DIM, SYNTH_DIR, ensure_dirs)

QMAX = 127


def quantize_multiplier(M):
    """Real multiplier M (> 0) -> (m0, shift) with M ~= m0 / 2^shift, m0 in [2^30, 2^31)."""
    if M <= 0:
        raise ValueError("requant multiplier must be positive")
    shift = 30 - math.floor(math.log2(M))      # puts M * 2^shift into [2^30, 2^31)
    m0 = round(M * 2.0 ** shift)
    if m0 == 1 << 31:                          # rounding overflowed the range
        m0 >>= 1
        shift -= 1
    if shift > 63:                             # tiny M: give up precision, keep shift legal
        m0 = round(M * 2.0 ** 63)
        shift = 63
    if not (1 <= shift <= 63 and 0 <= m0 < (1 << 32)):
        raise ValueError(f"cannot represent M={M} as m0/2^shift")
    return int(m0), int(shift)


def quantize_weights(W):
    s = float(np.abs(W).max()) / QMAX
    Wq = np.clip(np.round(W / s), -QMAX, QMAX).astype(np.int8)
    return Wq, s


def quantize(p, X_calib):
    """p = float params (W1,b1,W2,b2). Returns the integer model dict."""
    x = X_calib.astype(np.float64) * INPUT_SCALE

    # ---- layer 1 : 16 -> 16, ReLU
    W1q, s_w1 = quantize_weights(p["W1"])
    s_acc1 = INPUT_SCALE * s_w1
    b1q = np.round(p["b1"] / s_acc1).astype(np.int64)
    h = np.maximum(x @ p["W1"] + p["b1"], 0.0)          # float hidden activations
    s_h = float(h.max()) / QMAX                         # max calibration
    m0_1, sh_1 = quantize_multiplier(s_acc1 / s_h)

    # ---- layer 2 : 16 -> 5 (padded to 8), no ReLU
    W2q5, s_w2 = quantize_weights(p["W2"])
    s_acc2 = s_h * s_w2
    b2q5 = np.round(p["b2"] / s_acc2).astype(np.int64)
    z = h @ p["W2"] + p["b2"]                           # float logits
    s_z = float(np.abs(z).max()) / QMAX
    m0_2, sh_2 = quantize_multiplier(s_acc2 / s_z)

    W2q = np.zeros((HID_DIM, OUT_DIM), dtype=np.int8)   # pad 5 -> 8 output columns
    W2q[:, :NUM_CLASSES] = W2q5
    b2q = np.zeros(OUT_DIM, dtype=np.int64)
    b2q[:NUM_CLASSES] = b2q5

    for b in (b1q, b2q):
        assert np.all(np.abs(b) < 2 ** 31), "bias does not fit INT32"

    return {
        "W1q": W1q, "b1q": b1q.astype(np.int32), "W2q": W2q, "b2q": b2q.astype(np.int32),
        "m0": np.array([m0_1, m0_2], dtype=np.int64),
        "shift": np.array([sh_1, sh_2], dtype=np.int64),
        "relu": np.array([1, 0], dtype=np.int64),
        # the real-valued scales (documentation / explanation only)
        "s_x": INPUT_SCALE, "s_w1": s_w1, "s_h": s_h, "s_w2": s_w2, "s_z": s_z,
        "M": np.array([s_acc1 / s_h, s_acc2 / s_z]),
    }


def main():
    ensure_dirs()
    p = dict(np.load(MODEL_DIR / "float_model.npz"))
    Xcal = np.load(SYNTH_DIR / "train.npz")["X"]
    q = quantize(p, Xcal)
    np.savez(MODEL_DIR / "int8_model.npz", **q)

    summary = {
        "network": f"{IN_DIM} -> {HID_DIM} (ReLU) -> {NUM_CLASSES} (padded to {OUT_DIM})",
        "scales": {k: float(q[k]) for k in ("s_x", "s_w1", "s_h", "s_w2", "s_z")},
        "layers": [],
    }
    for L, (Wk, bk) in enumerate((("W1q", "b1q"), ("W2q", "b2q"))):
        M, m0, sh = float(q["M"][L]), int(q["m0"][L]), int(q["shift"][L])
        approx = m0 / 2.0 ** sh
        summary["layers"].append({
            "layer": L, "relu": int(q["relu"][L]),
            "M_real": M, "m0": m0, "m0_hex": f"0x{m0:08X}", "shift": sh,
            "M_approx": approx, "rel_error": abs(approx - M) / M,
            "weights_rows_k_cols_m": q[Wk].astype(int).tolist(),
            "bias": q[bk].astype(int).tolist(),
        })
        print(f"[quantize] layer {L}: W range {q[Wk].min():4d}..{q[Wk].max():4d}   "
              f"bias range {q[bk].min():7d}..{q[bk].max():7d}   "
              f"M = {M:.6e} ~= {m0} / 2^{sh}  (rel. error {abs(approx - M) / M:.1e})")
    with open(MODEL_DIR / "int8_model.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[quantize] scales: s_x={q['s_x']:.6f} s_w1={q['s_w1']:.6f} s_h={q['s_h']:.6f} "
          f"s_w2={q['s_w2']:.6f} s_z={q['s_z']:.6f}")
    print(f"[quantize] wrote {MODEL_DIR / 'int8_model.npz'} and int8_model.json")


if __name__ == "__main__":
    main()
