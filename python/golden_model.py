"""
=============================================================================
 python/golden_model.py - integer-only, BIT-EXACT model of the GestureTPU
=============================================================================
 This is the "golden model": it computes exactly what the hardware computes,
 using only integers, so its outputs can be compared bit-for-bit with the RTL
 (tb/tb_tpu_core_trained.sv) and with the SystemVerilog reference
 (tb/common/tpu_ref_pkg.sv :: requant_ref).

   layer:  acc[m] = sum_k x[k] * W[k][m]                (INT8 x INT8 -> INT32)
           q[m]   = requant(acc[m], b[m], m0, shift, relu)
   requant (identical to rtl/core/requant_relu.sv):
           sum = acc + bias
           p   = sum * m0
           r   = (p + 2^(shift-1)) >> shift      (>> = arithmetic = floor; no
                                                  rounding term if shift == 0)
           r   = clamp(r, -128, 127);  if relu: r = max(r, 0)
   class = argmax(logits[0:5]), ties -> lowest index (same as argmax_stream.sv)

 Why the tile order of the hardware does not matter here: integer addition is
 exact and associative and the INT32 accumulator never overflows for this
 network (|acc| <= 16*128*127 = 260096), so summing in tiles (hardware) or in
 one go (here) gives the identical number.

 Running this file:
   1. self-test of requant (the 12 directed cases of tb_requant_relu + 20000
      random cases against an independent Fraction-based formula)
   2. evaluates FLOAT vs INT8 accuracy on the test set (+ confusion matrices)
   3. writes data/model/golden_results.json, docs/figures/confusion_int8.png

 Usage:  python python/golden_model.py              (self-test + evaluation)
         python python/golden_model.py --explain 7  (step-by-step trace of test vector 7)
=============================================================================
"""
import argparse
import json
import random
from fractions import Fraction

import numpy as np

from gtpu_common import (CLASSES, CM_PER_LSB, FIG_DIR, INPUT_SCALE, MODEL_DIR,
                         NO_ECHO, NUM_CLASSES, SYNTH_DIR, ensure_dirs)


# ---------------------------------------------------------------------------
# bit-exact arithmetic
# ---------------------------------------------------------------------------
def requant(acc, bias, m0, shift, relu):
    """Scalar requantisation with unbounded Python ints (exact)."""
    s = int(acc) + int(bias)
    p = s * int(m0)
    r = (p + (1 << (shift - 1))) >> shift if shift > 0 else p
    r = max(-128, min(127, r))
    if relu and r < 0:
        r = 0
    return r


def requant_vec(acc, bias, m0, shift, relu):
    """Vectorised requant on numpy arrays (object dtype = exact Python ints)."""
    s = np.asarray(acc).astype(object) + np.asarray(bias).astype(object)
    p = s * int(m0)
    r = (p + (1 << (int(shift) - 1))) >> int(shift) if shift > 0 else p
    r = np.minimum(np.maximum(r, -128), 127)
    if relu:
        r = np.maximum(r, 0)
    return r.astype(np.int64)


def layer(x, Wq, bq, m0, shift, relu):
    """x: int array [..., K];  returns (acc INT32, q INT8) for one layer."""
    acc = x.astype(np.int64) @ Wq.astype(np.int64)
    assert np.all(np.abs(acc) < 2 ** 31), "INT32 accumulator overflow"
    return acc, requant_vec(acc, bq, m0, shift, relu)


def argmax_first(logits, num_classes=NUM_CLASSES):
    """argmax over the real classes; np.argmax returns the FIRST maximum = lowest index."""
    return np.argmax(logits[..., :num_classes], axis=-1)


def infer(q, X):
    """Integer inference for a batch X (int8 [B,16]). Returns a dict of every stage."""
    x = X.astype(np.int64)
    acc1, h = layer(x, q["W1q"], q["b1q"], q["m0"][0], q["shift"][0], q["relu"][0])
    acc2, z = layer(h, q["W2q"], q["b2q"], q["m0"][1], q["shift"][1], q["relu"][1])
    cls = argmax_first(z)
    score = np.take_along_axis(z, cls[..., None], axis=-1)[..., 0]
    return {"x": x, "acc1": acc1, "h": h, "acc2": acc2, "logits": z,
            "cls": cls, "score": score}


def load_int8_model():
    d = np.load(MODEL_DIR / "int8_model.npz")
    return {k: d[k] for k in d.files}


def float_logits(X):
    p = np.load(MODEL_DIR / "float_model.npz")
    x = X.astype(np.float64) * INPUT_SCALE
    h = np.maximum(x @ p["W1"] + p["b1"], 0.0)
    return h @ p["W2"] + p["b2"], h


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------
DIRECTED = [  # (acc, bias, m0, shift, relu, expected) - same cases as tb_requant_relu.sv
    (5, 0, 1, 0, 0, 5),
    (1000, 0, 1, 0, 0, 127),
    (-1000, 0, 1, 0, 0, -128),
    (-1000, 0, 1, 0, 1, 0),
    (3, 0, 1, 1, 0, 2),                      # 1.5  -> 2
    (-3, 0, 1, 1, 0, -1),                    # -1.5 -> -1 (round half UP)
    (-5, 0, 1, 1, 0, -2),                    # -2.5 -> -2
    (100, -40, 1 << 30, 31, 0, 30),          # 60 * 0.5
    (2**31 - 1, 2**31 - 1, 2**32 - 1, 63, 0, 2),
    (-2**31, -2**31, 2**32 - 1, 63, 0, -2),
    (-2**31, -2**31, 2**32 - 1, 40, 1, 0),
    (12345, 678, 0, 10, 0, 0),
]


def requant_by_fraction(acc, bias, m0, shift, relu):
    """Independent formulation: floor(exact_value + 1/2), then clamp."""
    v = Fraction((acc + bias) * m0, 1 << shift)
    r = (v + Fraction(1, 2)).__floor__() if shift > 0 else int(v)
    r = max(-128, min(127, r))
    return max(r, 0) if relu else r


def selftest(n_random=20000):
    errors = 0
    for a, b, m, s, r, exp in DIRECTED:
        got = requant(a, b, m, s, r)
        if got != exp:
            errors += 1
            print(f"  SELFTEST MISMATCH directed {(a, b, m, s, r)}: got {got}, expected {exp}")
    rng = random.Random(1234)
    for _ in range(n_random):
        a = rng.randint(-2**31, 2**31 - 1) >> rng.randint(0, 24)
        b = rng.randint(-2**31, 2**31 - 1) >> rng.randint(8, 31)
        m = rng.randint(0, 2**32 - 1)
        s = rng.randint(0, 63)
        r = rng.randint(0, 1)
        if requant(a, b, m, s, r) != requant_by_fraction(a, b, m, s, r):
            errors += 1
    # vectorised path must equal the scalar path
    acc = np.array([rng.randint(-300000, 300000) for _ in range(2000)])
    bias = np.array([rng.randint(-50000, 50000) for _ in range(2000)])
    vec = requant_vec(acc, bias, 1518500250, 38, 1)
    sca = [requant(a, b, 1518500250, 38, 1) for a, b in zip(acc, bias)]
    errors += int(np.sum(vec != np.array(sca)))
    n = len(DIRECTED) + n_random + 2000
    print(f"[golden_model] requant self-test: {n} cases, {errors} errors -> "
          f"{'PASS' if errors == 0 else 'FAIL'}")
    return errors == 0


# ---------------------------------------------------------------------------
# evaluation helpers
# ---------------------------------------------------------------------------
def confusion(y_true, y_pred, n=NUM_CLASSES):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def print_confusion(cm, title):
    print(f"  {title}  (rows = true class, columns = predicted)")
    print("          " + "".join(f"{c:>6}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"    {c:<6}" + "".join(f"{v:>6}" for v in cm[i]))


def plot_confusions(cm_f, cm_q, acc_f, acc_q, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, cm, title in ((axes[0], cm_f, f"float model  ({100 * acc_f:.1f} %)"),
                          (axes[1], cm_q, f"INT8 TPU model  ({100 * acc_q:.1f} %)")):
        ax.imshow(cm, cmap="Blues")
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(NUM_CLASSES), CLASSES)
        ax.set_yticks(range(NUM_CLASSES), CLASSES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(title)
    fig.suptitle("Test-set confusion matrices (synthetic gestures)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# --explain : human-readable trace of one inference (used in tpu_explained.md)
# ---------------------------------------------------------------------------
def explain(q, X, y, k):
    r = infer(q, X[k:k + 1])
    zf, hf = float_logits(X[k:k + 1])
    x = X[k].astype(int)
    print(f"=== Test vector {k}: true class {CLASSES[y[k]]} ===")
    print("1) sensor codes (INT8 input, 1 LSB = 0.5 cm, 127 = no echo):")
    print("   x  =", x.tolist())
    print("   cm =", [("--" if v == NO_ECHO else float(v * CM_PER_LSB)) for v in x])
    print(f"2) layer 1: acc1 = x @ W1q  (INT32), then requant with m0={int(q['m0'][0])}, "
          f"shift={int(q['shift'][0])}, ReLU")
    print("   acc1        =", r["acc1"][0].tolist())
    print("   b1q         =", q["b1q"].astype(int).tolist())
    print("   h (INT8)    =", r["h"][0].tolist())
    print("   h (float nw)=", np.round(hf[0] / float(q["s_h"]), 1).tolist(), " <- float h / s_h, for comparison")
    j = int(np.argmax(r["h"][0]))                     # the most active hidden neuron
    a, b, m0, sh = int(r["acc1"][0][j]), int(q["b1q"][j]), int(q["m0"][0]), int(q["shift"][0])
    print(f"   e.g. neuron {j}: ({a} + {b}) * {m0} = {(a + b) * m0};  "
          f"+ 2^{sh - 1} then >> {sh}  -> {requant(a, b, m0, sh, 1)}   "
          f"(= {(a + b) * m0 / 2 ** sh:.3f} rounded)")
    print(f"3) layer 2: acc2 = h @ W2q, requant m0={int(q['m0'][1])}, shift={int(q['shift'][1])}, no ReLU")
    print("   acc2        =", r["acc2"][0].tolist())
    print("   logits INT8 =", r["logits"][0].tolist(), " (last 3 = padding, always 0)")
    print("   float logits/s_z =", np.round(zf[0] / float(q["s_z"]), 1).tolist())
    print(f"4) argmax over the first {NUM_CLASSES}: class {int(r['cls'][0])} = "
          f"{CLASSES[int(r['cls'][0])]} (score {int(r['score'][0])})")


def main():
    ap = argparse.ArgumentParser(description="Bit-exact integer model of the GestureTPU.")
    ap.add_argument("--explain", type=int, default=None, metavar="K",
                    help="print a step-by-step trace of test vector K and exit")
    args = ap.parse_args()
    ensure_dirs()

    q = load_int8_model()
    te = np.load(SYNTH_DIR / "test.npz")
    X, y = te["X"], te["y"]
    if args.explain is not None:
        explain(q, X, y, args.explain)
        return

    ok = selftest()

    r = infer(q, X)
    zf, _ = float_logits(X)
    pred_f = zf.argmax(axis=1)
    acc_f = float((pred_f == y).mean())
    acc_q = float((r["cls"] == y).mean())
    agree = float((pred_f == r["cls"]).mean())
    cm_f, cm_q = confusion(y, pred_f), confusion(y, r["cls"])

    tr = np.load(SYNTH_DIR / "train.npz")
    acc_q_train = float((infer(q, tr["X"])["cls"] == tr["y"]).mean())

    print(f"[golden_model] test set: {len(y)} windows")
    print(f"[golden_model] FLOAT accuracy        : {100 * acc_f:.2f} %")
    print(f"[golden_model] INT8 (TPU) accuracy   : {100 * acc_q:.2f} %   "
          f"(train {100 * acc_q_train:.2f} %)")
    print(f"[golden_model] float/INT8 agreement  : {100 * agree:.2f} % of predictions identical")
    print_confusion(cm_q, "INT8 golden model, test set")
    assert np.all(r["logits"][:, NUM_CLASSES:] == 0), "padded logits must be 0"

    plot_confusions(cm_f, cm_q, acc_f, acc_q, FIG_DIR / "confusion_int8.png")
    res = {"n_test": int(len(y)), "float_acc": acc_f, "int8_acc": acc_q,
           "int8_train_acc": acc_q_train, "float_int8_agreement": agree,
           "int8_correct": int((r["cls"] == y).sum()),
           "confusion_int8": cm_q.tolist(), "confusion_float": cm_f.tolist(),
           "classes": CLASSES}
    with open(MODEL_DIR / "golden_results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"[golden_model] wrote {MODEL_DIR / 'golden_results.json'}, "
          f"{FIG_DIR / 'confusion_int8.png'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
