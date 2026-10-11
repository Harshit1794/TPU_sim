"""
=============================================================================
 python/train_mlp.py - train the 16 -> 16 (ReLU) -> 5 gesture MLP in numpy
=============================================================================
 Pure numpy (no PyTorch/TensorFlow needed), so every line of the maths is
 visible:

   input   x  = x_int8 / 128                       (16 values in [0, 1))
   hidden  h  = ReLU(x @ W1 + b1)                  W1: 16x16, b1: 16
   logits  z  = h @ W2 + b2                        W2: 16x5,  b2: 5
   loss       = softmax cross-entropy  (+ small L2 weight decay)
   optimiser  = Adam, mini-batches of 128

 Weight convention: W[k][m] connects input k -> output m, i.e. y = x @ W.
 That is exactly the orientation the systolic array uses (PE[k][n] = W[k][n]).

 Inputs : data/synthetic/train.npz, test.npz       (gesture_synth.py)
 Outputs: data/model/float_model.npz               (W1, b1, W2, b2)
          docs/figures/training_curve.png

 Usage:  python python/train_mlp.py [--epochs 200] [--lr 0.01]
=============================================================================
"""
import argparse

import numpy as np

from gtpu_common import (CLASSES, FIG_DIR, HID_DIM, IN_DIM, INPUT_SCALE,
                         MODEL_DIR, NUM_CLASSES, SYNTH_DIR, ensure_dirs)


# ---------------------------------------------------------------------------
# float model
# ---------------------------------------------------------------------------
def forward(p, x):
    """Returns (logits, cache) for a batch x of shape [B, 16] (float)."""
    a1 = x @ p["W1"] + p["b1"]
    h = np.maximum(a1, 0.0)
    z = h @ p["W2"] + p["b2"]
    return z, (x, a1, h)


def predict(p, X_int8):
    z, _ = forward(p, X_int8.astype(np.float64) * INPUT_SCALE)
    return z.argmax(axis=1)


def loss_and_grads(p, x, y, weight_decay):
    z, (x, a1, h) = forward(p, x)
    z = z - z.max(axis=1, keepdims=True)              # numerically stable softmax
    e = np.exp(z)
    prob = e / e.sum(axis=1, keepdims=True)
    B = len(y)
    loss = -np.log(prob[np.arange(B), y] + 1e-12).mean()
    loss += 0.5 * weight_decay * (np.sum(p["W1"] ** 2) + np.sum(p["W2"] ** 2))

    dz = prob
    dz[np.arange(B), y] -= 1.0
    dz /= B                                           # d loss / d logits
    g = {}
    g["W2"] = h.T @ dz + weight_decay * p["W2"]
    g["b2"] = dz.sum(axis=0)
    dh = dz @ p["W2"].T
    da1 = dh * (a1 > 0)                               # ReLU gradient
    g["W1"] = x.T @ da1 + weight_decay * p["W1"]
    g["b1"] = da1.sum(axis=0)
    return loss, g


def init_params(rng):
    # He initialisation (good default for ReLU layers). b1 starts slightly
    # positive so fewer hidden neurons "die" (output 0 for every input) early on.
    return {
        "W1": rng.normal(0, np.sqrt(2.0 / IN_DIM), (IN_DIM, HID_DIM)),
        "b1": np.full(HID_DIM, 0.1),
        "W2": rng.normal(0, np.sqrt(2.0 / HID_DIM), (HID_DIM, NUM_CLASSES)),
        "b2": np.zeros(NUM_CLASSES),
    }


def confusion(y_true, y_pred, n=NUM_CLASSES):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def print_confusion(cm, title):
    print(f"  {title}  (rows = true class, columns = predicted)")
    print("          " + "".join(f"{c:>6}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"    {c:<6}" + "".join(f"{v:>6}" for v in cm[i]))


def train(Xtr, ytr, Xte, yte, epochs, lr, batch, weight_decay, seed):
    rng = np.random.default_rng(seed)
    p = init_params(rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}   # Adam 1st moment
    v = {k: np.zeros_like(v) for k, v in p.items()}   # Adam 2nd moment
    b1, b2, eps = 0.9, 0.999, 1e-8
    x_all = Xtr.astype(np.float64) * INPUT_SCALE
    hist = {"loss": [], "train_acc": [], "test_acc": []}
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(len(ytr))
        ep_loss = 0.0
        for s in range(0, len(ytr), batch):
            idx = perm[s:s + batch]
            loss, g = loss_and_grads(p, x_all[idx], ytr[idx], weight_decay)
            ep_loss += loss * len(idx)
            step += 1
            for k in p:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
                mh = m[k] / (1 - b1 ** step)
                vh = v[k] / (1 - b2 ** step)
                p[k] -= lr * mh / (np.sqrt(vh) + eps)
        if ep == int(0.7 * epochs):                    # simple step LR decay
            lr *= 0.3
        hist["loss"].append(ep_loss / len(ytr))
        hist["train_acc"].append((predict(p, Xtr) == ytr).mean())
        hist["test_acc"].append((predict(p, Xte) == yte).mean())
        if ep % 25 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:4d}  loss {hist['loss'][-1]:.4f}  "
                  f"train {100 * hist['train_acc'][-1]:5.1f} %  "
                  f"test {100 * hist['test_acc'][-1]:5.1f} %")
    return p, hist


def plot_history(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(hist["loss"])
    a1.set_xlabel("epoch"); a1.set_ylabel("cross-entropy loss"); a1.grid(alpha=0.3)
    a1.set_title("training loss")
    a2.plot(100 * np.array(hist["train_acc"]), label="train")
    a2.plot(100 * np.array(hist["test_acc"]), label="test")
    a2.set_xlabel("epoch"); a2.set_ylabel("accuracy (%)"); a2.grid(alpha=0.3)
    a2.set_title("float accuracy"); a2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Train the 16-16-5 gesture MLP (numpy).")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    ensure_dirs()

    tr = np.load(SYNTH_DIR / "train.npz")
    te = np.load(SYNTH_DIR / "test.npz")
    Xtr, ytr, Xte, yte = tr["X"], tr["y"], te["X"], te["y"]
    print(f"[train_mlp] {len(ytr)} train / {len(yte)} test windows, "
          f"network {IN_DIM} -> {HID_DIM} (ReLU) -> {NUM_CLASSES}")

    p, hist = train(Xtr, ytr, Xte, yte, args.epochs, args.lr, args.batch,
                    args.weight_decay, args.seed)

    acc_tr = (predict(p, Xtr) == ytr).mean()
    acc_te = (predict(p, Xte) == yte).mean()
    print(f"[train_mlp] FLOAT accuracy: train {100 * acc_tr:.2f} %   test {100 * acc_te:.2f} %")
    print_confusion(confusion(yte, predict(p, Xte)), "float model, test set")

    np.savez(MODEL_DIR / "float_model.npz", **p)
    plot_history(hist, FIG_DIR / "training_curve.png")
    print(f"[train_mlp] wrote {MODEL_DIR / 'float_model.npz'}")
    print(f"[train_mlp] plot  {FIG_DIR / 'training_curve.png'}")


if __name__ == "__main__":
    main()
