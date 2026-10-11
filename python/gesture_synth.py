"""
=============================================================================
 python/gesture_synth.py - synthetic ultrasonic hand-gesture generator
=============================================================================
 Produces 16-sample HC-SR04 distance windows for the 5 gesture classes and
 encodes them exactly like the ESP32 will:  x = round(distance_cm / 0.5),
 clamped to 0..127, with "no echo / out of range" = 127.

   IDLE : no hand. Nothing in range (127) or a far background (55-70 cm).
   HOLD : hand held still at 8-40 cm (small tremor + slow drift).
   PUSH : hand moves TOWARDS the sensor (distance drops by >= 10 cm).
   PULL : hand moves AWAY from the sensor (distance rises by >= 10 cm).
   WAVE : hand sweeps ACROSS the beam 1-2 times (short blips, rest = 127).

 Realism / augmentation: random levels, speeds and timing offsets, hand
 tremor, slow drift, HC-SR04 dropouts (missed echo -> 127) and rare spurious
 echoes. Synthetic data removes the "collect a dataset" risk; real ESP32
 recordings can be added later for fine-tuning.

 Outputs:
   data/synthetic/train.npz, test.npz     (X: int8 [n,16], y: int [n])
   docs/figures/gesture_examples.png      (4 examples per class)

 Usage:  python python/gesture_synth.py [--train-per-class 1000] [--test-per-class 200]
=============================================================================
"""
import argparse

import numpy as np

from gtpu_common import (CLASSES, CM_PER_LSB, FIG_DIR, IN_DIM, NO_ECHO,
                         SAMPLE_PERIOD_MS, SYNTH_DIR, ensure_dirs)

T = IN_DIM                    # samples per window
NO_HAND = np.inf              # internal marker for "no echo"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def smoothstep(t, centre, width):
    """0 -> 1 transition centred at `centre` lasting about `width` samples."""
    u = np.clip((t - centre) / width + 0.5, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def tremor(rng, n):
    """Hand tremor: gaussian noise with a random strength (cm)."""
    return rng.normal(0.0, rng.uniform(0.2, 1.0), n)


def sensor_artifacts(rng, d):
    """HC-SR04 imperfections applied to a distance trace (cm, inf = no echo)."""
    d = d.copy()
    hand = np.isfinite(d)
    # missed echo: the sensor times out and reports "nothing"
    drop = hand & (rng.random(T) < 0.03)
    d[drop] = NO_HAND
    # rare spurious echo (multipath / another object)
    spur = rng.random(T) < 0.01
    d[spur] = rng.uniform(5.0, 60.0, spur.sum())
    return d


def encode(d):
    """Distance (cm, inf = no echo) -> INT8 sensor code 0..127 (ESP32 encoding)."""
    x = np.where(np.isfinite(d), np.round(d / CM_PER_LSB), NO_ECHO)
    return np.clip(x, 0, NO_ECHO).astype(np.int8)


# ---------------------------------------------------------------------------
# one generator per class: each returns a float distance trace (cm)
# ---------------------------------------------------------------------------
t = np.arange(T, dtype=float)


def gen_idle(rng):
    if rng.random() < 0.6:                       # nothing in range at all
        return np.full(T, NO_HAND)
    level = rng.uniform(55.0, 70.0)              # far wall / ceiling, often > 63.5 cm
    return level + rng.normal(0.0, 0.8, T)


def gen_hold(rng):
    level = rng.uniform(8.0, 40.0)
    drift = rng.uniform(-3.0, 3.0) * (t / (T - 1))
    return level + drift + tremor(rng, T)


def gen_push(rng):
    d0 = rng.uniform(22.0, 55.0)                 # start far ...
    d1 = rng.uniform(4.0, d0 - 10.0)             # ... end at least 10 cm closer
    centre = rng.uniform(3.0, 12.0)
    width = rng.uniform(2.0, 9.0)
    d = d0 + (d1 - d0) * smoothstep(t, centre, width) + tremor(rng, T)
    if rng.random() < 0.25:                      # hand enters the beam late
        d[: rng.integers(1, 4)] = NO_HAND
    return d


def gen_pull(rng):
    d0 = rng.uniform(4.0, 40.0)                  # start close ...
    d1 = rng.uniform(d0 + 10.0, 60.0)            # ... end at least 10 cm further
    centre = rng.uniform(3.0, 12.0)
    width = rng.uniform(2.0, 9.0)
    d = d0 + (d1 - d0) * smoothstep(t, centre, width) + tremor(rng, T)
    if rng.random() < 0.25:                      # hand leaves the beam early
        d[T - rng.integers(1, 4):] = NO_HAND
    return d


def gen_wave(rng):
    d = np.full(T, NO_HAND)
    n_pass = 1 if rng.random() < 0.5 else 2
    pos = rng.integers(0, 6)
    for _ in range(n_pass):
        width = rng.integers(2, 6)               # hand in the beam for 2-5 samples
        level = rng.uniform(8.0, 40.0)
        end = min(T, pos + width)
        d[pos:end] = level + tremor(rng, end - pos)
        pos = end + rng.integers(2, 5)           # gap before the next pass
        if pos >= T - 1:
            break
    return d


GENERATORS = [gen_idle, gen_hold, gen_push, gen_pull, gen_wave]   # order = CLASSES


def make_dataset(per_class, seed):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c, gen in enumerate(GENERATORS):
        for _ in range(per_class):
            X.append(encode(sensor_artifacts(rng, gen(rng))))
            y.append(c)
    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    perm = rng.permutation(len(y))                # shuffle classes together
    return X[perm], y[perm]


def plot_examples(X, y, path, per_class=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(12, 9),
                             sharex=True, sharey=True)
    ms = np.arange(T) * SAMPLE_PERIOD_MS
    for c, name in enumerate(CLASSES):
        idx = np.flatnonzero(y == c)[:per_class]
        for i, k in enumerate(idx):
            ax = axes[c, i]
            v = X[k].astype(int)
            echo = v < NO_ECHO
            ax.plot(ms, v * CM_PER_LSB, color="0.8", lw=1, zorder=1)
            ax.scatter(ms[echo], v[echo] * CM_PER_LSB, s=14, color="tab:blue", zorder=2)
            ax.scatter(ms[~echo], v[~echo] * CM_PER_LSB, s=14, marker="x",
                       color="tab:red", zorder=2)
            ax.set_ylim(0, 66)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_ylabel(f"{name}\ndistance (cm)")
            if c == len(CLASSES) - 1:
                ax.set_xlabel("time (ms)")
    fig.suptitle("Synthetic HC-SR04 gesture windows (16 samples @ 20 Hz)\n"
                 "blue = echo, red x = no echo (code 127 = 63.5 cm)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("--train-per-class", type=int, default=1000)
    ap.add_argument("--test-per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=305)
    args = ap.parse_args()
    ensure_dirs()

    Xtr, ytr = make_dataset(args.train_per_class, args.seed)
    Xte, yte = make_dataset(args.test_per_class, args.seed + 1)
    np.savez_compressed(SYNTH_DIR / "train.npz", X=Xtr, y=ytr)
    np.savez_compressed(SYNTH_DIR / "test.npz", X=Xte, y=yte)
    plot_examples(Xte, yte, FIG_DIR / "gesture_examples.png")

    print(f"[gesture_synth] train {Xtr.shape}  test {Xte.shape}  "
          f"(values {Xtr.min()}..{Xtr.max()}, classes {CLASSES})")
    print(f"[gesture_synth] wrote {SYNTH_DIR / 'train.npz'}, {SYNTH_DIR / 'test.npz'}")
    print(f"[gesture_synth] plot  {FIG_DIR / 'gesture_examples.png'}")


if __name__ == "__main__":
    main()
