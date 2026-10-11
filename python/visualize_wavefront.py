"""
=============================================================================
 python/visualize_wavefront.py - animate data moving through the systolic array
=============================================================================
 Reads the cycle-by-cycle trace written by the RTL simulation and draws:

   1. wavefront_detail_N<N>.gif   - a "zoomed-in" movie of the first cycles of
      an inference: weights shifting DOWN into the PEs, skewed activations
      entering from the LEFT and moving right, partial sums growing DOWNWARD,
      results leaving the bottom, FSM state + accumulators on the side.
   2. wavefront_overview_N<N>.gif - the whole inference: PE activity heat-map
      + a timeline of the controller FSM with a moving cursor.
   3. wavefront_spacetime_N<N>.png - static space-time diagram (x = cycle,
      y = PE) where the diagonal "waves" are easy to see (good for the report).

 Input (default): sim/work/tb_tpu_core_trained_N<N>/pe_trace.csv
   produced by:  powershell -ExecutionPolicy Bypass -File sim\\run_sim.ps1 -Test tb_tpu_core_trained [-N 8]
 Fallback      : sim/work/tb_tpu_core_N<N>/pe_activity.csv (activity only ->
                 overview GIF + space-time plot, no detail GIF)

 Usage:  python python/visualize_wavefront.py [--n 4] [--csv PATH]
                 [--detail-cycles 0 30] [--fps 2.5] [--overview-fps 15]
=============================================================================
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from gtpu_common import FIG_DIR, SIM_WORK, ensure_dirs

STATE_NAMES = ["IDLE", "LAYER", "TILE", "WLOAD", "XSTREAM", "WAITY", "REQ", "RQWAIT", "DONE"]
STATE_COLORS = ["#dddddd", "#9467bd", "#8c564b", "#1f77b4", "#ff7f0e", "#2ca02c",
                "#d62728", "#e377c2", "#7f7f7f"]
STATE_TEXT = {
    "LAYER":   "read this layer's descriptor (sizes, base addresses, m0/shift)",
    "TILE":    "new output tile: clear the N accumulators",
    "WLOAD":   "weight tile shifts DOWN into the PEs, one row per clock",
    "XSTREAM": "input slice x[kt*N .. kt*N+N-1] enters the skew buffer",
    "WAITY":   "activations move RIGHT, partial sums move DOWN (the wave)",
    "REQ":     "accumulators + bias -> requantiser (x m0, >> shift, clamp)",
    "RQWAIT":  "3-stage requant pipeline; INT8 results written back",
    "DONE":    "inference finished: class = argmax of the last layer",
    "IDLE":    "idle",
}


def load_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    # Right after power-up the datapath carries some never-written (X) data in
    # slots whose valid bit is 0 (e.g. the skew buffer at N=8). Those values are
    # never used or drawn, so map 'x'/'z' to 0 for parsing.
    def num(v):
        return int(v) if v.lstrip("-").isdigit() else 0
    head, data = rows[0], np.array([[num(v) for v in r] for r in rows[1:]], dtype=np.int64)
    return {h: data[:, i] for i, h in enumerate(head)}


def activity_matrix(t, N):
    """[cycles, N*N] 0/1 activity in row-major PE order."""
    if f"act_0_0" in t:
        return np.stack([t[f"act_{r}_{c}"] for r in range(N) for c in range(N)], axis=1)
    return np.stack([t[f"pe_{r}_{c}"] for r in range(N) for c in range(N)], axis=1)


# ---------------------------------------------------------------------------
# 3. static space-time diagram
# ---------------------------------------------------------------------------
def plot_spacetime(t, N, path):
    import matplotlib.pyplot as plt
    act = activity_matrix(t, N)
    cyc = t["cycle"]
    has_state = "state" in t
    fig, axes = plt.subplots(2 if has_state else 1, 1, figsize=(13, 4.8 if has_state else 4),
                             sharex=True, gridspec_kw={"height_ratios": [1, 6]} if has_state else None)
    ax = axes[1] if has_state else axes
    ax.imshow(act.T, aspect="auto", cmap="Oranges", interpolation="nearest",
              extent=[cyc[0] - 0.5, cyc[-1] + 0.5, N * N - 0.5, -0.5])
    ax.set_yticks(range(N * N), [f"PE[{r}][{c}]" for r in range(N) for c in range(N)],
                  fontsize=7 if N <= 4 else 4)
    ax.set_xlabel("clock cycle of the inference")
    ax.set_title("") if has_state else ax.set_title("PE activity (orange = MAC this cycle)")
    if has_state:
        st = t["state"]
        axes[0].imshow(st[None, :], aspect="auto", interpolation="nearest",
                       cmap=_state_cmap(), vmin=0, vmax=len(STATE_NAMES) - 1,
                       extent=[cyc[0] - 0.5, cyc[-1] + 0.5, 0, 1])
        axes[0].set_yticks([])
        fig.suptitle(f"One inference on the {N}x{N} array: controller FSM state (top strip) and "
                     f"PE activity (dark = PE did a MAC that cycle)", fontsize=11)
        from matplotlib.patches import Patch
        used = sorted(set(st.tolist()))
        fig.legend(handles=[Patch(color=STATE_COLORS[s], label=STATE_NAMES[s]) for s in used],
                   ncol=len(used), loc="lower center", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06 if has_state else 0, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _state_cmap():
    from matplotlib.colors import ListedColormap
    return ListedColormap(STATE_COLORS)


# ---------------------------------------------------------------------------
# 2. overview GIF (whole inference)
# ---------------------------------------------------------------------------
def make_overview(t, N, path, fps):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    act = activity_matrix(t, N)
    cyc = t["cycle"]
    has_state = "state" in t
    util_total = act.sum() / (len(cyc) * N * N)
    trail = np.zeros(act.shape)                # fading "afterglow" so the wave stays visible
    for i in range(len(cyc)):
        trail[i] = np.maximum(act[i], 0.55 * trail[i - 1] if i else 0)
    fig = plt.figure(figsize=(6.4, 5.0))
    ax = fig.add_axes([0.12, 0.30, 0.76, 0.58])
    im = ax.imshow(trail[0].reshape(N, N), cmap="Oranges", vmin=0, vmax=1.15)
    ax.set_xticks(range(N), [f"col {c}" for c in range(N)], fontsize=8)
    ax.set_yticks(range(N), [f"row {r}" for r in range(N)], fontsize=8)
    title = ax.set_title("")
    axt = fig.add_axes([0.08, 0.08, 0.84, 0.10])
    if has_state:
        axt.imshow(t["state"][None, :], aspect="auto", cmap=_state_cmap(), vmin=0,
                   vmax=len(STATE_NAMES) - 1, interpolation="nearest",
                   extent=[cyc[0] - 0.5, cyc[-1] + 0.5, 0, 1])
    else:
        axt.plot(cyc, act.sum(axis=1), color="tab:orange")
    axt.set_yticks([])
    axt.set_xlabel("cycle", fontsize=8)
    cursor = axt.axvline(0, color="k", lw=2)

    def update(i):
        im.set_data(trail[i].reshape(N, N))
        st = STATE_NAMES[t["state"][i]] if has_state else ""
        extra = (f"  layer {t['layer'][i]}  mt {t['mt'][i]}  kt {t['kt'][i]}" if has_state else "")
        title.set_text(f"{N}x{N} systolic array - cycle {cyc[i]:3d}  {st}{extra}\n"
                       f"active PEs: {act[i].sum():2d}/{N * N}   "
                       f"(average utilisation {100 * util_total:.1f} %)")
        cursor.set_xdata([cyc[i], cyc[i]])
        return im, title, cursor

    anim = FuncAnimation(fig, update, frames=len(cyc), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=72)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. detail GIF (values inside the PEs)
# ---------------------------------------------------------------------------
def make_detail(t, N, path, c0, c1, fps):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import FancyArrowPatch, Rectangle

    frames = [i for i, c in enumerate(t["cycle"]) if c0 <= c <= c1]
    fig = plt.figure(figsize=(12, 6.8))
    # requant outputs are only meaningful when written back (act_we): keep the last ones
    last_rq, cur = [], None
    for i in range(len(t["cycle"])):
        if t["act_we"][i]:
            cur = "  ".join(str(t[f"rq_{c}"][i]) for c in range(N))
        last_rq.append(cur or "- (none written yet)")

    def draw(i):
        fig.clear()
        ax = fig.add_axes([0.01, 0.02, 0.61, 0.90])
        ax.set_xlim(-1.5, N + 0.1)
        ax.set_ylim(N + 1.05, -1.0)
        ax.axis("off")
        st = STATE_NAMES[t["state"][i]]
        loading = st == "WLOAD"

        # ---- PEs
        for r in range(N):
            for c in range(N):
                active = t[f"act_{r}_{c}"][i] == 1
                face = "#ffb347" if active else ("#cfe2ff" if loading else "#f2f2f2")
                ax.add_patch(Rectangle((c + 0.05, r + 0.05), 0.9, 0.9, facecolor=face,
                                       edgecolor="#444444", lw=1.5 if active else 0.8))
                ax.text(c + 0.5, r + 0.24, f"w={t[f'w_{r}_{c}'][i]}", ha="center", va="center",
                        fontsize=9, color="#1f4e9c", weight="bold" if loading else None)
                if active:
                    ax.text(c + 0.5, r + 0.50, f"a={t[f'a_{r}_{c}'][i]}", ha="center",
                            va="center", fontsize=9)
                    ax.text(c + 0.5, r + 0.76, f"Σ={t[f'p_{r}_{c}'][i]}", ha="center",
                            va="center", fontsize=8.5, color="#a33000")
                # arrows: activation right, psum down
                if c < N - 1:
                    ax.add_patch(FancyArrowPatch((c + 0.95, r + 0.5), (c + 1.05, r + 0.5),
                                                 arrowstyle="-|>", mutation_scale=8, color="#888"))
                if r < N - 1:
                    ax.add_patch(FancyArrowPatch((c + 0.5, r + 0.95), (c + 0.5, r + 1.05),
                                                 arrowstyle="-|>", mutation_scale=8, color="#888"))

        # ---- skewed inputs on the left
        for r in range(N):
            v = t[f"xinv_{r}"][i] == 1
            ax.add_patch(FancyArrowPatch((-0.55, r + 0.5), (0.05, r + 0.5), arrowstyle="-|>",
                                         mutation_scale=12, color="#2ca02c" if v else "#cccccc", lw=2))
            ax.text(-0.65, r + 0.5, f"x={t[f'xin_{r}'][i]}" if v else "-", ha="right",
                    va="center", fontsize=10, color="#2ca02c" if v else "#aaaaaa",
                    weight="bold" if v else None)
        ax.text(-0.9, -0.3, "activations\n(skewed) →", ha="center", fontsize=9, color="#2ca02c")

        # ---- weights entering at the top / results leaving at the bottom
        ax.text(N / 2, -0.55, "↓ weights shift down during WLOAD ↓" if loading
                else "weights stay put (weight-stationary)", ha="center", fontsize=10,
                color="#1f4e9c")
        for c in range(N):
            out_v = t[f"act_{N - 1}_{c}"][i] == 1
            ax.text(c + 0.5, N + 0.3, f"y{c}={t[f'p_{N - 1}_{c}'][i]}" if out_v else "",
                    ha="center", va="center", fontsize=9.5, color="#a33000", weight="bold")
        ax.text(N / 2, N + 0.7, "↓ column results leave the bottom (then de-skew) ↓",
                ha="center", fontsize=9, color="#a33000")

        # ---- side panel
        sx = fig.add_axes([0.63, 0.08, 0.35, 0.84])
        sx.axis("off")
        y = 0.97
        sx.text(0, y, f"cycle {t['cycle'][i]}", fontsize=18, weight="bold", va="top")
        y -= 0.08
        sx.text(0, y, f"FSM: {st}", fontsize=14, va="top",
                color=STATE_COLORS[t["state"][i]], weight="bold")
        y -= 0.06
        sx.text(0, y, STATE_TEXT[st], fontsize=10, va="top", wrap=True)
        y -= 0.09
        sx.text(0, y, f"layer {t['layer'][i]}   output tile mt={t['mt'][i]}   "
                      f"input tile kt={t['kt'][i]}", fontsize=11, va="top")
        y -= 0.08
        n_act = sum(t[f"act_{r}_{c}"][i] for r in range(N) for c in range(N))
        sx.text(0, y, f"PEs doing a MAC: {n_act} / {N * N}", fontsize=11, va="top")
        y -= 0.09
        sx.text(0, y, "accumulators (INT32):", fontsize=11, va="top")
        y -= 0.055
        sx.text(0.03, y, "  ".join(str(t[f"acc_{c}"][i]) for c in range(N)), fontsize=10,
                va="top", family="monospace")
        y -= 0.08
        sx.text(0, y, "last INT8 results written back:", fontsize=11, va="top")
        y -= 0.055
        sx.text(0.03, y, last_rq[i], fontsize=10, va="top", family="monospace")
        y -= 0.1
        sx.text(0, y, "legend:  orange = MAC this cycle,  blue = loading weights\n"
                      "w = stationary weight,  a = activation,  Σ = partial sum",
                fontsize=9, va="top", color="#555555")
        fig.suptitle("GestureTPU - inside the weight-stationary systolic array (from the RTL simulation)",
                     fontsize=13)

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Animate the systolic-array wavefront.")
    ap.add_argument("--n", type=int, default=4, help="array size used in the simulation")
    ap.add_argument("--csv", type=Path, default=None, help="trace file (default: see header)")
    ap.add_argument("--detail-cycles", type=int, nargs=2, default=[0, 30], metavar=("FROM", "TO"))
    ap.add_argument("--fps", type=float, default=2.5, help="detail GIF frames per second")
    ap.add_argument("--overview-fps", type=float, default=15)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    ensure_dirs()
    N = args.n
    path = args.csv
    if path is None:
        cand = [SIM_WORK / f"tb_tpu_core_trained_N{N}" / "pe_trace.csv",
                SIM_WORK / f"tb_tpu_core_N{N}" / "pe_activity.csv"]
        path = next((p for p in cand if p.exists()), None)
        if path is None:
            raise SystemExit("no trace found - run: powershell -ExecutionPolicy Bypass -File "
                             f"sim\\run_sim.ps1 -Test tb_tpu_core_trained -N {N}")
    t = load_csv(path)
    print(f"[visualize] {path}  ({len(t['cycle'])} cycles, N={N})")

    out = FIG_DIR / f"wavefront_spacetime_N{N}.png"
    plot_spacetime(t, N, out)
    print(f"[visualize] wrote {out}")
    out = FIG_DIR / f"wavefront_overview_N{N}.gif"
    make_overview(t, N, out, args.overview_fps)
    print(f"[visualize] wrote {out}")
    if "a_0_0" in t:
        out = FIG_DIR / f"wavefront_detail_N{N}.gif"
        make_detail(t, N, out, args.detail_cycles[0], args.detail_cycles[1], args.fps)
        print(f"[visualize] wrote {out}")
    else:
        print("[visualize] (activity-only trace: detail GIF needs pe_trace.csv from tb_tpu_core_trained)")


if __name__ == "__main__":
    main()
