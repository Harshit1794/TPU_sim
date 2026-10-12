"""
=============================================================================
 python/tpu_sim_runner.py - run the REAL RTL (Vivado xsim) from Python
=============================================================================
 The engine behind the dashboard's "Run on TPU" button. It drives the same
 testbench as the regression (tb/tb_tpu_core_trained.sv) but with inputs
 chosen at run time:

   1. compile once per array size N  (xvlog + xelab -> snapshot), cached in
      sim/work/dashboard_N<N>/ and rebuilt only when an RTL/TB source changes
      (sha1 of the compile inputs, stored in dashboard_build.json)
   2. per run: copy the trained network (mem/*_n<N>.hex), write the inputs
      (test_vectors.hex) and the Python golden answers (test_golden.hex),
      run xsim on the cached snapshot (~2-6 s), parse
        xsim.log      -> PASS/FAIL, mismatch lines, simulated time
        results.csv   -> per-vector RTL logits, class, cycles, active PE-cycles
        pe_trace.csv  -> cycle-by-cycle trace of vector 0 (the array replay)

 The tool invocations copy sim/run_sim.ps1 exactly (relative paths because the
 repo path has spaces; xelab options in a file because cmd.exe splits "N=4").

 CLI (handy for debugging without the browser):
   python python/tpu_sim_runner.py --n 4 --count 100 [--offset 0] [--unlabelled]
                                   [--force-compile] [--timeout 60]
=============================================================================
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from export_hex import hexw, pack, write_file
from gtpu_common import (IN_DIM, MEM_DIR, OUT_DIM, REPO, SIM_WORK, SUPPORTED_N,
                         SYNTH_DIR, TB_MAX_VEC, UNLABELLED)

TEST = "tb_tpu_core_trained"
SNAP = f"{TEST}_snap"
STAMP = "dashboard_build.json"
REL = "..\\..\\..\\"                         # sim/work/<dir>/ -> repo root
VIVADO_CANDIDATES = [                       # same list as sim/run_sim.ps1
    "C:\\Xilinx\\2025.1\\Vivado\\bin",
    "C:\\Xilinx\\Vivado\\2025.1\\bin",
    "C:\\AMDDesignTools\\2025.1\\Vivado\\bin",
]
CREATE_NO_WINDOW = 0x08000000
OUTPUTS = ("results.csv", "pe_trace.csv", "xsim.log", "test_vectors.hex", "test_golden.hex")


class SimError(RuntimeError):
    """A tool failed; .detail carries a log tail for the user interface."""

    def __init__(self, msg, detail=""):
        super().__init__(msg)
        self.detail = detail


def find_vivado():
    cands = []
    if os.environ.get("XILINX_VIVADO"):
        cands.append(str(Path(os.environ["XILINX_VIVADO"]) / "bin"))
    cands += VIVADO_CANDIDATES
    for c in cands:
        if (Path(c) / "xvlog.bat").exists():
            return Path(c)
    return None


def _tail(path_or_text, n=3000):
    if isinstance(path_or_text, Path):
        try:
            return path_or_text.read_text(errors="replace")[-n:]
        except OSError:
            return ""
    return (path_or_text or "")[-n:]


def _num(v):
    v = v.strip()
    try:
        return int(v)
    except ValueError:
        return None                          # 'x' / 'z' from never-written data


def read_csv_columns(path):
    """CSV -> {column: [int | None]} (X/Z become None)."""
    with open(path) as f:
        head = f.readline().strip().split(",")
        cols = {h: [] for h in head}
        for line in f:
            if not line.strip():
                continue
            for h, v in zip(head, line.split(",")):
                cols[h].append(_num(v))
    return cols


class XsimRunner:
    def __init__(self, vivado_bin=None):
        self.bin = Path(vivado_bin) if vivado_bin else find_vivado()
        self.lock = threading.RLock()        # one xsim at a time (fair timings, shared dirs)

    # ------------------------------------------------------------------ paths
    @staticmethod
    def work_dir(N):
        return SIM_WORK / f"dashboard_N{N}"

    @staticmethod
    def compile_inputs():
        """Repo-relative source list, in compile order (sim/rtl_files.f + TB)."""
        srcs = []
        for line in (REPO / "sim" / "rtl_files.f").read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                srcs.append(line)
        return srcs + ["tb/common/tpu_ref_pkg.sv", f"tb/{TEST}.sv"]

    def _key(self, N):
        h = hashlib.sha1(f"N={N};bin={self.bin}".encode())
        for s in ["sim/rtl_files.f"] + self.compile_inputs():
            h.update(s.encode())
            h.update((REPO / s).read_bytes())
        return h.hexdigest()

    def snapshot_state(self, N):
        """'ready' | 'stale' | 'missing' (no Vivado -> 'missing')."""
        wd = self.work_dir(N)
        if self.bin is None or not (wd / "xsim.dir" / SNAP / "xsimk.exe").exists():
            return "missing"
        try:
            stamp = json.loads((wd / STAMP).read_text())
        except (OSError, ValueError):
            return "stale"
        return "ready" if stamp.get("key") == self._key(N) else "stale"

    # ------------------------------------------------------------------ tools
    def _tool(self, tool, args, wd, timeout):
        env = dict(os.environ)
        env.pop("NoDefaultCurrentDirectoryInExePath", None)   # see CLAUDE.md gotchas
        p = subprocess.Popen([str(self.bin / f"{tool}.bat"), *args], cwd=str(wd), env=env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # kill the whole tree, otherwise an orphaned xsimk.exe keeps wd locked
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            p.communicate()
            raise SimError(f"{tool} timed out after {timeout:.0f} s", _tail(wd / f"{tool}.log"))
        text = out.decode("utf-8", "replace")
        if p.returncode != 0:
            raise SimError(f"{tool} failed (exit {p.returncode})",
                           _tail(wd / f"{tool}.log") or _tail(text))
        return text

    # ---------------------------------------------------------------- compile
    def ensure_compiled(self, N, force=False):
        """Compile + elaborate if needed. Returns the seconds spent (0.0 if cached)."""
        if self.bin is None:
            raise SimError("Vivado not found - set XILINX_VIVADO or install Vivado 2025.1")
        if N not in SUPPORTED_N:
            raise SimError(f"N must be one of {SUPPORTED_N}")
        with self.lock:
            if not force and self.snapshot_state(N) == "ready":
                return 0.0
            t0 = time.perf_counter()
            wd = self.work_dir(N)
            wd.mkdir(parents=True, exist_ok=True)
            (wd / STAMP).unlink(missing_ok=True)
            srcs = [REL + s.replace("/", "\\") for s in self.compile_inputs()]
            self._tool("xvlog", ["--sv", *srcs, "--log", "xvlog.log"], wd, 300)
            (wd / "xelab_opts.f").write_text(
                "\n".join([TEST, f"--generic_top N={N}", "--debug typical",
                           "--timescale 1ns/1ps", f"--snapshot {SNAP}"]) + "\n", encoding="ascii")
            self._tool("xelab", ["-f", "xelab_opts.f", "--log", "xelab.log"], wd, 300)
            secs = time.perf_counter() - t0
            (wd / STAMP).write_text(json.dumps({"key": self._key(N), "seconds": round(secs, 2),
                                                "compiled_at": time.strftime("%Y-%m-%d %H:%M:%S")}))
            return secs

    # -------------------------------------------------------------------- run
    def run(self, N, X, labels, gold_logits, gold_cls, timeout=None):
        """Run the RTL on X (int [n,16], codes 0..127).

        labels      : true class 0..4 per vector, or UNLABELLED (0xFE)
        gold_logits : Python golden INT8 logits [n,8];  gold_cls: golden class [n]
        Returns a dict (see the end of this method). Raises SimError on tool failure.
        """
        X = np.asarray(X, dtype=np.int64).reshape(-1, IN_DIM)
        n = len(X)
        if not 1 <= n <= TB_MAX_VEC - 1:
            raise SimError(f"batch size must be 1..{TB_MAX_VEC - 1}")
        if X.min() < 0 or X.max() > 127:
            raise SimError("input codes must be 0..127")
        with self.lock:
            compile_s = self.ensure_compiled(N)
            wd = self.work_dir(N)
            try:
                for f in OUTPUTS:
                    (wd / f).unlink(missing_ok=True)
                for f in wd.glob("xsim_*.backup.*"):     # xsim keeps a backup per run
                    f.unlink(missing_ok=True)
            except PermissionError as e:
                raise SimError("simulation folder is locked - is another xsim still running?", str(e))
            for kind in ("weights", "biases", "layers"):
                shutil.copy(MEM_DIR / f"{kind}_n{N}.hex", wd / f"{kind}_n{N}.hex")
            write_file(wd / "test_vectors.hex", ["written by python/tpu_sim_runner.py"],
                       [hexw(pack(x, 8), 128) for x in X])
            write_file(wd / "test_golden.hex", ["written by python/tpu_sim_runner.py"],
                       [hexw((int(lb) << 72) | (int(c) << 64) | pack(lg, 8), 80)
                        for lb, c, lg in zip(labels, gold_cls, gold_logits)])

            t0 = time.perf_counter()
            self._tool("xsim", [SNAP, "--tclbatch", "../../xsim_nowave.tcl", "--log", "xsim.log"],
                       wd, timeout or (60 + 0.02 * n))
            xsim_s = time.perf_counter() - t0

            log = _tail(wd / "xsim.log", 10 ** 7)
            passed = "*** TEST PASSED ***" in log
            if not passed and "*** TEST FAILED ***" not in log:
                raise SimError("simulation ended without a PASS/FAIL verdict", _tail(log))
            m = re.search(r"\$finish called at time : (\d+) ns", log)
            if not (wd / "results.csv").exists():
                raise SimError("results.csv missing", _tail(log))
            res = read_csv_columns(wd / "results.csv")
            if len(res["vec"]) != n:
                raise SimError(f"results.csv has {len(res['vec'])} rows, expected {n}", _tail(log))
            trace = read_csv_columns(wd / "pe_trace.csv") if (wd / "pe_trace.csv").exists() else None

        logits = [[res[f"logit_{j}"][i] for j in range(OUT_DIM)] for i in range(n)]
        return {
            "N": N, "n": n, "passed": passed,
            "mismatch_lines": [l.strip() for l in log.splitlines() if "MISMATCH" in l][:20],
            "compile_s": round(compile_s, 2), "xsim_s": round(xsim_s, 2),
            "sim_ns": int(m.group(1)) if m else None,
            "cls": res["cls"], "score": res["score"], "logits": logits,
            "cycles": res["cycles"], "active": res["active"], "tiles": res["tiles"],
            "stalled": res["stalled"], "match": res["match"],
            "trace": trace, "log_tail": _tail(log, 2500),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    from golden_model import infer, load_int8_model

    ap = argparse.ArgumentParser(description="Run test gestures through the RTL in xsim.")
    ap.add_argument("--n", type=int, default=4, choices=SUPPORTED_N)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--unlabelled", action="store_true", help="send label 0xFE (no accuracy)")
    ap.add_argument("--force-compile", action="store_true")
    ap.add_argument("--timeout", type=float, default=None, help="xsim timeout in seconds")
    args = ap.parse_args()

    r = XsimRunner()
    if r.bin is None:
        raise SystemExit("Vivado not found")
    print(f"[runner] Vivado: {r.bin}   snapshot N={args.n}: {r.snapshot_state(args.n)}")
    if args.force_compile:
        print(f"[runner] compiled in {r.ensure_compiled(args.n, force=True):.1f} s")

    te = np.load(SYNTH_DIR / "test.npz")
    X = te["X"][args.offset:args.offset + args.count]
    y = te["y"][args.offset:args.offset + args.count]
    g = infer(load_int8_model(), X)
    labels = [UNLABELLED] * len(X) if args.unlabelled else y.tolist()
    try:
        out = r.run(args.n, X, labels, g["logits"], g["cls"], timeout=args.timeout)
    except SimError as e:
        print(f"[runner] ERROR: {e}\n{e.detail}")
        raise SystemExit(1)
    cls = np.array(out["cls"])
    eq = sum(1 for i in range(len(X)) if out["logits"][i] == g["logits"][i].tolist()
             and out["cls"][i] == int(g["cls"][i]))
    print(f"[runner] {'PASS' if out['passed'] else 'FAIL'}  N={args.n}  {len(X)} vectors  "
          f"compile {out['compile_s']} s  xsim {out['xsim_s']} s  sim time {out['sim_ns']} ns")
    print(f"[runner] RTL == golden (logits + class): {eq}/{len(X)}   cycles {sorted(set(out['cycles']))}")
    if not args.unlabelled:
        print(f"[runner] accuracy: {(cls == y).mean() * 100:.2f} %")
    for l in out["mismatch_lines"]:
        print("   ", l)
    raise SystemExit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
