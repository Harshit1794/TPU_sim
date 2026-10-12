"""
=============================================================================
 python/dashboard_server.py - GestureTPU simulation dashboard (local web app)
=============================================================================
 Start:   python python/dashboard_server.py          -> opens http://127.0.0.1:8305
 Options: --port 8305  --no-browser  --python-only  --selftest

 A small web server (Python standard library only) that serves the dashboard
 page (dashboard/) and a JSON API around two engines:

   golden  : python/golden_model.py - integer-exact, answers in milliseconds
   rtl     : python/tpu_sim_runner.py - the real Verilog in Vivado xsim
             (tb/tb_tpu_core_trained.sv), a few seconds per run, checked
             bit-exact against the golden model, with the cycle trace

 API (all JSON; errors -> {"ok": false, "error": ..., "detail": <log tail>}):
   GET  /api/status                   engines, snapshot states, model check, metadata
   GET  /api/model                    INT8 weights (for the tile mini-map)
   GET  /api/trace?N=4                newest cycle trace (last run, else regression's)
   GET  /api/last?N=4                 last /api/run result for N (demo / screenshots)
   POST /api/generate                 {cls|null, noise, seed|null} or {source:"test", index}
   POST /api/predict                  {codes[16]}                     -> golden result
   POST /api/run                      {codes[16], N, label|null}     -> RTL + golden + stats + trace
   POST /api/batch                    {engine, source, count, offset, noise, seed, N}
   POST /api/compile                  {N}                             -> force a rebuild

 --selftest starts the server on a free port and checks every endpoint
 end-to-end over HTTP (including real xsim runs when Vivado is installed).
=============================================================================
"""
import argparse
import json
import math
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from export_hex import emulate_tpu, read_mem
from gesture_synth import GENERATORS, encode, sensor_artifacts
from golden_model import float_logits, infer, load_int8_model
from gtpu_common import (CLASSES, CLOCKS_MHZ, CM_PER_LSB, DASH_PORT, HID_DIM, IN_DIM,
                         MEM_DIR, MODEL_DIR, NO_ECHO, NUM_CLASSES, OUT_DIM, REPO,
                         SAMPLE_PERIOD_MS, SIM_WORK, STATE_NAMES, STATE_TEXT,
                         SUPPORTED_N, SYNTH_DIR, TB_MAX_VEC, UNLABELLED)
from tpu_sim_runner import SimError, XsimRunner, read_csv_columns

DASH_DIR = REPO / "dashboard"
MAX_BATCH = 4000
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
        ".json": "application/json", ".ico": "image/x-icon"}


class ApiError(Exception):
    def __init__(self, status, msg, detail=""):
        super().__init__(msg)
        self.status, self.detail = status, detail


# ---------------------------------------------------------------------------
# models + data (golden engine)
# ---------------------------------------------------------------------------
class Models:
    def __init__(self):
        self.q = load_int8_model()
        te = np.load(SYNTH_DIR / "test.npz")
        self.X_test, self.y_test = te["X"], te["y"]
        self.check = self.consistency_check()

    def consistency_check(self, n=25):
        """mem/*.hex (what the RTL loads) must encode the same network as int8_model.npz."""
        g = infer(self.q, self.X_test[:n])
        for N in SUPPORTED_N:
            try:
                wmem = read_mem(MEM_DIR / f"weights_n{N}.hex")
                bmem = read_mem(MEM_DIR / f"biases_n{N}.hex")
                lt = read_mem(MEM_DIR / f"layers_n{N}.hex")
            except OSError as e:
                return {"ok": False, "msg": f"missing mem/*_n{N}.hex ({e}) - run python python/build_all.py"}
            descs = [lt[i] for i in range(len(lt))]
            for i in range(n):
                logits, cls = emulate_tpu(N, wmem, bmem, descs, self.X_test[i])
                if logits != g["logits"][i].tolist() or cls != int(g["cls"][i]):
                    return {"ok": False, "msg": f"mem/*_n{N}.hex does not match data/model/int8_model.npz "
                                                f"- run python python/build_all.py"}
        acc = None
        try:
            acc = json.loads((MODEL_DIR / "golden_results.json").read_text())["int8_acc"]
        except (OSError, ValueError, KeyError):
            pass
        return {"ok": True, "msg": "mem/*.hex match the INT8 model", "golden_test_acc": acc}

    def predict(self, X):
        """Golden model on codes X [n,16] -> dict of numpy arrays (+ float model)."""
        r = infer(self.q, X)
        zf, _ = float_logits(X)
        r["float_logits"] = zf
        r["probs"] = softmax(r["logits"][:, :NUM_CLASSES] * float(self.q["s_z"]))
        r["float_probs"] = softmax(zf)
        return r


def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def synth_one(rng, cls, noise):
    """One synthetic window. noise = 0 is exactly the training distribution;
    noise > 0 adds extra tremor, missed echoes and spurious echoes on top."""
    d = sensor_artifacts(rng, GENERATORS[cls](rng))
    if noise > 0:
        fin = np.isfinite(d)
        d = np.where(fin, d + rng.normal(0.0, 4.0 * noise, IN_DIM), d)
        d[fin & (rng.random(IN_DIM) < 0.25 * noise)] = np.inf
        spur = rng.random(IN_DIM) < 0.10 * noise
        d[spur] = rng.uniform(5.0, 60.0, spur.sum())
    return encode(d).astype(np.int64)


# ---------------------------------------------------------------------------
# request validation helpers
# ---------------------------------------------------------------------------
def get_codes(body):
    c = body.get("codes")
    if not isinstance(c, list) or len(c) != IN_DIM:
        raise ApiError(400, f"codes must be a list of {IN_DIM} integers")
    try:
        c = [int(v) for v in c]
    except (TypeError, ValueError):
        raise ApiError(400, "codes must be integers")
    if min(c) < 0 or max(c) > NO_ECHO:
        raise ApiError(400, f"codes must be 0..{NO_ECHO}")
    return np.array(c, dtype=np.int64)


def get_n(body):
    try:
        N = int(body.get("N", 4))
    except (TypeError, ValueError):
        N = -1
    if N not in SUPPORTED_N:
        raise ApiError(400, f"N must be one of {list(SUPPORTED_N)}")
    return N


def get_label(body):
    lb = body.get("label")
    if lb is None:
        return None
    try:
        lb = int(lb)
    except (TypeError, ValueError):
        lb = -1
    if not 0 <= lb < NUM_CLASSES:
        raise ApiError(400, "label must be 0..4 or null")
    return lb


def clamp_float(v, lo, hi, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else min(hi, max(lo, v))


# ---------------------------------------------------------------------------
# application state + endpoint logic
# ---------------------------------------------------------------------------
class App:
    def __init__(self, python_only=False):
        self.models = Models()
        self.runner = None if python_only else XsimRunner()
        if self.runner is not None and self.runner.bin is None:
            self.runner = None
        self.python_only_forced = python_only
        self.snap = {N: {"state": "unknown", "error": None, "detail": ""} for N in SUPPORTED_N}
        self.busy = None
        self.busy_lock = threading.Lock()
        self.last_run = {}

    # ------------------------------------------------------------- engines
    def warm_up(self):
        """Compile the xsim snapshots in the background (N=4 first)."""
        if self.runner is None:
            return
        for N in SUPPORTED_N:
            if self.runner.snapshot_state(N) == "ready":
                self.snap[N] = {"state": "ready", "error": None, "detail": ""}
                continue
            self.snap[N] = {"state": "compiling", "error": None, "detail": ""}
            try:
                with self._busy(f"compiling the RTL for N={N}"):
                    secs = self.runner.ensure_compiled(N)
                self.snap[N] = {"state": "ready", "error": None, "detail": f"compiled in {secs:.1f} s"}
            except SimError as e:
                self.snap[N] = {"state": "error", "error": str(e), "detail": e.detail}

    def _busy(self, what):
        app = self

        class _Ctx:
            def __enter__(self):
                with app.busy_lock:
                    app.busy = what

            def __exit__(self, *a):
                with app.busy_lock:
                    app.busy = None
        return _Ctx()

    def _snap_state(self, N):
        s = dict(self.snap[N])
        if self.runner is None:
            s["state"] = "unavailable"
        elif s["state"] not in ("compiling", "error"):
            s["state"] = self.runner.snapshot_state(N)
        return s

    def _rtl(self, N, X, labels, g, what):
        if self.runner is None:
            raise ApiError(503, "RTL engine unavailable (Vivado not found or --python-only)")
        try:
            with self._busy(what):
                out = self.runner.run(N, X, labels, g["logits"], g["cls"])
            self.snap[N] = {"state": "ready", "error": None, "detail": ""}
            return out
        except SimError as e:
            raise ApiError(500, str(e), e.detail)

    # ----------------------------------------------------------- endpoints
    def status(self):
        vivado = self.runner.bin if self.runner else None
        return {
            "ok": True,
            "vivado": {"found": vivado is not None, "bin": str(vivado) if vivado else None,
                       "mode": "rtl" if self.runner else "python-only",
                       "forced_python_only": self.python_only_forced},
            "snapshots": {str(N): self._snap_state(N) for N in SUPPORTED_N},
            "busy": self.busy,
            "model": self.models.check,
            "meta": {"classes": CLASSES, "states": STATE_NAMES, "state_text": STATE_TEXT,
                     "in_dim": IN_DIM, "hid_dim": HID_DIM, "out_dim": OUT_DIM,
                     "num_classes": NUM_CLASSES, "cm_per_lsb": CM_PER_LSB, "no_echo": NO_ECHO,
                     "sample_ms": SAMPLE_PERIOD_MS, "clocks_mhz": list(CLOCKS_MHZ),
                     "supported_n": list(SUPPORTED_N), "max_batch": MAX_BATCH,
                     "test_size": int(len(self.models.y_test))},
        }

    def model(self):
        q = self.models.q
        return {"ok": True, "W1q": q["W1q"], "W2q": q["W2q"], "b1q": q["b1q"], "b2q": q["b2q"],
                "m0": q["m0"], "shift": q["shift"], "relu": q["relu"], "M": q["M"]}

    def generate(self, body):
        if body.get("source") == "test":
            k = int(body.get("index", 0)) % len(self.models.y_test)
            return {"ok": True, "codes": self.models.X_test[k].astype(int),
                    "label": int(self.models.y_test[k]), "source": f"test #{k}", "index": k}
        seed = body.get("seed")
        seed = int(seed) if seed not in (None, "") else int(np.random.SeedSequence().entropy % 1_000_000)
        rng = np.random.default_rng(seed)
        cls = body.get("cls")
        cls = int(rng.integers(NUM_CLASSES)) if cls in (None, "") else int(cls)
        if not 0 <= cls < NUM_CLASSES:
            raise ApiError(400, "cls must be 0..4 or null")
        noise = clamp_float(body.get("noise", 0), 0.0, 1.0, 0.0)
        return {"ok": True, "codes": synth_one(rng, cls, noise), "label": cls, "seed": seed,
                "noise": noise, "source": f"synthetic {CLASSES[cls]} (seed {seed}, noise {noise:.2f})"}

    def predict(self, body):
        x = get_codes(body)
        r = self.models.predict(x[None, :])
        return {"ok": True, **self._golden_dict(r, 0)}

    @staticmethod
    def _golden_dict(r, i):
        return {"acc1": r["acc1"][i], "h": r["h"][i], "acc2": r["acc2"][i],
                "logits": r["logits"][i], "cls": int(r["cls"][i]), "score": int(r["score"][i]),
                "probs": r["probs"][i], "float_logits": r["float_logits"][i],
                "float_probs": r["float_probs"][i], "float_cls": int(np.argmax(r["float_logits"][i]))}

    def run(self, body):
        x, N, label = get_codes(body), get_n(body), get_label(body)
        g = self.models.predict(x[None, :])
        t0 = time.perf_counter()
        out = self._rtl(N, x[None, :], [UNLABELLED if label is None else label], g,
                        f"RTL simulation, N={N}, 1 input")
        wall = time.perf_counter() - t0
        rtl = {"logits": out["logits"][0], "cls": out["cls"][0], "score": out["score"][0],
               "cycles": out["cycles"][0], "active": out["active"][0], "tiles": out["tiles"][0],
               "match": out["match"][0]}
        golden = self._golden_dict(g, 0)
        bit_exact = (rtl["logits"] == golden["logits"].tolist() and rtl["cls"] == golden["cls"]
                     and rtl["score"] == golden["score"])
        cyc = rtl["cycles"] or 0
        trace = out["trace"]
        hist = {}
        if trace:
            for s in trace["state"]:
                name = STATE_NAMES[s] if s is not None and 0 <= s < len(STATE_NAMES) else "?"
                hist[name] = hist.get(name, 0) + 1
        res = {
            "ok": True, "N": N, "passed": out["passed"], "bit_exact": bool(bit_exact),
            "codes": x, "label": label, "rtl": rtl, "golden": golden,
            "stats": {"cycles": cyc, "util": (rtl["active"] or 0) / max(1, cyc * N * N),
                      "latency_us": {str(f): cyc / f for f in CLOCKS_MHZ},
                      "macs": rtl["active"], "pes": N * N, "tiles": rtl["tiles"],
                      "wall_s": round(wall, 2), "compile_s": out["compile_s"],
                      "xsim_s": out["xsim_s"], "sim_ns": out["sim_ns"]},
            "mismatch_lines": out["mismatch_lines"], "log_tail": out["log_tail"],
            "trace": {"N": N, "rows": len(trace["cycle"]) if trace else 0, "cols": trace,
                      "source": "this run (your input)", "time": time.strftime("%H:%M:%S")},
            "state_hist": hist,
        }
        self.last_run[N] = res
        return res

    def batch(self, body):
        engine = body.get("engine", "rtl")
        if engine not in ("rtl", "golden"):
            raise ApiError(400, "engine must be rtl or golden")
        source = body.get("source", "test")
        N = get_n(body)
        try:
            count = int(body.get("count", 100))
        except (TypeError, ValueError):
            count = -1
        if not 1 <= count <= MAX_BATCH:
            raise ApiError(400, f"count must be 1..{MAX_BATCH}")
        noise = clamp_float(body.get("noise", 0), 0.0, 1.0, 0.0)
        seed = body.get("seed")
        seed = int(seed) if seed not in (None, "") else 1
        if source == "test":
            n_test = len(self.models.y_test)
            offset = int(body.get("offset", 0)) % n_test
            idx = (offset + np.arange(count)) % n_test
            X, y = self.models.X_test[idx], self.models.y_test[idx]
            desc = f"test set #{offset}..#{(offset + count - 1) % n_test}"
        elif source == "synth":
            rng = np.random.default_rng(seed)
            y = rng.permutation(np.arange(count) % NUM_CLASSES)
            X = np.stack([synth_one(rng, int(c), noise) for c in y])
            desc = f"fresh synthetic batch (seed {seed}, noise {noise:.2f})"
        else:
            raise ApiError(400, "source must be test or synth")

        t0 = time.perf_counter()
        g = self.models.predict(X)
        golden_s = time.perf_counter() - t0
        res = {"ok": True, "engine": engine, "N": N, "n": int(count), "source": desc}
        if engine == "rtl":
            t0 = time.perf_counter()
            out = self._rtl(N, X, y.tolist(), g, f"RTL simulation, N={N}, {count} inputs")
            wall = time.perf_counter() - t0
            pred = np.array([c if c is not None else -1 for c in out["cls"]])
            eq = sum(1 for i in range(count) if out["logits"][i] == g["logits"][i].tolist()
                     and out["cls"][i] == int(g["cls"][i]))
            cycles = [c for c in out["cycles"] if c is not None]
            cyc = cycles[0] if cycles else 0
            active = out["active"][0] or 0
            res.update({
                "passed": out["passed"], "rtl_eq_golden": eq, "tb_match": int(sum(m or 0 for m in out["match"])),
                "cycles": {"min": min(cycles) if cycles else None, "max": max(cycles) if cycles else None},
                "stalled": int(sum(s or 0 for s in out["stalled"])),
                "util": active / max(1, cyc * N * N),
                "latency_us": {str(f): cyc / f for f in CLOCKS_MHZ},
                "wall_s": round(wall, 2), "xsim_s": out["xsim_s"], "compile_s": out["compile_s"],
                "sim_ns": out["sim_ns"], "ms_per_inference": round(1000 * out["xsim_s"] / count, 3),
                "mismatch_lines": out["mismatch_lines"], "log_tail": out["log_tail"]})
        else:
            pred = g["cls"]
            res.update({"passed": None, "wall_s": round(golden_s, 3),
                        "ms_per_inference": round(1000 * golden_s / count, 4)})
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
        for t, p in zip(y, pred):
            if 0 <= p < NUM_CLASSES:
                cm[t, p] += 1
        rows, cols = cm.sum(axis=1), cm.sum(axis=0)
        mis = [{"i": int(i), "codes": X[i], "label": int(y[i]), "pred": int(pred[i])}
               for i in np.flatnonzero(pred != y)[:30]]
        res.update({
            "accuracy": float((pred == y).mean()),
            "golden_accuracy": float((g["cls"] == y).mean()),
            "confusion": cm,
            "recall": [float(cm[i, i] / rows[i]) if rows[i] else None for i in range(NUM_CLASSES)],
            "precision": [float(cm[i, i] / cols[i]) if cols[i] else None for i in range(NUM_CLASSES)],
            "misclassified": mis, "n_misclassified": int((pred != y).sum()),
        })
        return res

    def trace(self, N):
        if N in self.last_run:
            r = self.last_run[N]
            return {"ok": True, **r["trace"], "codes": r["codes"]}
        for d, src in ((SIM_WORK / f"dashboard_N{N}", "last dashboard run"),
                       (SIM_WORK / f"tb_tpu_core_trained_N{N}", "regression run (test gesture 0)")):
            p = d / "pe_trace.csv"
            if p.exists():
                cols = read_csv_columns(p)
                codes = None
                try:                        # the traced inference is vector 0 of that run
                    first = next(l for l in (d / "test_vectors.hex").read_text().splitlines()
                                 if l.strip() and not l.startswith("//"))
                    w = int(first.split("//")[0], 16)
                    codes = [(w >> (8 * k)) & 0xFF for k in range(IN_DIM)]
                except (OSError, StopIteration, ValueError):
                    pass
                return {"ok": True, "N": N, "rows": len(cols["cycle"]), "cols": cols, "codes": codes,
                        "source": f"stored trace from the {src}",
                        "time": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))}
        raise ApiError(404, f"no trace for N={N} yet - run a simulation first")

    def compile(self, body):
        N = get_n(body)
        if self.runner is None:
            raise ApiError(503, "RTL engine unavailable")
        self.snap[N] = {"state": "compiling", "error": None, "detail": ""}
        try:
            with self._busy(f"compiling the RTL for N={N}"):
                secs = self.runner.ensure_compiled(N, force=True)
            self.snap[N] = {"state": "ready", "error": None, "detail": f"compiled in {secs:.1f} s"}
            return {"ok": True, "seconds": round(secs, 2)}
        except SimError as e:
            self.snap[N] = {"state": "error", "error": str(e), "detail": e.detail}
            raise ApiError(500, str(e), e.detail)


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------
def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


class Handler(BaseHTTPRequestHandler):
    app: App = None
    server_version = "GestureTPU-dashboard"

    def log_message(self, fmt, *args):         # keep the console quiet
        pass

    def _send(self, status, body, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, obj):
        self._send(status, json.dumps(to_jsonable(obj), allow_nan=False).encode(), "application/json")

    def _api(self, fn):
        try:
            self._json(200, fn())
        except ApiError as e:
            self._json(e.status, {"ok": False, "error": str(e), "detail": e.detail})
        except Exception as e:                  # never kill the server thread silently
            import traceback
            self._json(500, {"ok": False, "error": f"{type(e).__name__}: {e}",
                             "detail": traceback.format_exc()[-3000:]})

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        n_arg = lambda: get_n({"N": qs.get("N", ["4"])[0]})      # noqa: E731
        routes = {"/api/status": self.app.status, "/api/model": self.app.model,
                  "/api/trace": lambda: self.app.trace(n_arg()),
                  "/api/last": lambda: self._last(n_arg())}
        if u.path in routes:
            return self._api(routes[u.path])
        self._static(u.path)

    def _last(self, N):
        if N not in self.app.last_run:
            raise ApiError(404, f"no run yet for N={N}")
        return self.app.last_run[N]

    def do_POST(self):
        u = urlparse(self.path)
        routes = {"/api/generate": self.app.generate, "/api/predict": self.app.predict,
                  "/api/run": self.app.run, "/api/batch": self.app.batch,
                  "/api/compile": self.app.compile}
        if u.path not in routes:
            return self._json(404, {"ok": False, "error": "unknown endpoint"})
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1_000_000:
            return self._json(413, {"ok": False, "error": "request too large"})
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._json(400, {"ok": False, "error": "body must be a JSON object"})
        self._api(lambda: routes[u.path](body))

    def _static(self, path):
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        f = (DASH_DIR / rel).resolve()
        if DASH_DIR.resolve() not in f.parents or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        self._send(200, f.read_bytes(), MIME.get(f.suffix.lower(), "application/octet-stream"))


class Server(ThreadingHTTPServer):
    allow_reuse_address = False                 # on Windows reuse would let 2 servers share a port
    daemon_threads = True


def make_server(app, port):
    Handler.app = app
    ports = [port] if port == 0 else range(port, port + 11)
    for p in ports:
        try:
            return Server(("127.0.0.1", p), Handler)
        except OSError:
            continue
    raise SystemExit(f"no free port in {port}..{port + 10}")


# ---------------------------------------------------------------------------
# self-test (end-to-end over HTTP)
# ---------------------------------------------------------------------------
def selftest(app):
    srv = make_server(app, 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fails = []

    def call(path, body=None):
        req = urllib.request.Request(base + path, method="POST" if body is not None else "GET",
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.status, r.headers.get("Content-Type"), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type"), e.read()

    def jcall(path, body=None):
        st, _, data = call(path, body)
        return st, json.loads(data)

    def expect(cond, what):
        print(f"  [{'ok' if cond else 'FAIL'}] {what}")
        if not cond:
            fails.append(what)

    print(f"[selftest] server on {base}")
    st, s = jcall("/api/status")
    expect(st == 200 and s["ok"], "GET /api/status")
    expect(s["model"]["ok"], f"model consistency: {s['model']['msg']}")
    for path, mime in (("/", "text/html"), ("/style.css", "text/css"), ("/js/app.js", "text/javascript")):
        st, ct, _ = call(path)
        expect(st == 200 and ct and ct.startswith(mime), f"GET {path} -> {st} {ct}")
    st, _, _ = call("/../CLAUDE.md")
    expect(st == 404, "path traversal blocked")

    # golden predictions == the committed golden file
    gold = [l for l in (MEM_DIR / "test_golden.hex").read_text().splitlines()
            if l.strip() and not l.startswith("//")]
    ok = True
    for k in range(50):
        _, gen = jcall("/api/generate", {"source": "test", "index": k})
        _, p = jcall("/api/predict", {"codes": gen["codes"]})
        word = int(gold[k], 16)
        exp_logits = [((word >> (8 * j)) & 0xFF) - (256 if (word >> (8 * j + 7)) & 1 else 0) for j in range(8)]
        ok &= p["logits"] == exp_logits and p["cls"] == (word >> 64) & 0xFF
    expect(ok, "golden /api/predict == mem/test_golden.hex on 50 test gestures")
    ok = True
    for c in range(NUM_CLASSES):
        for nz in (0.0, 1.0):
            st, gen = jcall("/api/generate", {"cls": c, "noise": nz, "seed": 11})
            ok &= st == 200 and len(gen["codes"]) == IN_DIM and gen["label"] == c
    expect(ok, "/api/generate for every class at noise 0 and 1")
    st, e = jcall("/api/predict", {"codes": [1, 2, 3]})
    expect(st == 400 and not e["ok"], "bad input rejected with 400")
    st, b = jcall("/api/batch", {"engine": "golden", "source": "test", "count": 1000, "N": 4})
    expect(st == 200 and abs(b["accuracy"] - (s["model"].get("golden_test_acc") or b["accuracy"])) < 1e-9,
           f"golden batch on the full test set: {b.get('accuracy', 0) * 100:.2f} %")

    if app.runner is None:
        print("  [SKIPPED] RTL checks (no Vivado / --python-only)")
    else:
        _, gen = jcall("/api/generate", {"source": "test", "index": 10})
        runs = {}
        for N, exp_cyc, exp_tiles in ((4, 345, 24), (8, 168, 6)):
            st, r = jcall("/api/run", {"codes": gen["codes"], "N": N, "label": gen["label"]})
            runs[N] = r
            expect(st == 200 and r["passed"] and r["bit_exact"],
                   f"/api/run N={N}: PASS, bit-exact ({r.get('stats', {}).get('wall_s')} s)")
            if st != 200:
                print("     ", r.get("error"), r.get("detail", "")[-500:])
                continue
            expect(r["rtl"]["cycles"] == exp_cyc and r["rtl"]["tiles"] == exp_tiles,
                   f"N={N}: {r['rtl']['cycles']} cycles, {r['rtl']['tiles']} tiles")
            expect(mac_equation_holds(r["trace"]["cols"], N), f"N={N}: trace obeys p = p_above + a*w on every MAC")
            expect(written_logits(r["trace"]["cols"], N) == r["rtl"]["logits"],
                   f"N={N}: logits written back in the trace == RTL logits")
            expect(r["trace"]["rows"] == exp_cyc, f"N={N}: trace has one row per cycle")
        if 4 in runs and 8 in runs and runs[4].get("ok") and runs[8].get("ok"):
            expect(runs[4]["rtl"]["logits"] == runs[8]["rtl"]["logits"], "same logits at N=4 and N=8")
        st, b = jcall("/api/batch", {"engine": "rtl", "source": "test", "count": 100, "N": 4})
        expect(st == 200 and b["passed"] and b["rtl_eq_golden"] == 100 and b["accuracy"] == b["golden_accuracy"],
               f"RTL batch of 100 test gestures: RTL==golden {b.get('rtl_eq_golden')}/100, "
               f"accuracy {b.get('accuracy', 0) * 100:.1f} % ({b.get('wall_s')} s)")
        st, b = jcall("/api/batch", {"engine": "rtl", "source": "synth", "count": 50, "noise": 0.7,
                                     "seed": 3, "N": 8})
        expect(st == 200 and b["passed"] and b["rtl_eq_golden"] == 50,
               f"RTL noisy synthetic batch N=8: RTL==golden {b.get('rtl_eq_golden')}/50")
        st, r = jcall("/api/run", {"codes": [0, 127] * 8, "N": 4, "label": None})
        expect(st == 200 and r["passed"] and r["bit_exact"], "hand-drawn unlabelled input: PASS")
        st, t = jcall("/api/trace?N=4")
        expect(st == 200 and t["rows"] == 345, "GET /api/trace")
    srv.shutdown()
    print(f"[selftest] {'PASSED' if not fails else f'FAILED ({len(fails)})'}")
    return not fails


def mac_equation_holds(cols, N):
    """Every active PE: psum_out(t) = psum_out of the PE above at t-1 + a(t) * w(t)."""
    rows = len(cols["cycle"])
    for t in range(1, rows):
        for r in range(N):
            for c in range(N):
                if cols[f"act_{r}_{c}"][t] != 1:
                    continue
                p_in = 0 if r == 0 else cols[f"p_{r - 1}_{c}"][t - 1]
                if cols[f"p_{r}_{c}"][t] != p_in + cols[f"a_{r}_{c}"][t] * cols[f"w_{r}_{c}"][t]:
                    return False
    return True


def written_logits(cols, N):
    """Values written back by the requantisers during the last layer."""
    out = [None] * OUT_DIM
    last_layer = max(v for v in cols["layer"] if v is not None)
    for t in range(len(cols["cycle"])):
        if cols["act_we"][t] == 1 and cols["layer"][t] == last_layer:
            for c in range(N):
                out[cols["mt"][t] * N + c] = cols[f"rq_{c}"][t]
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="GestureTPU simulation dashboard")
    ap.add_argument("--port", type=int, default=DASH_PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--python-only", action="store_true", help="never call Vivado")
    ap.add_argument("--selftest", action="store_true", help="end-to-end test, then exit")
    args = ap.parse_args()

    app = App(python_only=args.python_only)
    print(f"[dashboard] model check : {app.models.check['msg']}")
    print(f"[dashboard] RTL engine  : {app.runner.bin if app.runner else 'unavailable (Python-only mode)'}")
    if args.selftest:
        app.warm_up()
        raise SystemExit(0 if selftest(app) else 1)

    srv = make_server(app, args.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    threading.Thread(target=app.warm_up, daemon=True).start()
    print(f"[dashboard] open {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[dashboard] stopped")


if __name__ == "__main__":
    main()
