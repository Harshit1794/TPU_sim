// =============================================================================
// dashboard/js/app.js - GestureTPU dashboard: state + wiring of all panels
//   1 input editor   -> /api/generate, /api/predict (debounced, instant)
//   2 prediction     -> /api/run (real RTL in xsim) + bit-exact check + stats
//   3 array replay   -> array_view.js on the trace of the last run (/api/trace)
//   4 batch          -> /api/batch (RTL or golden) -> accuracy, confusion, speed
//   5 compare        -> /api/run at N=4 and N=8 on the same input
//   ?demo=1[&n=8]    -> runs everything once automatically (for screenshots)
// =============================================================================
import { api, toast, stopwatch } from "./api.js";
import { htmlEl, clear, barsH, heatmap, stackedH, columnsV, STATE_COLORS } from "./charts.js";
import { createEditor } from "./editor.js";
import { createArrayView } from "./array_view.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const S = {
  meta: null, status: null, model: null,
  codes: null, label: null, source: "",
  golden: null, runs: { 4: null, 8: null }, runKey: { 4: null, 8: null },
  runN: 4, batchN: 4, traceN: 4, busy: false,
};
let editor, view;

// ------------------------------------------------------------------ helpers
const fmtUs = (v) => (v == null ? "-" : v < 10 ? v.toFixed(2) : v.toFixed(1));
const pct = (v, d = 1) => (v == null ? "-" : `${(100 * v).toFixed(d)} %`);
const key = (codes) => codes.join(",");
function tile(parent, label, value, unit = "", note = "") {
  const t = htmlEl("div", { class: "tile" }, parent);
  htmlEl("div", { class: "label" }, t, label);
  const v = htmlEl("div", { class: "value" }, t, value);
  if (unit) htmlEl("small", {}, v, unit);
  if (note) htmlEl("div", { class: "note" }, t, note);
  return t;
}
function badge(parent, good, text) {
  const b = htmlEl("span", { class: `badge ${good ? "good" : "bad"}` }, parent);
  htmlEl("span", { class: "ico" }, b, good ? "✓" : "✗");
  htmlEl("span", {}, b, text);
  return b;
}
function seg(id, onPick) {
  const el = $(id);
  el.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    el.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    onPick(+b.dataset.n);
  }));
  return (n) => el.querySelectorAll("button").forEach((x) => x.classList.toggle("on", +x.dataset.n === n));
}
function rtlReady() {
  return S.status?.vivado?.mode === "rtl";
}
function setBusy(b) {
  S.busy = b;
  for (const id of ["btn-run", "btn-batch", "btn-compare"]) {
    $(id).disabled = b || (!rtlReady() && !(id === "btn-batch" && $("b-engine").value === "golden"));
  }
}

// ------------------------------------------------------------------ status
async function refreshStatus() {
  try {
    S.status = await api("/api/status");
  } catch (e) {
    renderChips(null);
    return setTimeout(refreshStatus, 3000);
  }
  renderChips(S.status);
  setBusy(S.busy);
  const snaps = Object.values(S.status.snapshots).map((s) => s.state);
  setTimeout(refreshStatus, snaps.includes("compiling") || S.status.busy ? 1500 : 6000);
}

function renderChips(st) {
  const chips = clear($("chips"));
  const chip = (cls, text, title = "") => {
    const c = htmlEl("span", { class: `chip ${cls}`, title }, chips);
    htmlEl("span", { class: "dot" }, c);
    htmlEl("span", {}, c, text);
  };
  const ban = clear($("banners"));
  if (!st) {
    chip("bad", "server offline");
    htmlEl("div", { class: "banner critical", html: "<b>Server not reachable.</b> Start it again with " +
      "<span class='mono'>python python/dashboard_server.py</span>" }, ban);
    return;
  }
  const v = st.vivado;
  chip(v.found ? "ok" : "bad", v.found ? "Vivado xsim" : "no Vivado", v.bin || "");
  for (const [n, s] of Object.entries(st.snapshots)) {
    const cls = s.state === "ready" ? "ok" : s.state === "compiling" ? "busy" : s.state === "error" ? "bad" : "";
    const txt = { ready: "ready", compiling: "compiling…", error: "compile error", stale: "will compile",
      missing: "will compile", unavailable: "off" }[s.state] ?? s.state;
    chip(cls, `RTL ${n}×${n}: ${txt}`, s.detail || s.error || "");
    if (s.state === "error") {
      htmlEl("div", { class: "banner critical", html: `<b>RTL ${n}×${n} failed to compile:</b> ${s.error}` }, ban);
    }
  }
  chip(st.model.ok ? "ok" : "bad", st.model.ok ? "model ↔ hex consistent" : "model ↔ hex MISMATCH", st.model.msg);
  if (st.busy) chip("busy", st.busy);
  if (v.mode !== "rtl") {
    htmlEl("div", { class: "banner", html: "<b>Python-only mode.</b> Vivado was not found " +
      (v.forced_python_only ? "(started with --python-only)" : "(set XILINX_VIVADO and restart)") +
      ". The golden model, generator and batch accuracy work; RTL runs are disabled and the replay shows a stored trace." }, ban);
  }
  if (!st.model.ok) htmlEl("div", { class: "banner critical", html: `<b>Model out of sync:</b> ${st.model.msg}` }, ban);
}

// ------------------------------------------------------------------ input
function buildPills() {
  const box = $("class-pills");
  htmlEl("span", { class: "muted small", style: "margin-right:4px" }, box, "generate a");
  S.meta.classes.forEach((c, i) => {
    const b = htmlEl("button", { class: "pill", "data-cls": i }, box, c);
    b.addEventListener("click", () => generate(i));
  });
  const r = htmlEl("button", { class: "pill", "data-cls": "" }, box, "random");
  r.addEventListener("click", () => generate(null));
}
function markPill(cls) {
  $("class-pills").querySelectorAll(".pill").forEach((p) => p.classList.toggle("on", p.dataset.cls !== "" && +p.dataset.cls === cls));
}

async function generate(cls) {
  const seed = $("seed").value === "" ? null : +$("seed").value;
  try {
    const g = await api("/api/generate", { cls, noise: +$("noise").value, seed });
    setInput(g.codes, g.label, g.source);
  } catch (e) { toast(e.message, e.detail); }
}
async function loadTest(k) {
  try {
    const g = await api("/api/generate", { source: "test", index: k });
    setInput(g.codes, g.label, g.source);
  } catch (e) { toast(e.message, e.detail); }
}

function setInput(codes, label, source) {
  S.codes = codes.slice();
  S.label = label;
  S.source = source;
  editor.set(codes);
  afterInputChange();
}
function onEdit(codes) {
  S.codes = codes;
  if (S.label !== null) { S.label = null; S.source = "hand-drawn (no true class)"; }
  afterInputChange();
}
function afterInputChange() {
  $("codes").value = S.codes.join(", ");
  $("input-source").textContent = S.source;
  $("input-label").textContent = S.label === null ? "unknown (custom)" : S.meta.classes[S.label];
  markPill(S.label);
  $("rtl").classList.toggle("stale", !!S.runs[S.runN] && S.runKey[S.runN] !== key(S.codes));
  schedulePredict();
}

let predictTimer = null;
function schedulePredict() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(predict, 80);
}
async function predict() {
  try {
    S.golden = await api("/api/predict", { codes: S.codes });
    renderGolden();
  } catch (e) { toast(e.message, e.detail); }
}

// ------------------------------------------------------------------ prediction
function renderGolden() {
  const g = S.golden, box = clear($("golden")), classes = S.meta.classes;
  htmlEl("div", { class: "hero-sub" }, box, "Python golden model · instant");
  htmlEl("div", { class: "hero" }, box, classes[g.cls]);
  const truth = S.label === null ? "" : (S.label === g.cls ? " · matches the true class ✓" : ` · true class is ${classes[S.label]} ✗`);
  htmlEl("div", { class: "hero-sub" }, box, `winning INT8 logit ${g.score}${truth}`);
  htmlEl("h3", {}, box, "confidence (softmax of the INT8 logits)");
  const bars = htmlEl("div", {}, box);
  barsH(bars, classes.map((c, i) => ({
    label: c, value: g.probs[i], color: i === g.cls ? "#3987e5" : "#5f5e5a",
    title: `<b>${c}</b>: INT8 logit ${g.logits[i]} → ${pct(g.probs[i])}<br>float model: ${g.float_logits[i].toFixed(2)} → ${pct(g.float_probs[i])}`,
  })), { min: 0, max: 1, fmt: (v) => pct(v, 0), width: 360, labelW: 56, valW: 52 });
  htmlEl("div", { class: "small muted" }, box,
    `float network says ${classes[g.float_cls]} (${pct(g.float_probs[g.float_cls], 1)})` +
    (g.float_cls === g.cls ? " - agrees with INT8" : " - DISAGREES with INT8 (rounding effect)"));
  columnsV($("hidden"), g.h, {
    labels: g.h.map((_, i) => `h${i}`), height: 110, color: "#199e70",
    title: (i, v) => `hidden neuron ${i}: acc ${g.acc1[i]} → requant + ReLU → <b>${v}</b>`,
  });
}

function renderRtl() {
  const r = S.runs[S.runN], box = clear($("rtl"));
  box.classList.remove("stale");
  if (!r) {
    htmlEl("div", { class: "placeholder" }, box, rtlReady()
      ? `Press Run on TPU to simulate the Verilog (${S.runN}×${S.runN} array) on this input.`
      : "RTL engine unavailable (Python-only mode).");
    return;
  }
  const classes = S.meta.classes;
  const head = htmlEl("div", { class: "row" }, box);
  badge(head, r.bit_exact && r.passed, r.bit_exact && r.passed
    ? "bit-exact: all 8 logits, class and score match Python"
    : "MISMATCH between RTL and Python");
  const ans = htmlEl("div", { class: "row", style: "margin-top:8px" }, box);
  htmlEl("span", { class: "muted" }, ans, `TPU answer (${r.N}×${r.N} RTL):`);
  htmlEl("b", { style: "font-size:20px" }, ans, classes[r.rtl.cls] ?? "?");
  // logits table
  const t = htmlEl("table", { class: "cmp tight", style: "margin-top:8px" },
    htmlEl("div", { class: "table-wrap" }, box));
  const hr = htmlEl("tr", {}, htmlEl("thead", {}, t));
  htmlEl("th", {}, hr, "logit");
  for (let j = 0; j < 8; j++) htmlEl("th", { title: j < 5 ? "" : "padding output (zero weights)" }, hr, j < 5 ? classes[j] : `p${j}`);
  const tb = htmlEl("tbody", {}, t);
  for (const [name, lg] of [["RTL", r.rtl.logits], ["Python", r.golden.logits]]) {
    const tr = htmlEl("tr", {}, tb);
    htmlEl("td", {}, tr, name);
    lg.forEach((v, j) => htmlEl("td", { class: j >= 5 ? "pad mono" : "mono",
      style: j === r.rtl.cls ? "font-weight:700;color:#f0efec" : "" }, tr, String(v)));
  }
  const st = r.stats, tiles = htmlEl("div", { class: "tiles", style: "margin-top:12px" }, box);
  tile(tiles, "clock cycles", String(st.cycles), "", "start → done");
  tile(tiles, "latency @ 50 MHz", fmtUs(st.latency_us["50"]), "µs", "meets timing today");
  tile(tiles, "latency @ 100 MHz", fmtUs(st.latency_us["100"]), "µs", "after the tree-argmax fix");
  tile(tiles, "PE utilisation", pct(st.util), "", `${st.macs} MACs / (${st.cycles} cyc × ${st.pes} PEs)`);
  tile(tiles, "weight tiles", String(st.tiles), "", `${st.pes} PEs each`);
  tile(tiles, "xsim wall time", st.xsim_s.toFixed(1), "s", st.compile_s ? `+ ${st.compile_s.toFixed(1)} s compile` : "snapshot cached");
  tile(tiles, "simulated time", st.sim_ns != null ? (st.sim_ns / 1000).toFixed(2) : "-", "µs", "incl. loading the input");
  if (r.mismatch_lines?.length) {
    const d = htmlEl("details", { open: "" }, box);
    htmlEl("summary", {}, d, "mismatches");
    htmlEl("div", { class: "log mono" }, d, r.mismatch_lines.join("\n"));
  }
  const d = htmlEl("details", {}, box);
  htmlEl("summary", {}, d, "simulator log (tail of xsim.log)");
  htmlEl("div", { class: "log mono" }, d, r.log_tail);
}

async function runRtl(N = S.runN, { quiet = false } = {}) {
  if (!S.codes) return null;
  setBusy(true);
  const stop = stopwatch($("run-timer"));
  try {
    const r = await api("/api/run", { codes: S.codes, N, label: S.label });
    S.runs[N] = r;
    S.runKey[N] = key(r.codes);
    if (!quiet) {
      S.runN = N; setRunN(N);
      renderRtl();
      showTrace(N, r.trace, r.codes);
    }
    return r;
  } catch (e) {
    toast(`RTL run failed: ${e.message}`, e.detail);
    return null;
  } finally {
    stop();
    setBusy(false);
  }
}

// ------------------------------------------------------------------ array replay
const traces = { 4: null, 8: null };
function showTrace(N, trace, codes) {
  traces[N] = { trace, codes };
  S.traceN = N; setTraceN(N);
  view.load(trace, { codes, model: S.model });
  $("trace-source").textContent = `Every number below was recorded from the RTL simulation · ${trace.source} · ` +
    `${trace.N}×${trace.N} array · ${trace.rows} cycles` + (trace.time ? ` · ${trace.time}` : "");
}
async function pickTrace(N) {
  if (traces[N]) return showTrace(N, traces[N].trace, traces[N].codes);
  try {
    const t = await api(`/api/trace?N=${N}`);
    showTrace(N, t, t.codes);
  } catch (e) {
    toast(e.message, "", "info");
    setTraceN(S.traceN);
  }
}

// ------------------------------------------------------------------ batch
function batchFormVisibility() {
  const synth = $("b-source").value === "synth";
  $("b-offset-wrap").style.display = synth ? "none" : "";
  $("b-noise-wrap").style.display = synth ? "" : "none";
  $("b-seed-wrap").style.display = synth ? "" : "none";
  setBusy(S.busy);
}
async function runBatch() {
  const body = {
    engine: $("b-engine").value, source: $("b-source").value, count: +$("b-count").value,
    offset: +$("b-offset").value, noise: +$("b-noise").value, seed: +$("b-seed").value, N: S.batchN,
  };
  setBusy(true);
  const stop = stopwatch($("batch-timer"));
  try {
    renderBatch(await api("/api/batch", body));
  } catch (e) {
    toast(`batch failed: ${e.message}`, e.detail);
  } finally {
    stop();
    setBusy(false);
  }
}
function renderBatch(b) {
  const box = clear($("batch-out")), classes = S.meta.classes, rtl = b.engine === "rtl";
  const head = htmlEl("div", { class: "row" }, box);
  htmlEl("span", { class: "muted" }, head, `${b.n} gestures · ${b.source} · ` +
    (rtl ? `RTL ${b.N}×${b.N} in xsim` : "Python golden model only"));
  if (rtl) badge(head, b.passed && b.rtl_eq_golden === b.n,
    `RTL == Python on ${b.rtl_eq_golden} / ${b.n} gestures (every logit + class)`);
  const tiles = htmlEl("div", { class: "tiles", style: "margin-top:12px" }, box);
  tile(tiles, rtl ? "TPU accuracy" : "accuracy", pct(b.accuracy), "", `${b.n - b.n_misclassified} / ${b.n} correct`);
  if (rtl) {
    tile(tiles, "golden accuracy", pct(b.golden_accuracy), "", "must be identical");
    tile(tiles, "cycles / inference", String(b.cycles.min), "", b.cycles.min === b.cycles.max ? "same for every input" : `max ${b.cycles.max}`);
    tile(tiles, "latency @ 50 MHz", fmtUs(b.latency_us["50"]), "µs", `${fmtUs(b.latency_us["100"])} µs @ 100 MHz`);
    tile(tiles, "throughput @ 50 MHz", (50e6 / b.cycles.min / 1000).toFixed(0), "k/s", "gestures per second");
    tile(tiles, "PE utilisation", pct(b.util), "", "batch = 1 per weight tile");
    tile(tiles, "xsim wall time", b.xsim_s.toFixed(1), "s", `${b.ms_per_inference.toFixed(1)} ms of PC time per gesture`);
    tile(tiles, "step-mode inferences", String(b.stalled), "", "random clock-enable stalls, same results");
  } else {
    tile(tiles, "Python time", (b.wall_s * 1000).toFixed(1), "ms", `${(b.ms_per_inference * 1000).toFixed(1)} µs per gesture`);
  }
  const grid = htmlEl("div", { class: "batch-grid", style: "margin-top:14px" }, box);
  const c1 = htmlEl("div", {}, grid), c2 = htmlEl("div", {}, grid), c3 = htmlEl("div", {}, grid);
  htmlEl("h3", {}, c1, "confusion matrix (rows = true gesture)");
  heatmap(htmlEl("div", {}, c1), b.confusion, classes, classes, { cell: 44 });
  htmlEl("h3", {}, c2, "recall per gesture");
  barsH(htmlEl("div", {}, c2), classes.map((c, i) => ({
    label: c, value: b.recall[i] ?? 0, color: "#3987e5",
    title: `<b>${c}</b>: ${b.confusion[i][i]} of ${b.confusion[i].reduce((a, x) => a + x, 0)} recognised` +
      (b.precision[i] != null ? `<br>precision ${pct(b.precision[i])}` : ""),
  })), { min: 0, max: 1, fmt: (v) => pct(v, 0), width: 380 });
  htmlEl("h3", {}, c3, `misclassified (${b.n_misclassified}) · click to inspect`);
  const list = htmlEl("div", { class: "mis-list" }, c3);
  if (!b.misclassified.length) htmlEl("span", { class: "muted" }, list, "none 🎉");
  b.misclassified.forEach((m) => {
    const btn = htmlEl("button", { title: m.codes.join(", ") }, list,
      `#${m.i}: ${classes[m.label]} → ${classes[m.pred]}`);
    btn.addEventListener("click", () => {
      setInput(m.codes, m.label, `batch item #${m.i} (${b.source})`);
      $("card-input").scrollIntoView({ behavior: "smooth" });
    });
  });
  if (b.n_misclassified > b.misclassified.length) {
    htmlEl("div", { class: "small muted", style: "margin-top:6px" }, c3, `(first ${b.misclassified.length} shown)`);
  }
}

// ------------------------------------------------------------------ compare
async function runCompare() {
  const stop = stopwatch($("compare-timer"));
  const r4 = await runRtl(4, { quiet: true });
  const r8 = r4 ? await runRtl(8, { quiet: true }) : null;
  stop();
  if (!r4 || !r8) return;
  renderRtl();
  showTrace(S.traceN, S.runs[S.traceN].trace, S.runs[S.traceN].codes);
  renderCompare(r4, r8);
}
function renderCompare(r4, r8) {
  const box = clear($("compare-out"));
  const same = JSON.stringify(r4.rtl.logits) === JSON.stringify(r8.rtl.logits);
  const top = htmlEl("div", { class: "split" }, box);
  const left = htmlEl("div", {}, top), right = htmlEl("div", {}, top);
  const row = htmlEl("div", { class: "row" }, left);
  badge(row, same && r4.bit_exact && r8.bit_exact, same ? "identical logits on both arrays (and bit-exact vs Python)" : "logits differ!");
  const t = htmlEl("table", { class: "cmp", style: "margin-top:10px" }, left);
  const hr = htmlEl("tr", {}, htmlEl("thead", {}, t));
  for (const h of ["", "4×4 array", "8×8 array", "8×8 vs 4×4"]) htmlEl("th", {}, hr, h);
  const tb = htmlEl("tbody", {}, t);
  const a = r4.stats, b = r8.stats;
  const rows = [
    ["processing elements (PEs)", a.pes, b.pes, `${b.pes / a.pes}× hardware`],
    ["weight tiles per inference", a.tiles, b.tiles, `${(a.tiles / b.tiles).toFixed(0)}× fewer`],
    ["clock cycles", a.cycles, b.cycles, `${(a.cycles / b.cycles).toFixed(2)}× faster`],
    ["latency @ 50 MHz (µs)", fmtUs(a.latency_us["50"]), fmtUs(b.latency_us["50"]), ""],
    ["latency @ 100 MHz (µs)", fmtUs(a.latency_us["100"]), fmtUs(b.latency_us["100"]), ""],
    ["MACs performed", a.macs, b.macs, "same work"],
    ["PE utilisation", pct(a.util), pct(b.util), "lower: more PEs wait"],
    ["predicted gesture", S.meta.classes[r4.rtl.cls], S.meta.classes[r8.rtl.cls], same ? "same" : "DIFFERENT"],
    ["xsim wall time (s)", a.xsim_s.toFixed(1), b.xsim_s.toFixed(1), ""],
  ];
  rows.forEach((r) => {
    const tr = htmlEl("tr", {}, tb);
    r.forEach((v, i) => htmlEl("td", { class: i ? "mono" : "" }, tr, String(v)));
  });
  htmlEl("h3", {}, right, "where the cycles go (per FSM state)");
  const states = S.meta.states.filter((s) => s !== "IDLE");
  const colors = states.map((s) => STATE_COLORS[S.meta.states.indexOf(s)]);
  stackedH(htmlEl("div", {}, right), [
    { label: "4×4", values: states.map((s) => r4.state_hist[s] ?? 0) },
    { label: "8×8", values: states.map((s) => r8.state_hist[s] ?? 0) },
  ], states, colors, { width: 640 });
  htmlEl("p", { class: "small muted" }, right,
    "WLOAD (loading a weight tile) and WAITY (the wave filling and draining the array) dominate because every " +
    "weight tile is used by just one input vector (batch = 1). Utilisation ≈ 1 / (3N + 1): a bigger array " +
    "finishes sooner but each PE is busy a smaller fraction of the time. Batching fixes this.");
}

// ------------------------------------------------------------------ init
async function init() {
  try {
    S.status = await api("/api/status");
  } catch (e) {
    renderChips(null);
    toast(e.message, e.detail);
    return;
  }
  S.meta = S.status.meta;
  renderChips(S.status);
  try { S.model = await api("/api/model"); } catch { S.model = null; }

  editor = createEditor($("editor"), onEdit, { cm: S.meta.cm_per_lsb, ms: S.meta.sample_ms });
  view = createArrayView($("array-view"), S.meta);
  buildPills();

  $("noise").addEventListener("input", () => { $("noise-val").textContent = (+$("noise").value).toFixed(2); });
  $("b-noise").addEventListener("input", () => { $("b-noise-val").textContent = (+$("b-noise").value).toFixed(2); });
  $("btn-generate").addEventListener("click", () => {
    const on = $("class-pills").querySelector(".pill.on");
    generate(on ? +on.dataset.cls : null);
  });
  $("btn-test").addEventListener("click", () => loadTest(+$("test-index").value));
  $("btn-clear").addEventListener("click", () => setInput(new Array(16).fill(127), null, "cleared (all no echo)"));
  $("codes").addEventListener("change", () => {
    const v = $("codes").value.split(/[\s,;]+/).filter((s) => s !== "").map(Number);
    if (v.length !== 16 || v.some((x) => !Number.isInteger(x) || x < 0 || x > 127)) {
      toast("need exactly 16 integers between 0 and 127", "", "info");
      $("codes").value = S.codes.join(", ");
      return;
    }
    setInput(v, null, "pasted codes (no true class)");
  });
  setRunN = seg("run-n", (n) => { S.runN = n; renderRtl(); afterInputChange(); });
  setTraceN = seg("trace-n", (n) => pickTrace(n));
  setBatchN = seg("b-n", (n) => { S.batchN = n; });
  $("btn-run").addEventListener("click", () => runRtl(S.runN));
  $("btn-batch").addEventListener("click", runBatch);
  $("btn-compare").addEventListener("click", runCompare);
  $("b-source").addEventListener("change", batchFormVisibility);
  $("b-engine").addEventListener("change", () => setBusy(S.busy));
  batchFormVisibility();
  renderRtl();
  htmlEl("div", { class: "placeholder" }, $("batch-out"), "Choose the inputs and press Run batch.");
  htmlEl("div", { class: "placeholder" }, $("compare-out"),
    "Runs the current input on the 4×4 and the 8×8 RTL and compares cycles, latency and utilisation.");
  setTimeout(refreshStatus, 1500);

  // first input + a trace to look at
  const demo = params.get("demo") === "1";
  if (demo) {
    $("noise").value = 0.2; $("noise-val").textContent = "0.20"; $("seed").value = 7;
    await generate(2);
  } else {
    await loadTest(10);
  }
  await pickTrace(4);
  view.seek(11);                       // open on the diagonal wave, not on an empty array
  if (demo) await runDemo(+(params.get("n") || 4));
}
let setRunN = () => {}, setTraceN = () => {}, setBatchN = () => {};

async function runDemo(N) {
  await predict();
  if (rtlReady()) {
    await runRtl(N);
    view.pause();
    view.seek(+(params.get("cycle") || 11));
    $("b-engine").value = "rtl";
    $("b-count").value = params.get("count") || 200;
    S.batchN = N;
    setBatchN(N);
    await runBatch();
    await runCompare();
    view.seek(+(params.get("cycle") || 11));
  } else {
    $("b-engine").value = "golden";
    $("b-count").value = 1000;
    await runBatch();
  }
  document.body.dataset.demoDone = "1";
}

init();
