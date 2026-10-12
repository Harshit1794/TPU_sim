// =============================================================================
// dashboard/js/array_view.js - cycle-by-cycle replay of the RTL trace
//   createArrayView(container, meta) -> { load(trace, ctx), seek(frame), pause() }
//
//   trace : {N, rows, cols:{cycle,state,layer,mt,kt,w_load,x_valid,y_valid,act_we,
//            xin_r,xinv_r, act_r_c,a_r_c,w_r_c,p_r_c, ybot_c,acc_c,rq_c}, source, time}
//           exactly the columns of pe_trace.csv written by tb/tb_tpu_core_trained.sv
//   ctx   : {codes: the 16 input codes of the traced inference (or null),
//            model: {W1q, W2q} for the weight-tile mini-map (or null)}
//
//   Shows: the N x N PE grid (stationary weight w, activation a, partial sum S
//   of every PE doing a MAC, orange with a fading trail = the wave), skewed
//   inputs on the left, column outputs/accumulators below, the activation
//   memory being read and written, the FSM state, a clickable FSM timeline and
//   a space-time activity map. Click a PE to see its MAC equation.
// =============================================================================
import { svgEl, htmlEl, clear, divColor, STATE_COLORS, COLORS as C } from "./charts.js";

const LAYER_TEXT = ["layer 1: 16 inputs → 16 hidden (ReLU)", "layer 2: 16 hidden → 8 outputs (5 classes + 3 padding)"];

export function createArrayView(root, meta) {
  let T = null;            // current trace (columns)
  let N = 4, rows = 0, frame = 0, pos = 0, playing = false, speed = 8, lastTs = null;
  let trail = null, writes = [], ctx = {}, selPE = null;
  let els = {};

  // -------------------------------------------------------------- building
  function build() {
    clear(root);
    const wrap = htmlEl("div", { class: "array-wrap" }, root);
    const left = htmlEl("div", {}, wrap);
    els.svg = svgEl("svg", { class: "array-svg" }, left);
    els.mem = htmlEl("div", { class: "mem-strips" }, left);
    const side = htmlEl("div", { class: "side" }, wrap);
    els.side = side;
    htmlEl("h4", {}, side, "clock cycle");
    els.cyc = htmlEl("div", { class: "cyc mono" }, side);
    els.state = htmlEl("div", { class: "state" }, side);
    els.desc = htmlEl("div", { class: "desc" }, side);
    els.kv = htmlEl("div", { class: "kv" }, side);
    els.pe = htmlEl("div", { class: "pe-detail" }, side);
    htmlEl("h4", { style: "margin-top:12px" }, side, "weight matrices (current tile outlined)");
    els.wmap = htmlEl("canvas", { class: "strip", style: "cursor:default;margin-top:6px" }, side);

    const tr = htmlEl("div", { class: "transport" }, root);
    const btn = (txt, title, fn) => {
      const b = htmlEl("button", { class: "btn icon", title }, tr, txt);
      b.addEventListener("click", fn);
      return b;
    };
    btn("⏮", "first cycle", () => seek(0));
    btn("⏪", "previous state change (Shift+←)", () => jumpState(-1));
    btn("◀", "one cycle back (←)", () => seek(frame - 1));
    els.play = btn("▶ play", "play / pause (Space)", toggle);
    els.play.classList.add("primary");
    btn("▶|", "one cycle forward (→)", () => seek(frame + 1));
    btn("⏩", "next state change (Shift+→)", () => jumpState(1));
    btn("⏭", "last cycle", () => seek(rows - 1));
    const sp = htmlEl("label", { class: "field" }, tr);
    sp.append("speed");
    els.speed = htmlEl("input", { type: "range", min: 1, max: 60, value: speed }, sp);
    els.speedVal = htmlEl("span", { class: "mono" }, sp, `${speed} cyc/s`);
    els.speed.addEventListener("input", () => {
      speed = +els.speed.value;
      els.speedVal.textContent = `${speed} cyc/s`;
    });
    els.scrub = htmlEl("input", { type: "range", class: "scrub", min: 0, max: 0, value: 0 }, tr);
    els.scrub.addEventListener("input", () => { pause(); seek(+els.scrub.value); });

    htmlEl("div", { class: "small muted", style: "margin-top:6px" }, root, "controller FSM state per cycle (click to jump)");
    els.timeline = htmlEl("canvas", { class: "strip", height: 26 }, root);
    htmlEl("div", { class: "small muted", style: "margin-top:8px" }, root,
      "PE activity per cycle (one row per PE, orange = MAC): each diagonal stripe is one input slice rippling through one weight tile");
    els.activity = htmlEl("canvas", { class: "strip" }, root);
    els.legend = htmlEl("div", { class: "legend" }, root);
    for (const c of [els.timeline, els.activity]) {
      const seekFromEvent = (e) => {
        const r = c.getBoundingClientRect();
        seek(Math.floor(((e.clientX - r.left) / r.width) * rows));
      };
      c.addEventListener("pointerdown", (e) => { pause(); c.setPointerCapture(e.pointerId); seekFromEvent(e); });
      c.addEventListener("pointermove", (e) => { if (e.buttons) seekFromEvent(e); });
    }
  }

  function buildGrid() {
    const s = els.svg;
    clear(s);
    const cs = N === 4 ? 92 : 56, gap = N === 4 ? 10 : 6, lx = 112, ty = 34;
    const W = lx + N * (cs + gap) + 6, H = ty + N * (cs + gap) + 74;
    s.setAttribute("viewBox", `0 0 ${W} ${H}`);
    s.setAttribute("style", `max-width:${N === 4 ? 620 : 760}px;margin:0 auto`);
    els.geom = { cs, gap, lx, ty, W, H };
    els.topNote = svgEl("text", { x: lx + (N * (cs + gap)) / 2, y: 16, "text-anchor": "middle", fill: C.muted,
      "font-size": 12 }, s);
    els.cells = [];
    els.xin = [];
    for (let r = 0; r < N; r++) {
      const y = ty + r * (cs + gap);
      svgEl("line", { x1: lx - 30, x2: lx - 4, y1: y + cs / 2, y2: y + cs / 2, stroke: C.axis, "stroke-width": 2 }, s);
      svgEl("path", { d: `M${lx - 4},${y + cs / 2} l-7,-4 v8 z`, fill: C.axis }, s);
      els.xin.push(svgEl("text", { x: lx - 36, y: y + cs / 2 + 4, "text-anchor": "end", "font-size": N === 4 ? 13 : 11,
        class: "mono", fill: C.muted }, s));
      const rowCells = [];
      for (let c = 0; c < N; c++) {
        const x = lx + c * (cs + gap);
        const g = svgEl("g", { style: "cursor:pointer" }, s);
        const base = svgEl("rect", { x, y, width: cs, height: cs, rx: 8, fill: C.raised }, g);
        const hot = svgEl("rect", { x, y, width: cs, height: cs, rx: 8, fill: C.hot, opacity: 0 }, g);
        const ring = svgEl("rect", { x: x + 1, y: y + 1, width: cs - 2, height: cs - 2, rx: 7, fill: "none",
          stroke: "#f0efec", "stroke-width": 0 }, g);
        const fs = N === 4 ? 12.5 : 10.5;
        const tw = svgEl("text", { x: x + cs / 2, y: y + (N === 4 ? 22 : 17), "text-anchor": "middle", "font-size": fs,
          class: "mono" }, g);
        const ta = svgEl("text", { x: x + cs / 2, y: y + cs / 2 + 5, "text-anchor": "middle", "font-size": fs + 1,
          class: "mono", "font-weight": 600 }, g);
        const tp = svgEl("text", { x: x + cs / 2, y: y + cs - (N === 4 ? 13 : 8), "text-anchor": "middle",
          "font-size": fs, class: "mono" }, g);
        if (c < N - 1) svgEl("path", { d: `M${x + cs + 1},${y + cs / 2 - 4} l${gap - 2},4 l-${gap - 2},4 z`, fill: C.axis }, s);
        if (r < N - 1) svgEl("path", { d: `M${x + cs / 2 - 4},${y + cs + 1} l4,${gap - 2} l4,-${gap - 2} z`, fill: C.axis }, s);
        g.addEventListener("click", () => { selPE = [r, c]; render(true); });
        rowCells.push({ base, hot, ring, tw, ta, tp });
      }
      els.cells.push(rowCells);
    }
    const yb = ty + N * (cs + gap);
    svgEl("text", { x: lx - 12, y: yb + 18, "text-anchor": "end", fill: C.muted, "font-size": 11.5 }, s).textContent = "column out";
    svgEl("text", { x: lx - 12, y: yb + 40, "text-anchor": "end", fill: C.muted, "font-size": 11.5 }, s).textContent = "accumulator";
    svgEl("text", { x: 4, y: ty - 10, fill: C.muted, "font-size": 11.5 }, s).textContent = "skewed input →";
    els.ybot = [];
    els.acc = [];
    for (let c = 0; c < N; c++) {
      const x = lx + c * (cs + gap) + cs / 2;
      els.ybot.push(svgEl("text", { x, y: yb + 18, "text-anchor": "middle", "font-size": N === 4 ? 12.5 : 10.5,
        class: "mono", fill: C.text }, s));
      els.acc.push(svgEl("text", { x, y: yb + 40, "text-anchor": "middle", "font-size": N === 4 ? 12.5 : 10.5,
        class: "mono", fill: C.text2 }, s));
    }
    els.bottomNote = svgEl("text", { x: lx + (N * (cs + gap)) / 2, y: H - 8, "text-anchor": "middle", fill: C.muted,
      "font-size": 11.5 }, s);
    els.bottomNote.textContent = "partial sums fall DOWN the columns · activations move RIGHT along the rows";
  }

  // -------------------------------------------------------------- loading
  function col(name, t) { const v = T[name]; return v ? v[t] : null; }

  function load(trace, context = {}) {
    T = trace.cols;
    N = trace.N;
    rows = trace.rows;
    ctx = context;
    selPE = null;
    if (!els.svg) build();
    buildGrid();
    // fading trail per PE (the "afterglow" that makes the wave visible)
    trail = [];
    let prev = new Array(N * N).fill(0);
    for (let t = 0; t < rows; t++) {
      const cur = new Array(N * N);
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
        const k = r * N + c;
        cur[k] = col(`act_${r}_${c}`, t) === 1 ? 1 : prev[k] * 0.55;
      }
      trail.push(cur);
      prev = cur;
    }
    // write-back events (requant results stored into the activation buffer)
    writes = [];
    for (let t = 0; t < rows; t++) {
      if (col("act_we", t) === 1) {
        writes.push({ t, layer: col("layer", t), mt: col("mt", t),
          vals: Array.from({ length: N }, (_, c) => col(`rq_${c}`, t)) });
      }
    }
    els.scrub.max = rows - 1;
    drawActivity();
    drawLegend();
    frame = Math.min(frame, rows - 1);
    pos = frame;
    seek(frame);
  }

  // -------------------------------------------------------------- rendering
  function render(force = false) {
    if (!T) return;
    const t = frame;
    const st = col("state", t) ?? 0, name = meta.states[st] ?? "?";
    const layer = col("layer", t), mt = col("mt", t), kt = col("kt", t);
    const loading = name === "WLOAD";
    let nAct = 0;
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const e = els.cells[r][c], k = r * N + c;
      const active = col(`act_${r}_${c}`, t) === 1;
      if (active) nAct++;
      const tr = trail[t][k];
      e.hot.setAttribute("opacity", active ? 1 : tr * 0.8);
      e.base.setAttribute("fill", loading ? "#1f3550" : C.raised);
      const light = tr > 0.45;
      const w = col(`w_${r}_${c}`, t);
      e.tw.textContent = N === 4 ? `w ${w ?? "x"}` : `${w ?? "x"}`;
      e.tw.setAttribute("fill", light ? "#ffe9df" : (loading ? "#86b6ef" : C.muted));
      e.ta.textContent = active && N === 4 ? `a ${col(`a_${r}_${c}`, t)}` : "";
      e.ta.setAttribute("fill", "#ffffff");
      e.tp.textContent = active ? (N === 4 ? `Σ ${col(`p_${r}_${c}`, t)}` : `${col(`p_${r}_${c}`, t)}`) : "";
      e.tp.setAttribute("fill", "#ffffff");
      const sel = selPE && selPE[0] === r && selPE[1] === c;
      e.ring.setAttribute("stroke-width", sel ? 2 : 0);
    }
    for (let r = 0; r < N; r++) {
      const v = col(`xinv_${r}`, t) === 1;
      els.xin[r].textContent = v ? `x ${col(`xin_${r}`, t)}` : "·";
      els.xin[r].setAttribute("fill", v ? C.accent : C.muted);
    }
    for (let c = 0; c < N; c++) {
      const out = col(`act_${N - 1}_${c}`, t) === 1;
      els.ybot[c].textContent = out ? `${col(`p_${N - 1}_${c}`, t)}` : "";
      els.acc[c].textContent = `${col(`acc_${c}`, t) ?? "x"}`;
    }
    els.topNote.textContent = loading ? "↓ weight tile shifting DOWN into the PEs (one row per clock) ↓"
      : "weights stay put while data flows (weight-stationary)";
    els.topNote.setAttribute("fill", loading ? C.accent : C.muted);

    // side panel
    els.cyc.textContent = `${col("cycle", t)} / ${rows - 1}`;
    clear(els.state);
    htmlEl("span", { class: "sw", style: `background:${STATE_COLORS[st]}` }, els.state);
    htmlEl("span", {}, els.state, name);
    els.desc.textContent = meta.state_text[name] ?? "";
    clear(els.kv);
    const kv = (k, v) => { htmlEl("span", {}, els.kv, k); htmlEl("span", { class: "mono" }, els.kv, v); };
    kv("layer", LAYER_TEXT[layer] ?? `${layer}`);
    kv("output tile mt", `${mt}  (outputs ${mt * N}..${mt * N + N - 1})`);
    kv("input tile kt", `${kt}  (inputs ${kt * N}..${kt * N + N - 1})`);
    kv("PEs doing a MAC", `${nAct} / ${N * N}`);
    kv("strobes", ["w_load", "x_valid", "y_valid", "act_we"].filter((s) => col(s, t) === 1).join(" ") || "-");
    renderPE(t);
    renderMem(t, layer, mt, kt, name);
    renderWmap(layer, mt, kt, name);
    drawTimelineCursor();
    els.scrub.value = t;
  }

  function renderPE(t) {
    clear(els.pe);
    if (!selPE) {
      els.pe.innerHTML = '<span class="muted">Click a PE to see its multiply-accumulate.</span>';
      return;
    }
    const [r, c] = selPE;
    const active = col(`act_${r}_${c}`, t) === 1;
    const w = col(`w_${r}_${c}`, t), a = col(`a_${r}_${c}`, t), p = col(`p_${r}_${c}`, t);
    const pin = r === 0 ? 0 : (t > 0 ? col(`p_${r - 1}_${c}`, t - 1) : null);
    htmlEl("div", { style: "font-weight:600" }, els.pe, `PE[${r}][${c}]  (input row ${r}, output column ${c})`);
    if (active) {
      htmlEl("div", { class: "mono", style: "margin-top:4px" }, els.pe,
        `Σ_out = Σ_in + a × w = ${pin} + ${a} × ${w} = ${p}`);
      htmlEl("div", { class: "muted small" }, els.pe,
        r === 0 ? "top row: Σ_in = 0" : `Σ_in came from PE[${r - 1}][${c}] one cycle earlier`);
    } else {
      htmlEl("div", { class: "muted", style: "margin-top:4px" }, els.pe,
        `idle this cycle; holding weight w = ${w}`);
    }
  }

  function renderMem(t, layer, mt, kt, name) {
    clear(els.mem);
    const inLayer = !["IDLE", "DONE"].includes(name);
    const h = new Array(16).fill(null), lg = new Array(8).fill(null);
    let fresh = null;
    for (const w of writes) {
      if (w.t > t) break;
      const dst = w.layer === 0 ? h : lg;
      w.vals.forEach((v, c) => { dst[w.mt * N + c] = v; });
      if (w.t === t) fresh = w;
    }
    const readVals = layer === 0 ? (ctx.codes ?? new Array(16).fill(null)) : h;
    const writeVals = layer === 0 ? h : lg;
    const strip = (label, vals, selLo, selHi, newLo, newHi, padFrom = 99) => {
      htmlEl("span", { class: "muted" }, els.mem, label);
      const s = htmlEl("div", { class: "mem-strip", style: `grid-template-columns:repeat(${vals.length},minmax(0,1fr));max-width:${vals.length * 6.25}%` }, els.mem);
      vals.forEach((v, i) => {
        const cls = [v === null ? "empty" : "", i >= selLo && i <= selHi ? "sel" : "",
          i >= newLo && i <= newHi ? "new" : ""].join(" ");
        htmlEl("div", { class: cls, title: i >= padFrom ? "padding output (weights are 0)" : "" }, s,
          v === null ? "·" : String(v));
      });
    };
    const busyTile = inLayer && ["WLOAD", "XSTREAM", "WAITY"].includes(name);
    strip(layer === 0 ? "reading x (bank 0)" : "reading h (bank 1)", readVals,
      busyTile ? kt * N : -1, busyTile ? kt * N + N - 1 : -1, -1, -1);
    const nl = fresh && fresh.layer === layer ? fresh.mt * N : -1;
    strip(layer === 0 ? "writing h (bank 1)" : "writing logits (bank 0)", writeVals, -1, -1,
      nl, nl >= 0 ? nl + N - 1 : -1, layer === 0 ? 99 : 5);
  }

  function renderWmap(layer, mt, kt, name) {
    const cv = els.wmap, m = ctx.model;
    const dpr = window.devicePixelRatio || 1;
    const Wd = cv.clientWidth || 300, cell = Math.min(10, Math.floor((Wd - 24) / 24));
    const Hd = cell * 16 + 18;
    cv.width = Wd * dpr; cv.height = Hd * dpr; cv.style.height = `${Hd}px`;
    const g = cv.getContext("2d");
    g.scale(dpr, dpr);
    g.clearRect(0, 0, Wd, Hd);
    if (!m) { g.fillStyle = C.muted; g.font = "12px system-ui"; g.fillText("(weights unavailable)", 4, 14); return; }
    const mats = [m.W1q, m.W2q];
    let x0 = 0;
    mats.forEach((W, L) => {
      const maxAbs = Math.max(...W.flat().map(Math.abs)) || 1;
      for (let k = 0; k < W.length; k++) for (let j = 0; j < W[0].length; j++) {
        g.fillStyle = divColor(W[k][j], maxAbs);
        g.fillRect(x0 + j * cell, k * cell, cell - 1, cell - 1);
      }
      g.fillStyle = C.muted; g.font = "11px system-ui";
      g.fillText(L === 0 ? "W1 (16×16)" : "W2 (16×8)", x0, 16 * cell + 13);
      if (L === layer && !["IDLE", "DONE"].includes(name)) {
        g.strokeStyle = "#f0efec"; g.lineWidth = 2;
        g.strokeRect(x0 + mt * N * cell - 1, kt * N * cell - 1, N * cell + 1, N * cell + 1);
      }
      x0 += W[0].length * cell + 18;
    });
  }

  // -------------------------------------------------------------- strips
  function sizeCanvas(cv, h) {
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth || 800;
    cv.width = w * dpr; cv.height = h * dpr; cv.style.height = `${h}px`;
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [g, w];
  }
  function drawActivity() {
    const rowH = N === 4 ? 4 : 1.5, h = Math.ceil(N * N * rowH);
    const [g, w] = sizeCanvas(els.activity, h);
    g.fillStyle = "#151514"; g.fillRect(0, 0, w, h);
    const cw = w / rows;
    g.fillStyle = C.hot;
    for (let t = 0; t < rows; t++) for (let k = 0; k < N * N; k++) {
      if (col(`act_${Math.floor(k / N)}_${k % N}`, t) === 1) g.fillRect(t * cw, k * rowH, Math.max(1, cw), rowH);
    }
    els.activityImg = g.getImageData(0, 0, els.activity.width, els.activity.height);
    drawTimelineCursor();
  }
  function drawTimelineCursor() {
    if (!T) return;
    const [g, w] = sizeCanvas(els.timeline, 26);
    const cw = w / rows;
    for (let t = 0; t < rows; t++) {
      g.fillStyle = STATE_COLORS[col("state", t) ?? 0];
      g.fillRect(t * cw, 2, cw + 0.6, 22);
    }
    g.fillStyle = "#ffffff";
    g.fillRect(frame * cw + cw / 2 - 1, 0, 2, 26);
    // activity cursor
    const ga = els.activity.getContext("2d");
    if (els.activityImg) {
      ga.putImageData(els.activityImg, 0, 0);
      const dpr = window.devicePixelRatio || 1;
      ga.setTransform(dpr, 0, 0, dpr, 0, 0);
      ga.fillStyle = "rgba(255,255,255,0.85)";
      ga.fillRect(frame * cw + cw / 2 - 1, 0, 2, els.activity.height / dpr);
    }
  }
  function drawLegend() {
    clear(els.legend);
    const used = [...new Set(T.state)].filter((s) => s !== null).sort((a, b) => a - b);
    used.forEach((s) => htmlEl("span", { html: `<i style="background:${STATE_COLORS[s]}"></i>${meta.states[s]}` }, els.legend));
  }

  // -------------------------------------------------------------- transport
  function seek(f) {
    if (!T) return;
    frame = Math.max(0, Math.min(rows - 1, f | 0));
    pos = frame;
    render();
  }
  function jumpState(dir) {
    pause();
    const s0 = col("state", frame);
    let f = frame + dir;
    while (f > 0 && f < rows - 1 && col("state", f) === s0) f += dir;
    if (dir < 0) {          // go to the START of the previous state run
      const s1 = col("state", f);
      while (f > 0 && col("state", f - 1) === s1) f--;
    }
    seek(f);
  }
  function tick(ts) {
    if (!playing) return;
    if (lastTs !== null) pos += ((ts - lastTs) / 1000) * speed;
    lastTs = ts;
    if (pos >= rows - 1) { pos = rows - 1; pause(); }
    if ((pos | 0) !== frame) { frame = pos | 0; render(); }
    requestAnimationFrame(tick);
  }
  function play() {
    if (!T) return;
    if (frame >= rows - 1) { frame = 0; pos = 0; }
    playing = true; lastTs = null;
    els.play.textContent = "⏸ pause";
    requestAnimationFrame(tick);
  }
  function pause() {
    playing = false;
    if (els.play) els.play.textContent = "▶ play";
  }
  function toggle() { playing ? pause() : play(); }

  document.addEventListener("keydown", (e) => {
    if (!T || ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.key === " ") { e.preventDefault(); toggle(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); e.shiftKey ? jumpState(1) : (pause(), seek(frame + 1)); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); e.shiftKey ? jumpState(-1) : (pause(), seek(frame - 1)); }
  });
  window.addEventListener("resize", () => { if (T) { drawActivity(); render(); } });

  build();
  return { load, seek, pause, play, get N() { return N; }, get loaded() { return !!T; } };
}
