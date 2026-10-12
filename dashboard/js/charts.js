// =============================================================================
// dashboard/js/charts.js - tiny SVG chart helpers (no libraries)
//   svgEl / htmlEl / clear      DOM helpers
//   tip(node, fn)               hover tooltip (fn returns HTML text)
//   barsH(el, items, opts)      horizontal bars from a zero baseline (signed OK)
//   heatmap(el, m, rows, cols)  sequential-blue matrix with numbers in cells
//   stackedH(el, rows, names, colors)  stacked horizontal bars + legend
//   seqColor / divColor / textOn  colour scales (dark mode)
// Mark specs: bars <= 22 px, 4 px rounded data end, 2 px surface gaps,
// hairline grid, text always in text colours (never the series colour).
// =============================================================================

const NS = "http://www.w3.org/2000/svg";

export function svgEl(tag, attrs = {}, parent = null) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

export function htmlEl(tag, attrs = {}, parent = null, text = null) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v);
  }
  if (text !== null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

// ---------------- tooltip ----------------
export function tip(node, fn) {
  const box = document.getElementById("tooltip");
  node.addEventListener("mousemove", (e) => {
    box.innerHTML = fn();
    box.style.display = "block";
    const w = box.offsetWidth;
    box.style.left = `${Math.min(e.clientX + 14, window.innerWidth - w - 8)}px`;
    box.style.top = `${e.clientY + 14}px`;
  });
  node.addEventListener("mouseleave", () => { box.style.display = "none"; });
}

// ---------------- colour scales ----------------
const C = {
  surface: "#1a1a19", raised: "#232322", text: "#f0efec", text2: "#c3c2b7", muted: "#898781",
  grid: "#2c2c2a", axis: "#383835", accent: "#3987e5", hot: "#d95926",
};
export const COLORS = C;
// FSM states LAYER..DONE -> categorical slots 1..8 (dark steps), IDLE -> gray
export const STATE_COLORS = ["#5f5e5a", "#3987e5", "#d95926", "#199e70", "#c98500",
  "#d55181", "#008300", "#9085e9", "#e66767"];

function hexToRgb(h) {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function rgbToHex([r, g, b]) {
  return "#" + [r, g, b].map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");
}
function mix(a, b, t) {
  const A = hexToRgb(a), B = hexToRgb(b);
  return rgbToHex(A.map((v, i) => v + (B[i] - v) * t));
}
// sequential (dark mode): near-surface navy -> bright blue
export function seqColor(t) {
  t = Math.max(0, Math.min(1, t));
  return t < 0.5 ? mix("#1d2b3d", "#256abf", t * 2) : mix("#256abf", "#86b6ef", (t - 0.5) * 2);
}
// diverging: blue (negative) <-> gray midpoint <-> red (positive)
export function divColor(v, max) {
  const t = Math.max(-1, Math.min(1, max ? v / max : 0));
  return t < 0 ? mix("#383835", "#3987e5", -t) : mix("#383835", "#e66767", t);
}
export function textOn(hex) {
  const [r, g, b] = hexToRgb(hex).map((v) => {
    v /= 255;
    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.25 ? "#0b0b0b" : "#ffffff";
}

// ---------------- horizontal bars ----------------
// items: [{label, value, color?, muted?, note?, title?}]
export function barsH(el, items, opts = {}) {
  clear(el);
  const rowH = opts.rowH ?? 26, labelW = opts.labelW ?? 64, valW = opts.valW ?? 58;
  const W = opts.width ?? 420, H = items.length * rowH + 6;
  const vals = items.map((d) => d.value ?? 0);
  const lo = Math.min(0, opts.min ?? Math.min(...vals));
  const hi = Math.max(0, opts.max ?? Math.max(...vals));
  const plotW = W - labelW - valW;
  const x = (v) => labelW + ((v - lo) / ((hi - lo) || 1)) * plotW;
  const s = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "array-svg" }, el);
  svgEl("line", { x1: x(0), x2: x(0), y1: 0, y2: H, stroke: C.axis, "stroke-width": 1 }, s);
  const fmt = opts.fmt ?? ((v) => String(v));
  items.forEach((d, i) => {
    const y = i * rowH + 3, bh = Math.min(16, rowH - 8), v = d.value ?? 0;
    const g = svgEl("g", {}, s);
    svgEl("rect", { x: 0, y, width: W, height: rowH, fill: "transparent" }, g);   // hit area
    svgEl("text", { x: labelW - 8, y: y + rowH / 2 + 4, "text-anchor": "end", fill: d.muted ? C.muted : C.text2,
      "font-size": 12.5 }, g).textContent = d.label;
    const x0 = Math.min(x(0), x(v)), w = Math.max(Math.abs(x(v) - x(0)), v === 0 ? 0 : 2);
    const r = Math.min(4, w / 2);
    // 4 px rounded data end, square at the baseline
    const pos = v >= 0, y0 = y + (rowH - bh) / 2;
    const path = pos
      ? `M${x0},${y0} h${w - r} a${r},${r} 0 0 1 ${r},${r} v${bh - 2 * r} a${r},${r} 0 0 1 -${r},${r} h-${w - r} z`
      : `M${x0 + w},${y0} h-${w - r} a${r},${r} 0 0 0 -${r},${r} v${bh - 2 * r} a${r},${r} 0 0 0 ${r},${r} h${w - r} z`;
    if (w > 0) svgEl("path", { d: path, fill: d.muted ? C.axis : (d.color ?? C.accent) }, g);
    svgEl("text", { x: pos ? Math.max(x(v), x(0)) + 6 : Math.min(x(v), x(0)) - 6, y: y + rowH / 2 + 4,
      "text-anchor": pos ? "start" : "end", fill: d.muted ? C.muted : C.text, "font-size": 12.5,
      class: "mono" }, g).textContent = fmt(v);
    if (d.title) tip(g, () => d.title);
  });
  return s;
}

// ---------------- heatmap (confusion matrix) ----------------
export function heatmap(el, m, rowLabels, colLabels, opts = {}) {
  clear(el);
  const n = rowLabels.length, k = colLabels.length, cell = opts.cell ?? 46, lw = 58, th = 30;
  const W = lw + k * cell + 4, H = th + n * cell + 22;
  const s = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "array-svg", style: `max-width:${W * 1.3}px` }, el);
  const max = Math.max(1, ...m.flat());
  colLabels.forEach((c, j) => svgEl("text", { x: lw + j * cell + cell / 2, y: th - 10, "text-anchor": "middle",
    fill: C.text2, "font-size": 11.5 }, s).textContent = c);
  rowLabels.forEach((r, i) => {
    svgEl("text", { x: lw - 8, y: th + i * cell + cell / 2 + 4, "text-anchor": "end", fill: C.text2,
      "font-size": 11.5 }, s).textContent = r;
    colLabels.forEach((c, j) => {
      const v = m[i][j], fill = v === 0 ? C.raised : seqColor(v / max);
      const g = svgEl("g", {}, s);
      svgEl("rect", { x: lw + j * cell + 1, y: th + i * cell + 1, width: cell - 2, height: cell - 2, rx: 4,
        fill, stroke: i === j ? C.text2 : "none", "stroke-width": i === j ? 1 : 0 }, g);
      svgEl("text", { x: lw + j * cell + cell / 2, y: th + i * cell + cell / 2 + 4, "text-anchor": "middle",
        fill: v === 0 ? C.muted : textOn(fill), "font-size": 12.5, class: "mono" }, g).textContent = v;
      tip(g, () => `true <b>${r}</b> → predicted <b>${c}</b>: ${v}`);
    });
  });
  svgEl("text", { x: lw + (k * cell) / 2, y: H - 4, "text-anchor": "middle", fill: C.muted, "font-size": 11 }, s)
    .textContent = opts.xTitle ?? "predicted";
  return s;
}

// ---------------- stacked horizontal bars ----------------
// rows: [{label, values: [..]}], names/colors per segment
export function stackedH(el, rows, names, colors, opts = {}) {
  clear(el);
  const W = opts.width ?? 900, rowH = 38, lw = 70, rw = 70;
  const H = rows.length * rowH + 4;
  const s = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "array-svg" }, el);
  const max = Math.max(...rows.map((r) => r.values.reduce((a, b) => a + b, 0)));
  const sx = (W - lw - rw) / (max || 1);
  rows.forEach((r, i) => {
    const y = i * rowH + 8, bh = 22;
    svgEl("text", { x: lw - 10, y: y + 15, "text-anchor": "end", fill: C.text2, "font-size": 13 }, s).textContent = r.label;
    let x = lw;
    r.values.forEach((v, j) => {
      if (!v) return;
      const w = v * sx;
      const g = svgEl("g", {}, s);
      svgEl("rect", { x, y, width: Math.max(0, w - 2), height: bh, fill: colors[j], rx: 2 }, g);   // 2 px surface gap
      if (w > 34) svgEl("text", { x: x + (w - 2) / 2, y: y + 15, "text-anchor": "middle", fill: textOn(colors[j]),
        "font-size": 11.5, class: "mono" }, g).textContent = v;
      tip(g, () => `<b>${r.label}</b> · ${names[j]}: ${v} cycles (${((100 * v) / r.values.reduce((a, b) => a + b, 0)).toFixed(0)} %)`);
      x += w;
    });
    svgEl("text", { x: x + 8, y: y + 15, fill: C.text, "font-size": 13, class: "mono" }, s)
      .textContent = `${r.values.reduce((a, b) => a + b, 0)}`;
  });
  const leg = htmlEl("div", { class: "legend" }, el);
  names.forEach((n, j) => htmlEl("span", { html: `<i style="background:${colors[j]}"></i>${n}` }, leg));
  return s;
}

// ---------------- vertical columns (small signed series, e.g. 16 activations) ----------------
// values: numbers; opts: {labels, width, height, fmt, color, mutedFrom}
export function columnsV(el, values, opts = {}) {
  clear(el);
  const W = opts.width ?? 620, H = opts.height ?? 120, top = 16, bot = 20;
  const n = values.length, band = W / n, bw = Math.min(22, band - 6);
  const lo = Math.min(0, ...values), hi = Math.max(1, ...values);
  const y = (v) => top + (1 - (v - lo) / ((hi - lo) || 1)) * (H - top - bot);
  const s = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "array-svg" }, el);
  svgEl("line", { x1: 0, x2: W, y1: y(0), y2: y(0), stroke: C.axis, "stroke-width": 1 }, s);
  const fmt = opts.fmt ?? ((v) => String(v));
  values.forEach((v, i) => {
    const x = i * band + (band - bw) / 2, g = svgEl("g", {}, s);
    svgEl("rect", { x: i * band, y: 0, width: band, height: H, fill: "transparent" }, g);
    const muted = opts.mutedFrom !== undefined && i >= opts.mutedFrom;
    const y0 = Math.min(y(0), y(v)), h = Math.abs(y(v) - y(0));
    if (h > 0) {
      const r = Math.min(4, h, bw / 2), up = v >= 0;
      const d = up
        ? `M${x},${y0 + h} v-${h - r} a${r},${r} 0 0 1 ${r},-${r} h${bw - 2 * r} a${r},${r} 0 0 1 ${r},${r} v${h - r} z`
        : `M${x},${y0} v${h - r} a${r},${r} 0 0 0 ${r},${r} h${bw - 2 * r} a${r},${r} 0 0 0 ${r},-${r} v-${h - r} z`;
      svgEl("path", { d, fill: muted ? C.axis : (opts.color ?? C.accent) }, g);
    }
    svgEl("text", { x: x + bw / 2, y: v >= 0 ? y(v) - 4 : y(v) + 12, "text-anchor": "middle", "font-size": 10.5,
      fill: v === 0 ? C.muted : C.text2, class: "mono" }, g).textContent = fmt(v);
    if (opts.labels) svgEl("text", { x: x + bw / 2, y: H - 5, "text-anchor": "middle", "font-size": 10.5,
      fill: C.muted }, g).textContent = opts.labels[i];
    if (opts.title) tip(g, () => opts.title(i, v));
  });
  return s;
}
