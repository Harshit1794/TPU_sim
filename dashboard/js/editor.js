// =============================================================================
// dashboard/js/editor.js - the 16-sample gesture editor (SVG)
//   createEditor(svg, onChange) -> { set(codes), get() }
//   Drag (or sweep) across the plot to set samples; dragging into the shaded
//   top band sets "no echo" (code 127).
//   onChange(codes) fires on every user edit (not on set()).
// =============================================================================
import { svgEl, clear, COLORS as C } from "./charts.js";

const W = 620, H = 300, L = 46, R = 58, T = 26, B = 34;
const PW = W - L - R, PH = H - T - B;
const NO_ECHO = 127, BAND = 122;           // codes >= BAND snap to "no echo"

const xOf = (i) => L + ((i + 0.5) * PW) / 16;
const yOf = (code) => T + (1 - code / NO_ECHO) * PH;
const codeOf = (y) => Math.round(Math.max(0, Math.min(NO_ECHO, (1 - (y - T) / PH) * NO_ECHO)));
const idxOf = (x) => Math.max(0, Math.min(15, Math.floor(((x - L) / PW) * 16)));

export function createEditor(svg, onChange, meta = { cm: 0.5, ms: 50 }) {
  let codes = new Array(16).fill(NO_ECHO);
  let dragging = false, lastIdx = null;

  // ---- static layer: grid, axes, band
  clear(svg);
  const band = svgEl("rect", { x: L, y: T, width: PW, height: yOf(BAND) - T, fill: "#2a2316" }, svg);
  svgEl("text", { x: L + PW, y: T - 8, "text-anchor": "end", fill: C.muted, "font-size": 11 }, svg)
    .textContent = "shaded band = no echo (code 127): nothing within ~61 cm";
  for (const c of [0, 32, 64, 96]) {
    svgEl("line", { x1: L, x2: L + PW, y1: yOf(c), y2: yOf(c), stroke: C.grid, "stroke-width": 1 }, svg);
    svgEl("text", { x: L - 8, y: yOf(c) + 4, "text-anchor": "end", fill: C.muted, "font-size": 11, class: "mono" }, svg)
      .textContent = c;
    svgEl("text", { x: L + PW + 8, y: yOf(c) + 4, fill: C.muted, "font-size": 11, class: "mono" }, svg)
      .textContent = `${c * meta.cm} cm`;
  }
  svgEl("line", { x1: L, x2: L + PW, y1: yOf(0), y2: yOf(0), stroke: C.axis, "stroke-width": 1 }, svg);
  for (let i = 0; i < 16; i += 3) {
    svgEl("text", { x: xOf(i), y: H - 14, "text-anchor": "middle", fill: C.muted, "font-size": 11, class: "mono" }, svg)
      .textContent = `${i * meta.ms} ms`;
  }
  svgEl("text", { x: 12, y: T + PH / 2, fill: C.muted, "font-size": 11, transform: `rotate(-90 12 ${T + PH / 2})`,
    "text-anchor": "middle" }, svg).textContent = "INT8 code (distance)";
  const dyn = svgEl("g", {}, svg);
  const hit = svgEl("rect", { x: L, y: T, width: PW, height: PH, fill: "transparent", style: "cursor:crosshair;touch-action:none" }, svg);
  const hover = svgEl("text", { x: L + 6, y: H - 2, fill: C.text2, "font-size": 11.5 }, svg);

  function draw() {
    clear(dyn);
    const pts = codes.map((c, i) => `${xOf(i)},${yOf(c)}`).join(" ");
    svgEl("polyline", { points: pts, fill: "none", stroke: "#5f5e5a", "stroke-width": 2, "stroke-linejoin": "round" }, dyn);
    codes.forEach((c, i) => {
      if (c >= NO_ECHO) {
        const x = xOf(i), y = yOf(c) + 6, d = 5;
        svgEl("path", { d: `M${x - d},${y - d}L${x + d},${y + d}M${x + d},${y - d}L${x - d},${y + d}`,
          stroke: "#e66767", "stroke-width": 2.5, "stroke-linecap": "round" }, dyn);
      } else {
        svgEl("circle", { cx: xOf(i), cy: yOf(c), r: 6, fill: C.accent, stroke: C.surface, "stroke-width": 2 }, dyn);
      }
    });
    band.setAttribute("fill", "#2a2316");
  }

  function pt(e) {
    const p = svg.createSVGPoint();
    p.x = e.clientX; p.y = e.clientY;
    return p.matrixTransform(svg.getScreenCTM().inverse());
  }
  function paint(e) {
    const p = pt(e);
    const i = idxOf(p.x);
    let c = codeOf(p.y);
    if (c >= BAND) c = NO_ECHO;
    const from = lastIdx ?? i;
    const lo = Math.min(from, i), hi = Math.max(from, i);
    for (let k = lo; k <= hi; k++) codes[k] = c;          // sweep fills skipped samples
    lastIdx = i;
    draw();
    onChange(codes.slice());
  }
  hit.addEventListener("pointerdown", (e) => {
    dragging = true; lastIdx = null;
    hit.setPointerCapture(e.pointerId);
    paint(e);
  });
  hit.addEventListener("pointermove", (e) => {
    const p = pt(e), i = idxOf(p.x), c = codes[i];
    hover.textContent = `sample ${i} (${i * meta.ms} ms): code ${c}` +
      (c >= NO_ECHO ? " = no echo" : ` = ${(c * meta.cm).toFixed(1)} cm`);
    if (dragging) paint(e);
  });
  const stop = () => { dragging = false; lastIdx = null; };
  hit.addEventListener("pointerup", stop);
  hit.addEventListener("pointercancel", stop);
  hit.addEventListener("pointerleave", () => { if (!dragging) hover.textContent = ""; });

  draw();
  return {
    set(newCodes) { codes = newCodes.map((v) => Math.max(0, Math.min(NO_ECHO, Math.round(v)))); draw(); },
    get() { return codes.slice(); },
  };
}
