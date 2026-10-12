// =============================================================================
// dashboard/js/api.js - talking to python/dashboard_server.py
//   api(path[, body])  GET (no body) or POST JSON; throws Error{message, detail}
//   toast(msg, detail) error/info pop-up (bottom right), details collapsible
//   stopwatch(el)      live "3.2 s" counter while a simulation runs; returns stop()
// =============================================================================

export async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  let res;
  try {
    res = await fetch(path, opt);
  } catch (e) {
    throw Object.assign(new Error("dashboard server not reachable - is python/dashboard_server.py still running?"),
      { detail: String(e) });
  }
  let data;
  try {
    data = await res.json();
  } catch {
    data = { ok: false, error: `HTTP ${res.status}` };
  }
  if (!res.ok || data.ok === false) {
    throw Object.assign(new Error(data.error || `HTTP ${res.status}`), { detail: data.detail || "" });
  }
  return data;
}

export function toast(msg, detail = "", kind = "error") {
  const box = document.getElementById("toasts");
  const t = document.createElement("div");
  t.className = `toast ${kind}`;
  const head = document.createElement("div");
  head.textContent = (kind === "error" ? "⚠ " : "") + msg;
  t.appendChild(head);
  if (detail) {
    const d = document.createElement("details");
    const s = document.createElement("summary");
    s.textContent = "details";
    const pre = document.createElement("pre");
    pre.textContent = detail;
    d.append(s, pre);
    t.appendChild(d);
  }
  t.addEventListener("click", (e) => { if (e.target.tagName !== "SUMMARY") t.remove(); });
  box.appendChild(t);
  setTimeout(() => t.remove(), kind === "error" ? 15000 : 5000);
}

export function stopwatch(el) {
  const t0 = performance.now();
  el.textContent = "0.0 s";
  const id = setInterval(() => { el.textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`; }, 100);
  return () => {
    clearInterval(id);
    const secs = (performance.now() - t0) / 1000;
    el.textContent = `done in ${secs.toFixed(1)} s`;
    return secs;
  };
}
