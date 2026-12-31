"use strict";
// Shared by the result viewer and the local web page: the 3D view and the panels beside it.
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const canvas = $("view"), ctx = canvas.getContext("2d");
const HOME = [-0.9, 0.45];
let run = null, hidden = new Set(), yaw = HOME[0], tilt = HOME[1], zoom = 1, hover = null, project = null;

// ---- 3D view: a turntable camera without perspective, so equal lengths stay equal --------------
const sub = (a, b) => a.map((v, i) => v - b[i]);
const mix = (a, b, t) => a.map((v, i) => v + t * (b[i] - v));
const dist = (a, b) => Math.hypot(...sub(a, b));

function camera(width, height) {
  const { min, max } = run.bounds, mid = mix(min, max, 0.5);
  const scale = zoom * Math.min(width, height) / (dist(min, max) || 1) * 0.92;
  const [cy, sy, ct, st] = [Math.cos(yaw), Math.sin(yaw), Math.cos(tilt), Math.sin(tilt)];
  const eye = [cy * ct, sy * ct, st]; // from the scene towards the viewer
  const at = (p) => {
    const [x, y, z] = sub(p, mid);
    return [width / 2 + scale * (-sy * x + cy * y), height / 2 - scale * (-cy * st * x - sy * st * y + ct * z)];
  };
  return { at, eye };
}

// Whether something solid lies between point p and the viewer.
function covered(p, eye) {
  return run.obstacles.some(({ min, max }) => {
    let near = 1e-6, far = Infinity;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(eye[i]) < 1e-9) { if (p[i] <= min[i] || p[i] >= max[i]) return false; continue; }
      const a = (min[i] - p[i]) / eye[i], b = (max[i] - p[i]) / eye[i];
      near = Math.max(near, Math.min(a, b)); far = Math.min(far, Math.max(a, b));
    }
    return far - near > 1e-6;
  });
}

function line(points, color, width, dash = []) {
  ctx.beginPath(); points.forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](...project.at(p)));
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.stroke(); ctx.setLineDash([]);
}
function text(s, [x, y], color, align = "center", bold = false) {
  ctx.font = `${bold ? "600 13px" : "12px"} system-ui, "Segoe UI", sans-serif`; ctx.textAlign = align; ctx.textBaseline = "middle";
  ctx.lineWidth = 4; ctx.lineJoin = "round"; ctx.strokeStyle = css("--surface"); ctx.strokeText(s, x, y);
  ctx.fillStyle = color; ctx.fillText(s, x, y);
}
function steps(lo, hi) {
  const span = hi - lo || 1, raw = span / 5, unit = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((k) => k * unit).find((s) => s >= raw), out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

function drawFrame() {
  const { min: [x0, y0, z0], max: [x1, y1, z1] } = run.bounds, { eye, at } = project, grid = css("--grid"), axis = css("--axis"), ink = css("--ink2");
  for (const x of steps(x0, x1)) line([[x, y0, z0], [x, y1, z0]], grid, 1);
  for (const y of steps(y0, y1)) line([[x0, y, z0], [x1, y, z0]], grid, 1);
  for (const [x, y] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) line([[x, y, z0], [x, y, z1]], grid, 1);
  for (const z of [z0, z1]) line([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [x0, y0, z]], z === z0 ? axis : grid, 1);

  // Tick labels go beside the floor edges nearest the viewer, pushed straight away from the floor.
  const nx = eye[0] > 0 ? x1 : x0, ny = eye[1] > 0 ? y1 : y0;
  const label = (s, p, out, gap = 16, bold = false) => {
    const q = at(p), o = at(p.map((v, i) => v + out[i])), d = Math.hypot(o[0] - q[0], o[1] - q[1]);
    const [ux, uy] = Math.abs(eye[2]) < 0.05 || d < 1e-6 ? [0, 1] : [(o[0] - q[0]) / d, (o[1] - q[1]) / d];
    text(s, [q[0] + ux * gap, q[1] + uy * gap], ink, "center", bold);
  };
  const seen = (i) => Math.abs(eye[i]) < 0.98, outX = [Math.sign(nx - x0) * 2 - 1, 0, 0], outY = [0, Math.sign(ny - y0) * 2 - 1, 0];
  if (seen(0)) { for (const x of steps(x0, x1)) label(x, [x, ny, z0], outY); label("X (m)", [(x0 + x1) / 2, ny, z0], outY, 40, true); }
  if (seen(1)) { for (const y of steps(y0, y1)) label(y, [nx, y, z0], outX); label("Y (m)", [nx, (y0 + y1) / 2, z0], outX, 40, true); }
  if (seen(2)) {
    const corner = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]].sort((a, b) => at([...a, z0])[0] - at([...b, z0])[0])[0];
    for (const z of steps(z0, z1).filter((v) => v > z0 || Math.abs(eye[2]) < 0.05)) { const q = at([...corner, z]); text(z, [q[0] - 14, q[1]], ink); }
    const q = at([...corner, z1]); text("Z (m)", [q[0] - 6, q[1] - 18], ink, "center", true);
  }
  const cap = run.result.constraints_applied.max_altitude;
  if (cap >= z0 && cap < z1) {
    line([[x0, y0, cap], [x1, y0, cap], [x1, y1, cap], [x0, y1, cap], [x0, y0, cap]], ink, 1, [5, 5]);
    if (seen(2)) { const r = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]].sort((a, b) => at([...b, cap])[0] - at([...a, cap])[0])[0], q = at([...r, cap]); text(`limit ${cap} m`, [q[0] - 4, q[1] - 10], ink, "right"); }
  }
}

function drawBoxes() {
  const { eye, at } = project, depth = (o) => mix(o.min, o.max, 0.5).reduce((s, v, i) => s + v * eye[i], 0);
  for (const o of [...run.obstacles].sort((a, b) => depth(a) - depth(b))) {
    for (let i = 0; i < 3; i++) {
      if (Math.abs(eye[i]) < 1e-6) continue;
      const [j, k] = [0, 1, 2].filter((n) => n !== i), side = eye[i] > 0 ? o.max : o.min;
      const corners = [[o.min, o.min], [o.max, o.min], [o.max, o.max], [o.min, o.max]].map(([a, b]) => { const p = []; p[i] = side[i]; p[j] = a[j]; p[k] = b[k]; return p; });
      ctx.beginPath(); corners.forEach((p, n) => ctx[n ? "lineTo" : "moveTo"](...at(p))); ctx.closePath();
      ctx.fillStyle = css("--box"); ctx.globalAlpha = [0.42, 0.32, 0.22][i]; ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = css("--box"); ctx.lineWidth = 1; ctx.stroke();
    }
    if (run.obstacles.length <= 12) text(o.id, at(mix(o.min, o.max, 0.5)), css("--ink"));
  }
}

// Parts of a route behind an obstacle are drawn faint, so the picture shows what passes in front.
function drawRoute(points, color, width) {
  for (let i = 1; i < points.length; i++) {
    const n = Math.max(1, Math.ceil(dist(points[i - 1], points[i]) / dist(run.bounds.min, run.bounds.max) * 150));
    let from = points[i - 1], state = null;
    const flush = (to) => { ctx.globalAlpha = state ? 0.35 : 1; line([from, to], color, width); ctx.globalAlpha = 1; };
    for (let s = 0; s < n; s++) {
      const now = covered(mix(points[i - 1], points[i], (s + 0.5) / n), project.eye), p = mix(points[i - 1], points[i], s / n);
      if (state !== null && now !== state) { flush(p); from = p; }
      state = now;
    }
    flush(points[i]);
  }
  for (const p of points.slice(1, -1)) dot(p, color, 4);
}
function dot(p, color, r) {
  ctx.beginPath(); ctx.arc(...project.at(p), r, 0, 7); ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = css("--surface"); ctx.stroke();
}
const colorOf = (route) => `--r${route.rank}`;
const shown = () => run.result.routes.filter((r) => !hidden.has(r.id));

// The point halfway along a route, or further along when another label is already there.
function pointAt(points, share) {
  const total = points.slice(1).reduce((s, p, i) => s + dist(points[i], p), 0); let left = total * share;
  for (let i = 1; i < points.length; i++) { const d = dist(points[i - 1], points[i]); if (left <= d && d > 0) return mix(points[i - 1], points[i], left / d); left -= d; }
  return points[points.length - 1];
}

function draw() {
  const ratio = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio; canvas.height = h * ratio; ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, w, h);
  if (!run?.bounds) return;
  project = camera(w, h); ctx.lineCap = "round";
  drawFrame(); drawBoxes();
  if ($("rej").checked) for (const r of run.result.rejected_routes ?? []) line(r.waypoints, css("--bad"), 1.5, [6, 5]);
  for (const r of shown().reverse()) drawRoute(r.waypoints, css(colorOf(r)), r.rank === 1 ? 4 : 2.5);
  const { start, goal } = run.result.constraints_applied, used = [project.at(start), project.at(goal)];
  dot(start, css("--ink"), 6); dot(goal, css("--ink"), 6);
  text("start", [used[0][0], used[0][1] + 18], css("--ink"), "center", true);
  text("goal", [used[1][0], used[1][1] + 18], css("--ink"), "center", true);
  for (const r of shown()) {
    const spots = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8].map((s) => { const [x, y] = project.at(pointAt(r.waypoints, s)); return [x, y - 14]; });
    const spot = spots.find((s) => used.every((u) => Math.hypot(u[0] - s[0], u[1] - s[1]) > 28)) ?? spots[0];
    used.push(spot); text(r.id, spot, css("--ink"), "center", true);
  }
  if (hover) dot(hover.point, css(colorOf(hover.route)), 6);
}

// ---- turning, zooming and hovering -----------------------------------------------------------
let drag = null;
const turn = (dx, dy) => { yaw -= dx; tilt = Math.min(Math.PI / 2, Math.max(-0.2, tilt + dy)); hover = null; $("tip").hidden = true; draw(); };
canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup", () => { drag = null; });
canvas.addEventListener("pointercancel", () => { drag = null; });
canvas.addEventListener("pointerleave", () => { if (hover) { hover = null; $("tip").hidden = true; draw(); } });
canvas.addEventListener("pointermove", (e) => {
  if (drag) { turn((e.clientX - drag[0]) * 0.008, (e.clientY - drag[1]) * 0.008); drag = [e.clientX, e.clientY]; return; }
  if (!project || !run?.bounds) return;
  const box = canvas.getBoundingClientRect(), mouse = [e.clientX - box.left, e.clientY - box.top];
  let best = null, nearest = 14;
  for (const route of shown()) for (let s = 0; s <= 200; s++) {
    const point = pointAt(route.waypoints, s / 200), q = project.at(point), d = Math.hypot(q[0] - mouse[0], q[1] - mouse[1]);
    if (d < nearest) { nearest = d; best = { route, point, share: s / 200 }; }
  }
  if (!best && !hover) return;
  hover = best; const tip = $("tip"); tip.hidden = !best;
  if (best) {
    tip.textContent = `${best.route.id}: ${(best.share * best.route.length_m).toFixed(2)} m from start, at (${best.point.map((v) => v.toFixed(2)).join(", ")})`;
    tip.style.left = `${Math.max(4, Math.min(mouse[0] + 14, canvas.clientWidth - tip.offsetWidth - 4))}px`; tip.style.top = `${Math.max(4, mouse[1] - 40)}px`;
  }
  draw();
});
canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoom = Math.min(6, Math.max(0.4, zoom * Math.exp(-e.deltaY * 0.001))); draw(); }, { passive: false });
canvas.addEventListener("keydown", (e) => {
  const move = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
  if (move) { e.preventDefault(); turn(...move); }
  if (e.key === "+" || e.key === "-") { zoom = Math.min(6, Math.max(0.4, zoom * (e.key === "+" ? 1.15 : 1 / 1.15))); draw(); }
});
for (const b of document.querySelectorAll("[data-turn]")) b.onclick = () => { [yaw, tilt] = b.dataset.turn.split(",").map(Number); zoom = 1; draw(); };
$("rej").onchange = draw;
new ResizeObserver(draw).observe(canvas);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);

// ---- the panels ------------------------------------------------------------------------------
const STATUS = {
  ok: ["good", "✓ Three routes found"], partial: ["info", "◐ Fewer than three routes found"], infeasible: ["bad", "✕ Proven impossible"],
  not_found: ["bad", "✕ No route found"], error: ["bad", "✕ Error"],
};
// The result in one or two plain sentences. All numbers are the computed ones.
function answer({ result: r, obstacles }) {
  if (r.status === "error") return `The run did not finish: ${r.error.message}`;
  if (r.status === "infeasible") return "No safe route exists here, and the program can prove it.";
  if (r.status === "not_found") return "No safe route was found, but that does not prove there is none.";
  const best = r.routes[0], others = r.routes.length - 1;
  const why = r.preference === "clearance" ? "stays farthest from the obstacles" : "is the shortest";
  return `Take route ${best.id}: it ${others ? `${why} of the ${r.routes.length} routes found` : "is the only one found"}. It is ${best.length_m} m long`
    + (obstacles.length ? ` and its closest distance to an obstacle is ${best.min_clearance_m} m.` : ".");
}
function showSteps(list) {
  $("steps").replaceChildren(...list.map((s) => {
    const li = el("li"); li.append(el("span", { good: "✓", bad: "✕", info: "•" }[s.kind], s.kind), el("span", s.text)); return li;
  }));
}
// The scene and its settings only.
function preview(next) {
  run = next; hidden = new Set(); hover = null; $("tip").hidden = true;
  const r = run.result, c = r.constraints_applied;
  $("rulecard").hidden = !c;
  $("rules").replaceChildren(...(c ? [
    ["Prefer", r.preference === "clearance" ? "greatest clearance" : "shortest route"], ["Start, goal", `(${c.start.join(", ")}) to (${c.goal.join(", ")})`],
    ["Altitude limit", `${c.max_altitude} m`], ["Distance limit", `${c.max_distance} m`], ["Clearance", `at least ${c.clearance} m`],
    ["Obstacles", c.obstacle_ids.join(", ") || "none"], ...(r.status ? [["Attempts", `${r.attempts} of ${r.max_attempts}`]] : []),
  ] : []).flatMap(([k, v]) => [el("dt", k), el("dd", v)]));
  $("rejbox").hidden = !(r.rejected_routes ?? []).length; $("rej").checked = false; $("empty").hidden = Boolean(run.bounds);
  draw();
}
function show(next) {
  preview(next);
  const r = run.result, agent = r.agent;
  $("status").className = STATUS[r.status][0]; $("status").textContent = STATUS[r.status][1];
  $("answer").textContent = answer(run);
  $("request").textContent = `“${r.request}”`; $("why").textContent = r.explanation;
  $("mode-used").textContent = !agent ? "" : agent.run_mode === "live_llm" ? `Tools chosen by a real AI model: ${agent.model}` : "Tools chosen by the offline stand-in, not a real AI model";

  $("routecard").hidden = !r.routes.length;
  $("routes").replaceChildren(...r.routes.map((route) => {
    const tr = el("tr"), td = el("td"), label = el("label"), box = el("input"), key = el("span", null, "key");
    box.type = "checkbox"; box.checked = true; key.style.background = `var(${colorOf(route)})`;
    box.onchange = () => { hidden[box.checked ? "delete" : "add"](route.id); hover = null; draw(); };
    label.append(box, " ", key, route.id + (route.id === r.recommended_route_id ? " (recommended)" : "")); td.append(label);
    tr.append(td, el("td", route.length_m.toFixed(3), "num"), el("td", run.obstacles.length ? route.min_clearance_m.toFixed(3) : "no obstacles", "num"));
    return tr;
  }));

  showSteps(run.steps.length ? run.steps : [{ kind: "info", text: "No log was found for this run." }]);
  canvas.setAttribute("aria-label", `3D view of scene ${r.scene_id}. ${r.explanation}`);
}
