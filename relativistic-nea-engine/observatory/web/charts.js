// Small SVG charts: one y axis, recessive grid, a hover readout on every plot.
const NS = "http://www.w3.org/2000/svg";
export const SERIES = { blue: "#338ced", orange: "#e76624", aqua: "#00a888" };

function el(name, attrs = {}, text) {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}

function ticks(lo, hi, count = 4) {
  const span = hi - lo || 1;
  const step = [1, 2, 5, 10].map(m => m * 10 ** Math.floor(Math.log10(span / count))).find(s => span / s <= count + 1);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}

const short = v => Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-2) ? v.toExponential(0) : +v.toPrecision(4) + "";

function hover(box, svg, width, find) {
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  const cross = el("circle", { r: 4, fill: "none", stroke: "#e9edf7", "stroke-width": 1.5, visibility: "hidden" });
  svg.append(cross);
  box.append(tip);
  svg.addEventListener("pointermove", e => {
    const r = svg.getBoundingClientRect(), k = width / r.width;
    const hit = find((e.clientX - r.left) * k, (e.clientY - r.top) * k);
    tip.hidden = !hit;
    cross.setAttribute("visibility", hit ? "visible" : "hidden");
    if (!hit) return;
    cross.setAttribute("cx", hit.x);
    cross.setAttribute("cy", hit.y);
    tip.textContent = hit.text;
    tip.style.left = `${Math.min(hit.x / k + 8, r.width - tip.offsetWidth - 2)}px`;
    tip.style.top = `${Math.max(hit.y / k - 28, 0)}px`;
  });
  svg.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
}

function legend(box, items) {
  const l = document.createElement("div");
  l.className = "legend";
  for (const [name, colour] of items) {
    const s = document.createElement("span"), dot = document.createElement("i");
    dot.style.background = colour;
    s.append(dot, name);
    l.append(s);
  }
  box.append(l);
}

// series: [{name, color, x: [], y: [], points?: bool}]
export function chart(parent, { series, xFmt = short, yFmt = short, yLabel = "", logY = false, bands = [], zero = false, height = 170 }) {
  const W = 360, H = height, L = 46, R = 8, T = 16, B = 22;
  const box = document.createElement("div");
  box.className = "chart";
  parent.append(box);
  if (series.length > 1) legend(box, series.map(s => [s.name, s.color]));
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": yLabel });
  box.append(svg);
  const ty = v => logY ? Math.log10(Math.max(v, 1e-6)) : v;
  const xs = series.flatMap(s => s.x), ys = series.flatMap(s => s.y.filter(Number.isFinite).map(ty));
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (zero) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
  if (x1 === x0) x1 = x0 + 1;
  const pad = (y1 - y0) * 0.06 || 1;
  y0 -= pad; y1 += pad;
  const X = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y = v => T + (y1 - v) / (y1 - y0) * (H - T - B);
  for (const b of bands) svg.append(el("rect", { x: X(b.from), y: T, width: Math.max(X(b.to) - X(b.from), 0), height: H - T - B, fill: b.fill }));
  for (const v of ticks(y0, y1)) {
    svg.append(el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "#273050", "stroke-width": 1 }));
    svg.append(el("text", { x: L - 5, y: Y(v) + 3.5, "text-anchor": "end" }, logY ? short(10 ** v) : yFmt(v)));
  }
  const xt = ticks(x0, x1, 3);
  for (const v of xt) svg.append(el("text", { x: X(v), y: H - 6, "text-anchor": "middle" }, xFmt(v)));
  svg.append(el("text", { x: 0, y: 9 }, yLabel));
  const marks = [];
  for (const s of series) {
    let d = "", pen = false;
    s.x.forEach((x, i) => {
      if (!Number.isFinite(s.y[i])) { pen = false; return; }
      const px = X(x), py = Y(ty(s.y[i]));
      marks.push({ x: px, y: py, text: `${series.length > 1 ? s.name + ": " : ""}${xFmt(x)} · ${yFmt(s.y[i])}` });
      if (s.points) svg.append(s.shape ? s.shape(px, py, s.color) : el("circle", { cx: px, cy: py, r: 1.6, fill: s.color, "fill-opacity": 0.75 }));
      else d += `${pen ? "L" : "M"}${px.toFixed(1)} ${py.toFixed(1)}`;
      pen = true;
    });
    if (d) svg.append(el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }));
  }
  const line = series.length === 1 && !series[0].points;
  hover(box, svg, W, (mx, my) => {
    let best = null, score = line ? Infinity : 144;
    for (const m of marks) {
      const s = line ? Math.abs(m.x - mx) : (m.x - mx) ** 2 + (m.y - my) ** 2;
      if (s < score) { score = s; best = m; }
    }
    return best;
  });
  return box;
}

export const cross = (x, y, colour) => el("path", { d: `M${x - 2.6} ${y - 2.6}L${x + 2.6} ${y + 2.6}M${x + 2.6} ${y - 2.6}L${x - 2.6} ${y + 2.6}`, stroke: colour, "stroke-width": 1.3, fill: "none" });
export const square = (x, y, colour) => el("rect", { x: x - 2.4, y: y - 2.4, width: 4.8, height: 4.8, fill: colour });
export const diamond = (x, y, colour) => el("path", { d: `M${x} ${y - 3.4}L${x + 3.4} ${y}L${x} ${y + 3.4}L${x - 3.4} ${y}Z`, fill: colour });

// The sky dome over the observer: centre is straight up, the rim is the horizon.
export function skyDome(parent, series, label) {
  const W = 260, C = W / 2, Rr = 108;
  const box = document.createElement("div");
  box.className = "chart";
  box.style.maxWidth = "280px";
  box.style.margin = "0 auto";
  parent.append(box);
  const svg = el("svg", { viewBox: `0 0 ${W} ${W}`, role: "img", "aria-label": label });
  box.append(svg);
  for (const alt of [0, 30, 60]) svg.append(el("circle", { cx: C, cy: C, r: Rr * (90 - alt) / 90, fill: alt === 0 ? "#0b1022" : "none", stroke: "#2a3350" }));
  // seen from below, looking up: east is on the left
  for (const [t, x, y] of [["N", C, C - Rr - 5], ["S", C, C + Rr + 13], ["E", C - Rr - 9, C + 4], ["W", C + Rr + 9, C + 4]]) {
    svg.append(el("text", { x, y, "text-anchor": "middle" }, t));
  }
  const at = p => {
    const r = Rr * (90 - p.el) / 90, a = p.az * Math.PI / 180;
    return [C - r * Math.sin(a), C - r * Math.cos(a)];
  };
  const marks = [];
  let d = "", pen = false;
  series.forEach((p, i) => {
    if (p.el < 0) { pen = false; return; }
    const [x, y] = at(p);
    d += `${pen ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`;
    pen = true;
    marks.push({ x, y, text: `${p.utc.slice(11, 16)} UTC · ${p.el.toFixed(0)}° up` });
    if (i % 18 === 0) {
      svg.append(el("circle", { cx: x, cy: y, r: 1.8, fill: "#a3adc4" }));
      svg.append(el("text", { x: x + 4, y: y - 3 }, p.utc.slice(11, 13) + "h"));
    }
  });
  if (d) svg.append(el("path", { d, fill: "none", stroke: SERIES.blue, "stroke-width": 2 }));
  if (series[0].el >= 0) {
    const [x, y] = at(series[0]);
    svg.append(el("circle", { cx: x, cy: y, r: 5, fill: SERIES.orange, stroke: "#05070d", "stroke-width": 2 }));
  } else {
    svg.append(el("text", { x: C, y: C, "text-anchor": "middle" }, "below the horizon now"));
  }
  hover(box, svg, W, (mx, my) => {
    let best = null, score = 120;
    for (const m of marks) {
      const s = (m.x - mx) ** 2 + (m.y - my) ** 2;
      if (s < score) { score = s; best = m; }
    }
    return best;
  });
}
