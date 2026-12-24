"use strict";
// NEA Mission Control: CesiumJS globe for the flyby and occultation corridors,
// canvas charts for the B-plane and the O-C residuals. All text goes through
// textContent, never innerHTML.

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const $ = (id) => document.getElementById(id);
const state = { view: "trajectory", data: {}, event: null };

async function load(name) {
  const res = await fetch(`data/${name}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`data/${name}: HTTP ${res.status}`);
  return res.json();
}

// ------------------------------------------------------------- side panel
function element(tag, text, attrs = {}) {
  const el = document.createElement(tag);
  if (text !== undefined && text !== null) el.textContent = String(text);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}
function facts(pairs) {
  const dl = element("dl");
  for (const [k, v] of pairs) dl.append(element("dt", k), element("dd", v));
  return dl;
}
function table(head, rows, onClick) {
  const t = element("table");
  const hr = element("tr");
  head.forEach((h) => hr.append(element("th", h)));
  const thead = element("thead");
  thead.append(hr);
  const body = element("tbody");
  rows.forEach((cells, i) => {
    const tr = element("tr");
    cells.forEach((c) => tr.append(element("td", c)));
    if (onClick) {
      tr.dataset.click = "1";
      tr.tabIndex = 0;
      tr.addEventListener("click", () => onClick(i));
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter") onClick(i); });
    }
    body.append(tr);
  });
  t.append(thead, body);
  return t;
}
function side(title, ...children) {
  $("side").replaceChildren(element("h2", title), ...children);
}

// ------------------------------------------------------------------ globe
let viewer = null;
let flyby = null;
let corridors = null;

async function initGlobe() {
  Cesium.Ion.defaultAccessToken = "";
  viewer = new Cesium.Viewer("globe", {
    baseLayer: Cesium.ImageryLayer.fromProviderAsync(Cesium.TileMapServiceImageryProvider.fromUrl(
      Cesium.buildModuleUrl("Assets/Textures/NaturalEarthII"))),
    baseLayerPicker: false, geocoder: false, homeButton: false, sceneModePicker: false,
    navigationHelpButton: false, fullscreenButton: false, infoBox: false, selectionIndicator: false,
  });
  viewer.scene.screenSpaceCameraController.maximumZoomDistance = 2.0e9;
  // Inertial view for the flyby, so the trajectory does not swirl with the Earth.
  viewer.scene.postUpdate.addEventListener((scene, time) => {
    if (state.view !== "trajectory" || scene.mode !== Cesium.SceneMode.SCENE3D) return;
    const m = Cesium.Transforms.computeIcrfToFixedMatrix(time);
    if (!m) return;
    const camera = viewer.camera;
    const offset = Cesium.Cartesian3.clone(camera.position);
    camera.lookAtTransform(Cesium.Matrix4.fromRotationTranslation(m), offset);
  });
  flyby = await Cesium.CzmlDataSource.load("data/flyby.czml");
  await viewer.dataSources.add(flyby);
  viewer.clock.startTime = flyby.clock.startTime;
  viewer.clock.stopTime = flyby.clock.stopTime;
  viewer.clock.currentTime = flyby.clock.currentTime;
  viewer.clock.multiplier = flyby.clock.multiplier;
  viewer.clock.clockRange = Cesium.ClockRange.LOOP_STOP;
  viewer.timeline.zoomTo(flyby.clock.startTime, flyby.clock.stopTime);
  const ring = [];
  for (let a = 0; a <= 360; a += 2) ring.push(a, 0, 35786000);
  flyby.entities.add({ polyline: { positions: Cesium.Cartesian3.fromDegreesArrayHeights(ring), width: 1,
    arcType: Cesium.ArcType.NONE, material: Cesium.Color.fromCssColorString(css("--ink-2")).withAlpha(0.6) } });

  corridors = new Cesium.CustomDataSource("corridors");
  await viewer.dataSources.add(corridors);
  state.data.occultations.events.forEach(addCorridor);
  new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas).setInputAction((click) => {
    if (state.view !== "occultations") return;
    const picked = viewer.scene.pick(click.position);
    const index = picked && picked.id && picked.id.properties && picked.id.properties.event;
    if (index) selectEvent(index.getValue());
  }, Cesium.ScreenSpaceEventType.LEFT_CLICK);
}

function addCorridor(ev, index) {
  const colour = Cesium.Color.fromCssColorString(css("--series-2"));
  const styles = {
    centre: { width: 4, material: colour },
    limit_a: { width: 2, material: colour.withAlpha(0.7) },
    limit_b: { width: 2, material: colour.withAlpha(0.7) },
    sigma_a: { width: 1, material: new Cesium.PolylineDashMaterialProperty({ color: colour.withAlpha(0.7) }) },
    sigma_b: { width: 1, material: new Cesium.PolylineDashMaterialProperty({ color: colour.withAlpha(0.7) }) },
  };
  for (const [name, line] of Object.entries(ev.ground_track || {})) {
    if (!styles[name] || line.length < 2) continue;
    corridors.entities.add({
      properties: { event: index, line: name },
      polyline: { positions: Cesium.Cartesian3.fromDegreesArray(line.flatMap((p) => [p[0], p[1]])),
        clampToGround: false, ...styles[name] },
    });
  }
}

function selectEvent(index) {
  state.event = index;
  const ev = state.data.occultations.events[index];
  corridors.entities.values.forEach((e) => { e.show = e.properties.event.getValue() === index; });
  const centre = ev.ground_track.centre;
  viewer.camera.flyTo({ destination: Cesium.Cartesian3.fromDegrees(
    centre[Math.floor(centre.length / 2)][0], centre[Math.floor(centre.length / 2)][1], 9.0e6), duration: 1.0 });
  renderOccultationSide();
}

function renderOccultationSide() {
  const events = state.data.occultations.events;
  const list = table(["UTC", "G", "best lat, lon"], events.map((e) => [
    e.utc.slice(0, 16).replace("T", " "), e.g_mag.toFixed(1),
    e.best_site ? `${e.best_site.lat_deg.toFixed(0)}°, ${e.best_site.lon_deg.toFixed(0)}°` : "—"]), selectEvent);
  const parts = [element("p", "Click a corridor or a row. Thick line: centre; thin: shadow edges; dashed: 1σ.",
    { class: "muted" })];
  if (state.event !== null) {
    const e = events[state.event];
    list.querySelectorAll("tbody tr")[state.event].classList.add("on");
    parts.push(facts([
      ["Time (UTC)", e.utc.replace("T", " ").slice(0, 22)], ["Star", `Gaia DR4 ${e.star_source_id}`],
      ["Star G", e.g_mag.toFixed(2)], ["Shadow width", `${(e.shadow_width_km * 1000).toFixed(0)} m`],
      ["1σ across track", e.cross_track_sigma_km === null ? "n/a" : `${(e.cross_track_sigma_km * 1000).toFixed(0)} m`],
      ["Longest duration", `${(e.max_duration_s * 1000).toFixed(1)} ms`],
      ["Shadow speed", `${e.shadow_speed_km_s.toFixed(1)} km/s`],
      ["Orbit", e.orbit === "fit" ? "this engine's fit" : "JPL"]]));
  }
  side(`${events.length} predicted ground tracks`, ...parts, list);
}

function renderTrajectorySide() {
  const info = JSON.parse(state.flybyDoc[0].description);
  side("Apophis, April 2029", facts([
    ["Closest approach", info.utc.replace("T", " ").replace("Z", " UTC")],
    ["Distance from geocentre", `${Math.round(info.distance_km).toLocaleString("en")} km`],
    ["Relative speed", `${info.speed_km_s.toFixed(2)} km/s`],
    ["Grey ring", "geostationary altitude"]]),
    element("p", "Drag to rotate, scroll to zoom, use the clock to play the encounter.", { class: "muted" }));
}

// ----------------------------------------------------------------- charts
function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const { width, height } = canvas.getBoundingClientRect();
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, width, height);
  g.font = "12px system-ui, sans-serif";
  return { g, width, height };
}
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.round(v / step) * step || 0);
  return { values: out, step };
}
const fmt = (v, step) => v.toLocaleString("en", { maximumFractionDigits: Math.max(0, -Math.floor(Math.log10(step))) });

function tooltip(event, text) {
  const tip = $("tooltip");
  if (!text) { tip.hidden = true; return; }
  tip.textContent = text;
  tip.hidden = false;
  tip.style.left = `${Math.min(event.clientX + 12, window.innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${event.clientY + 12}px`;
}

// B-plane map: x = zeta, y = xi, equal scales so circles stay circles.
const bp = { cx: 0, cy: 0, kmPerPx: 100, hits: [], margin: { l: 64, r: 16, t: 12, b: 36 } };

function bplaneReset() {
  const k = state.data.keyholes;
  const canvas = $("kh-canvas").getBoundingClientRect();
  const R = k.capture_radius_km;
  const xs = [-R, R, k.nominal.zeta_km + 4000, ...k.keyholes.map((h) => h.zeta_km)];
  const lo = Math.min(...xs) - 3000, hi = Math.max(...xs) + 3000;
  bp.cx = (lo + hi) / 2;
  bp.cy = 0;
  bp.kmPerPx = Math.max((hi - lo) / (canvas.width - 90), (2.6 * R) / (canvas.height - 60));
  drawBplane();
}

function drawBplane() {
  const k = state.data.keyholes;
  const { g, width, height } = fitCanvas($("kh-canvas"));
  const m = bp.margin, w = width - m.l - m.r, h = height - m.t - m.b;
  const X = (z) => m.l + w / 2 + (z - bp.cx) / bp.kmPerPx;
  const Y = (x) => m.t + h / 2 - (x - bp.cy) / bp.kmPerPx;
  const zlo = bp.cx - (w / 2) * bp.kmPerPx, zhi = bp.cx + (w / 2) * bp.kmPerPx;
  const ylo = bp.cy - (h / 2) * bp.kmPerPx, yhi = bp.cy + (h / 2) * bp.kmPerPx;
  const tx = ticks(zlo, zhi, Math.max(3, w / 110)), ty = ticks(ylo, yhi, Math.max(3, h / 60));
  g.strokeStyle = css("--grid");
  g.fillStyle = css("--ink-2");
  g.lineWidth = 1;
  g.textAlign = "center";
  for (const v of tx.values) {
    g.beginPath(); g.moveTo(X(v), m.t); g.lineTo(X(v), m.t + h); g.stroke();
    g.fillText(fmt(v, tx.step), X(v), m.t + h + 14);
  }
  g.textAlign = "right";
  for (const v of ty.values) {
    g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(m.l + w, Y(v)); g.stroke();
    g.fillText(fmt(v, ty.step), m.l - 6, Y(v) + 4);
  }
  g.textAlign = "center";
  g.fillText("ζ (km, along the direction of the timing uncertainty)", m.l + w / 2, height - 6);
  g.save(); g.translate(12, m.t + h / 2); g.rotate(-Math.PI / 2); g.fillText("ξ (km)", 0, 0); g.restore();

  g.save();
  g.beginPath(); g.rect(m.l, m.t, w, h); g.clip();
  g.strokeStyle = css("--ink-2"); g.lineWidth = 2;
  g.beginPath(); g.arc(X(0), Y(0), k.capture_radius_km / bp.kmPerPx, 0, 2 * Math.PI); g.stroke();
  g.beginPath(); g.arc(X(0), Y(0), Math.max(1, 6378 / bp.kmPerPx), 0, 2 * Math.PI); g.fill();
  g.textAlign = "center";
  g.fillText("Earth", X(0), Y(0) - 6378 / bp.kmPerPx - 6);
  bp.hits = [];
  g.fillStyle = css("--series-1");
  for (const [z, x] of k.sample) {
    if (z < zlo || z > zhi) continue;
    g.fillRect(X(z) - 1.5, Y(x) - 1.5, 3, 3);
  }
  const xi = k.nominal.xi_km;
  g.fillStyle = css("--series-2");
  k.keyholes.forEach((hole, i) => {
    const px = Math.max(3, hole.width_m / 1000 / bp.kmPerPx);
    g.fillRect(X(hole.zeta_km) - px / 2, Y(xi) - 16, px, 32);
    bp.hits.push({ x: X(hole.zeta_km), y: Y(xi), text:
      `${hole.return_utc.slice(0, 10)} impact keyhole\nζ ${hole.zeta_km.toFixed(1)} km\nwidth ${hole.width_m.toFixed(0)} m\n` +
      `${hole.sigmas.toFixed(0)} σ from the best orbit` });
    g.fillStyle = css("--ink");
    g.fillText(String(hole.year), X(hole.zeta_km), Y(xi) - 22 - (i % 2) * 13);
    g.fillStyle = css("--series-2");
  });
  g.strokeStyle = css("--ink"); g.lineWidth = 2;
  const nx = X(k.nominal.zeta_km), ny = Y(xi);
  g.beginPath(); g.moveTo(nx - 6, ny); g.lineTo(nx + 6, ny); g.moveTo(nx, ny - 6); g.lineTo(nx, ny + 6); g.stroke();
  g.fillStyle = css("--ink");
  g.fillText("best orbit", nx, ny + 22);
  bp.hits.push({ x: nx, y: ny, text: `best orbit\nζ ${k.nominal.zeta_km.toFixed(1)} km\nξ ${xi.toFixed(1)} km` });
  g.restore();
}

function initBplane() {
  const canvas = $("kh-canvas");
  let drag = null;
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect(), m = bp.margin;
    const dx = e.clientX - rect.left - m.l - (rect.width - m.l - m.r) / 2;
    const dy = e.clientY - rect.top - m.t - (rect.height - m.t - m.b) / 2;
    const next = Math.min(2000, Math.max(0.002, bp.kmPerPx * Math.exp(e.deltaY * 0.0015)));
    bp.cx += dx * (bp.kmPerPx - next);
    bp.cy -= dy * (bp.kmPerPx - next);
    bp.kmPerPx = next;
    drawBplane();
  }, { passive: false });
  canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("pointermove", (e) => {
    if (drag) {
      bp.cx -= (e.clientX - drag[0]) * bp.kmPerPx;
      bp.cy += (e.clientY - drag[1]) * bp.kmPerPx;
      drag = [e.clientX, e.clientY];
      drawBplane();
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const hit = bp.hits.find((h) => Math.abs(h.x - (e.clientX - rect.left)) < 8
      && Math.abs(h.y - (e.clientY - rect.top)) < 20);
    tooltip(e, hit && hit.text);
  });
  canvas.addEventListener("pointerleave", () => tooltip(null, null));
  $("kh-reset").addEventListener("click", bplaneReset);
  for (const hole of state.data.keyholes.keyholes) {
    const b = element("button", `Zoom to ${hole.year}`);
    b.addEventListener("click", () => {
      bp.cx = hole.zeta_km;
      bp.cy = state.data.keyholes.nominal.xi_km;
      bp.kmPerPx = (hole.width_m / 1000) * 8 / canvas.getBoundingClientRect().width;
      drawBplane();
    });
    $("kh-jump").append(b, " ");
  }
}

function renderKeyholeSide() {
  const k = state.data.keyholes;
  side("Impact keyholes", facts([["Virtual asteroids", k.clones.toLocaleString("en")],
    ["Capture radius", `${Math.round(k.capture_radius_km).toLocaleString("en")} km`],
    ["Best-orbit ζ", `${k.nominal.zeta_km.toFixed(1)} km`]]),
    table(["Return", "width", "σ away"], k.keyholes.map((h) => [
      h.return_utc.slice(0, 10), `${h.width_m.toFixed(0)} m`, h.sigmas.toFixed(0)])),
    element("p", "A keyhole thousands of σ from the best orbit is not a realistic threat; it shows where the "
      + "asteroid would have had to pass.", { class: "muted" }));
}

// O-C charts
const oc = { charts: [] };

function drawResiduals() {
  const rows = state.data.residuals.optical_arcsec;
  const t = rows.map((r) => Date.parse(`${r[0]}Z`));
  const t0 = Math.min(...t), t1 = Math.max(...t);
  oc.charts = [["oc-ra", 1], ["oc-dec", 2]].map(([id, column]) => {
    const { g, width, height } = fitCanvas($(id));
    const m = { l: 44, r: 10, t: 6, b: 22 }, w = width - m.l - m.r, h = height - m.t - m.b;
    const lim = 3;
    const X = (ms) => m.l + ((ms - t0) / (t1 - t0)) * w;
    const Y = (v) => m.t + h / 2 - (v / lim) * (h / 2);
    g.lineWidth = 1;
    g.fillStyle = css("--ink-2");
    g.textAlign = "right";
    for (const v of [-3, -2, -1, 0, 1, 2, 3]) {
      g.strokeStyle = css(v === 0 ? "--axis" : "--grid");
      g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(m.l + w, Y(v)); g.stroke();
      g.fillText(String(v), m.l - 6, Y(v) + 4);
    }
    g.textAlign = "center";
    for (let y = new Date(t0).getUTCFullYear() + 1; y <= new Date(t1).getUTCFullYear(); y += 2) {
      g.fillText(String(y), X(Date.UTC(y, 0, 1)), height - 6);
    }
    const points = [];
    let clipped = 0;
    rows.forEach((r, i) => {
      const value = r[column];
      if (Math.abs(value) > lim) { clipped += 1; return; }
      const x = X(t[i]), y = Y(value);
      points.push({ x, y, row: r, value });
      if (r[3]) {
        g.fillStyle = css("--series-1");
        g.globalAlpha = 0.55;
        g.beginPath(); g.arc(x, y, 2, 0, 2 * Math.PI); g.fill();
        g.globalAlpha = 1;
      } else {
        g.fillStyle = css("--ink-2");
        g.fillText("×", x, y + 4);
      }
    });
    return { id, points, clipped };
  });
  const d = state.data.residuals;
  $("oc-summary").textContent = `${rows.length.toLocaleString("en")} optical observations, normalised rms `
    + `${d.normalised_rms.toFixed(3)}; ${oc.charts[0].clipped + oc.charts[1].clipped} values beyond ±3″ not drawn. `
    + `Computed ${d.generated}.`;
}

function initResiduals() {
  for (const id of ["oc-ra", "oc-dec"]) {
    const canvas = $(id);
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left, y = e.clientY - rect.top;
      let best = null, dist = 100;
      for (const p of (oc.charts.find((c) => c.id === id) || { points: [] }).points) {
        const d = (p.x - x) ** 2 + (p.y - y) ** 2;
        if (d < dist) { best = p; dist = d; }
      }
      tooltip(e, best && `${best.row[0].replace("T", " ")} UTC\n${best.value.toFixed(3)}″`
        + (best.row[3] ? "" : "\nrejected"));
    });
    canvas.addEventListener("pointerleave", () => tooltip(null, null));
  }
}

function renderResidualSide() {
  const d = state.data.residuals;
  const bins = new Map();
  for (const r of d.optical_arcsec) {
    if (!r[3]) continue;
    const year = r[0].slice(0, 4);
    const b = bins.get(year) || { n: 0, ra: 0, dec: 0 };
    b.n += 1; b.ra += r[1] ** 2; b.dec += r[2] ** 2;
    bins.set(year, b);
  }
  const rows = [...bins].sort().map(([year, b]) => [year, b.n, Math.sqrt(b.ra / b.n).toFixed(2),
    Math.sqrt(b.dec / b.n).toFixed(2)]);
  side("RMS by year (arcsec)", table(["Year", "n", "α", "δ"], rows),
    element("p", `Radar: ${d.radar.length} measurements in the fit.`, { class: "muted" }));
}

// ------------------------------------------------------------ Solar System
// Orthographic 3D view of the heliocentric orbits (au), drawn on a canvas.
const ss = { yaw: -0.6, pitch: 0.9, scale: 0, index: 0, playing: null, hits: [] };

function drawSolar() {
  const d = state.data.solar;
  const { g, width, height } = fitCanvas($("ss-canvas"));
  if (!ss.scale || ss.width !== width) {      // refit on first draw and when the width changes
    ss.scale = Math.min(width, height) / 3.6;
    ss.width = width;
  }
  const cy = Math.cos(ss.yaw), sy = Math.sin(ss.yaw), cp = Math.cos(ss.pitch), sp = Math.sin(ss.pitch);
  const project = ([x, y, z]) => {
    const u = x * cy - y * sy, v = x * sy + y * cy;
    return [width / 2 + u * ss.scale, height / 2 - (v * sp + z * cp) * ss.scale];
  };
  const line = (points, colour, alpha, lineWidth) => {
    g.strokeStyle = colour; g.globalAlpha = alpha; g.lineWidth = lineWidth;
    g.beginPath();
    points.forEach((p, i) => { const [a, b] = project(p); if (i) g.lineTo(a, b); else g.moveTo(a, b); });
    g.stroke();
    g.globalAlpha = 1;
  };
  line([[0, 0, 0], [1.8, 0, 0]], css("--axis"), 1, 1);
  g.fillStyle = css("--ink-2");
  const [ax, ay] = project([1.8, 0, 0]);
  g.textAlign = "left";
  g.fillText("vernal equinox", Math.min(ax + 4, width - g.measureText("vernal equinox").width - 2), ay);
  ss.hits = [];
  for (const body of d.bodies) {
    const colour = css(body.kind === "planet" ? "--series-1" : "--series-2");
    line(body.orbit, colour, 0.45, 1);
    line(body.track.slice(Math.max(0, ss.index - 20), ss.index + 1), colour, 1, 2.5);
    const at = body.track[ss.index];
    const [x, y] = project(at);
    g.fillStyle = colour;
    g.beginPath(); g.arc(x, y, body.kind === "planet" ? 4.5 : 3.5, 0, 2 * Math.PI); g.fill();
    g.fillStyle = css("--ink");
    g.textAlign = "left";
    g.fillText(body.name, x + 7, y + (body.kind === "planet" ? -6 : 14));
    ss.hits.push({ x, y, text: `${body.name}\n${Math.hypot(...at).toFixed(3)} au from the Sun` });
  }
  g.fillStyle = css("--ink");
  const [sx, syy] = project([0, 0, 0]);
  g.beginPath(); g.arc(sx, syy, 5, 0, 2 * Math.PI); g.fill();
  $("ss-date").textContent = d.dates[ss.index];
  $("ss-time").value = String(ss.index);
}

function separation(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function renderSolarSide() {
  const d = state.data.solar;
  const earth = d.bodies.find((b) => b.name === "Earth").track[ss.index];
  const rows = d.bodies.filter((b) => b.name !== "Earth").map((b) => [b.name,
    Math.hypot(...b.track[ss.index]).toFixed(3), separation(b.track[ss.index], earth).toFixed(3)]);
  side(`Positions on ${d.dates[ss.index]}`, table(["Body", "from Sun", "from Earth"], rows),
    element("p", "Distances in au. Frame: heliocentric ecliptic J2000. Positions are sampled every 4 days, "
      + "so use the 2029 flyby view for the close approach itself.", { class: "muted" }));
}

function solarStep(index) {
  ss.index = index;
  drawSolar();
  renderSolarSide();
}

function solarPlay(on) {
  clearInterval(ss.playing);
  ss.playing = on ? setInterval(() => solarStep((ss.index + 1) % state.data.solar.dates.length), 80) : null;
  $("ss-play").textContent = on ? "Pause" : "Play";
  $("ss-play").setAttribute("aria-pressed", String(on));
}

function initSolar() {
  const canvas = $("ss-canvas");
  const slider = $("ss-time");
  slider.max = String(state.data.solar.dates.length - 1);
  const today = new Date().toISOString().slice(0, 10);
  ss.index = Math.max(0, state.data.solar.dates.findIndex((d) => d >= today));
  slider.addEventListener("input", () => solarStep(Number(slider.value)));
  $("ss-play").addEventListener("click", () => solarPlay(!ss.playing));
  $("ss-top").addEventListener("click", () => { ss.yaw = 0; ss.pitch = Math.PI / 2; ss.scale = 0; drawSolar(); });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    ss.scale = Math.min(20000, Math.max(20, ss.scale * Math.exp(-e.deltaY * 0.0015)));
    drawSolar();
  }, { passive: false });
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("pointermove", (e) => {
    if (drag) {
      ss.yaw += (e.clientX - drag[0]) * 0.008;
      ss.pitch = Math.min(Math.PI / 2, Math.max(0, ss.pitch + (e.clientY - drag[1]) * 0.008));
      drag = [e.clientX, e.clientY];
      drawSolar();
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const hit = ss.hits.find((h) => Math.hypot(h.x - (e.clientX - rect.left), h.y - (e.clientY - rect.top)) < 9);
    tooltip(e, hit && hit.text);
  });
  canvas.addEventListener("pointerleave", () => tooltip(null, null));
}

// ------------------------------------------------------------------- views
function show(view) {
  state.view = view;
  document.querySelectorAll('[role="tab"]').forEach((b) =>
    b.setAttribute("aria-selected", String(b.dataset.view === view)));
  $("globe").hidden = !(view === "trajectory" || view === "occultations");
  $("solar").hidden = view !== "solar";
  if (view !== "solar") solarPlay(false);
  $("keyholes").hidden = view !== "keyholes";
  $("residuals").hidden = view !== "residuals";
  tooltip(null, null);
  if (viewer) {
    flyby.show = view === "trajectory";
    for (const widget of [viewer.animation, viewer.timeline]) {
      widget.container.style.visibility = view === "trajectory" ? "visible" : "hidden";
    }
    corridors.show = view === "occultations";
    if (view === "solar") { viewer.camera.lookAtTransform(Cesium.Matrix4.IDENTITY); }
    if (view === "trajectory") {
      viewer.camera.setView({ destination: Cesium.Cartesian3.fromDegrees(20, 45, 2.6e8) });
    } else {
      viewer.camera.lookAtTransform(Cesium.Matrix4.IDENTITY);
      if (view === "occultations" && state.event === null && state.data.occultations.events.length) selectEvent(0);
    }
  }
  if (view === "trajectory") renderTrajectorySide();
  if (view === "solar") solarStep(ss.index);
  if (view === "keyholes") { renderKeyholeSide(); bplaneReset(); }
  if (view === "occultations") renderOccultationSide();
  if (view === "residuals") { renderResidualSide(); drawResiduals(); }
}

async function poll() {
  try {
    const next = await load("residuals.json");
    if (next.generated !== state.data.residuals.generated) {
      state.data.residuals = next;
      if (state.view === "residuals") { renderResidualSide(); drawResiduals(); }
      $("status").textContent = `residuals updated ${next.generated}`;
    }
  } catch (err) {
    $("status").textContent = `update failed: ${err.message}`;
  }
}

async function main() {
  try {
    const [k, o, r, c, s] = await Promise.all([load("keyholes.json"), load("occultations.json"),
      load("residuals.json"), load("flyby.czml"), load("solar_system.json")]);
    state.data = { keyholes: k, occultations: o, residuals: r, solar: s };
    state.flybyDoc = c;
  } catch (err) {
    $("status").textContent = `could not load data (run build_data.py): ${err.message}`;
    return;
  }
  initSolar();
  initBplane();
  initResiduals();
  document.querySelectorAll('[role="tab"]').forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));
  window.addEventListener("resize", () => {
    if (state.view === "solar") drawSolar();
    if (state.view === "keyholes") drawBplane();
    if (state.view === "residuals") drawResiduals();
  });
  renderTrajectorySide();
  try {
    if (!window.Cesium) throw new Error("CesiumJS did not load");
    await initGlobe();
    show(state.view);
    $("status").textContent = `data built ${state.data.keyholes.generated}`;
  } catch (err) {
    viewer = null;
    $("status").textContent = `3D view unavailable (${err.message}); the charts still work`;
  }
  setInterval(poll, 60000);
}

main();
