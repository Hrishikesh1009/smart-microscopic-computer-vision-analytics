import { View } from "./scene.js";
import { chart, skyDome, cross, square, diamond, SERIES } from "./charts.js";
import { source } from "./source.js";

const $ = s => document.querySelector(s);
const h = (tag, props = {}, ...children) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v === true ? "" : v);
  }
  n.append(...children.flat().filter(c => c !== null && c !== undefined && c !== false));
  return n;
};

const J2000_UNIX = 10957.5 * 86400;            // 2000-01-01 12:00 in Unix seconds
const TDB_MINUS_UTC = 69.184;
const tFromUnix = u => (u + TDB_MINUS_UTC - J2000_UNIX) / 86400;
const unixFromT = t => t * 86400 + J2000_UNIX - TDB_MINUS_UTC;
// a saved snapshot covers a shorter span and starts on the day it was made
const [T_MIN, T_MAX] = source.range || [tFromUnix(Date.UTC(1990, 1, 1) / 1000), tFromUnix(Date.UTC(2099, 11, 1) / 1000)];
const today = () => source.start ?? tFromUnix(Date.now() / 1000);

const state = { t: today(), playing: false, direction: 1, rate: 86400, live: !source.snapshot,
  id: null, tab: "analyse", info: null, cache: new Map(), pinned: new Map(), solarCentre: null, pathTimes: new Map(),
  pathLoaded: new Map(), site: null, token: 0 };

const view = new View($("#view"), $("#labels"), id => select(id));

function status(text) { $("#status").textContent = text || ""; }

async function get(path, params) {
  return source.get(path, params);
}

// ------------------------------------------------------------------ freshness
function ago(unix) {
  const s = Math.max(0, Date.now() / 1000 - unix);
  return s < 90 ? "just now" : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 129600 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} days ago`;
}

function freshness(d) {
  if (source.snapshot || !d.as_of) return "";
  return h("p", { class: d.old_copy ? "note warn" : "note" }, d.old_copy
    ? `A data service could not be reached, so some of this is from a copy downloaded ${ago(d.as_of)}.`
    : `Source data downloaded ${ago(d.as_of)}.`);
}

// what NASA's antennas are receiving from and sending to, as they report it
const contact = () => source.snapshot ? Promise.resolve(null) : get("contact").catch(e => ({ error: e.message }));
const linkWay = l => l.receiving && l.sending ? "both ways" : l.receiving ? "receiving" : "sending";
const rate = v => !v ? "—" : v >= 1e6 ? `${(v / 1e6).toFixed(1)} Mb/s` : v >= 1e3 ? `${(v / 1e3).toFixed(1)} kb/s` : `${Math.round(v)} b/s`;

function contactSection(c, id) {
  if (!c) return "";
  const title = h("h2", {}, id ? "Radio contact right now" : "Spacecraft talking to Earth right now");
  if (c.error) return h("section", {}, title, h("p", { class: "note warn" }, `NASA's antenna feed is not available: ${c.error}`));
  const links = id ? c.links.filter(l => l.id === id) : c.links;
  const stalled = c.time && Date.now() / 1000 - c.time > 300;
  return h("section", {}, title,
    links.length ? table(id ? ["Antenna", "Link", "Data rate"] : ["Spacecraft", "Antenna", "Link", "Data rate"],
      links.map(l => [...(id ? [] : [{ id: l.id, text: l.name }]), `${l.site} ${l.dish}`, linkWay(l), rate(l.rate_bps)]))
      : h("p", { class: "note" }, id ? "No NASA Deep Space Network antenna is in contact with it just now." : "No antenna reports a spacecraft signal just now."),
    h("p", { class: stalled ? "note warn" : "note" }, stalled ? `NASA's feed has not updated since ${ago(c.time)}.`
      : `Reported by the antennas of NASA's Deep Space Network${c.time ? `, ${ago(c.time)}` : ""}.`));
}

// ------------------------------------------------------------------- loading
async function loadSolar(t) {
  state.solarCentre = t;
  try {
    const data = await get("solar", { t: t.toFixed(2) });
    view.setSolar(data);
    if (data.centre !== undefined) state.solarCentre = data.centre;
  } catch (e) {
    status(`Planet positions: ${e.message}`);
  }
}

async function loadPath(id, info, t) {
  view.pending++;
  let path;
  try {
    path = await get("path", { id, t: t.toFixed(3) });
  } finally {
    view.pending--;
  }
  state.pathTimes.set(id, t);
  state.pathLoaded.set(id, Date.now());
  view.setPath(id, path, info);
  return path;
}

function moonsOf(id) {
  const bodies = view.constants.bodies;
  const parent = bodies[id]?.parent || (id.startsWith("planet:") ? id : null);
  return Object.entries(bodies).filter(([, b]) => b.parent === parent).map(([k]) => k);
}

function loadMoons(id) {
  for (const moon of moonsOf(id)) {
    if (view.extra.has(moon)) continue;
    state.pathTimes.set(moon, state.t);
    loadPath(moon, view.constants.bodies[moon], state.t).catch(() => state.pathTimes.delete(moon));
  }
}

let refreshing = null;
function refreshStale() {
  if (!view.constants) return Promise.resolve();
  if (!refreshing) refreshing = (async () => {
    let at;
    do { at = state.t; await reload(); }            // again if the date was changed meanwhile
    while (!state.playing && !state.live && state.t !== at);
  })().finally(() => { refreshing = null; });
  return refreshing;
}

let solarLoading = null;
function freshSolar() {
  if (!solarLoading && Math.abs(state.t - state.solarCentre) > 180) {
    view.pending++;
    solarLoading = loadSolar(state.t).finally(() => { view.pending--; solarLoading = null; });
  }
  return solarLoading || Promise.resolve();
}

async function reload() {
  await freshSolar();
  const stale = [];
  for (const [id, e] of view.extra) {
    const period = e.path.period_d || 0;
    const around = e.path.center !== "planet:10";
    // while time is running, a moon may repeat its last orbit for a while; when
    // stopped on a date, fetch that date's trajectory
    const limit = !around ? 180 : state.playing ? Math.max(period * 3, 60) : period * 2;
    const covered = e.path.fine.t.length && state.t >= e.path.fine.t[0] && state.t <= e.path.fine.t.at(-1);
    if (!covered && Math.abs(state.t - state.pathTimes.get(id)) > limit) stale.push([id, e]);
  }
  const renew = ([id, e]) => loadPath(id, e.info, state.t).catch(() => state.pathTimes.set(id, state.t));
  const mine = stale.find(([id]) => id === state.id);
  if (mine) await renew(mine);                       // the selected body first
  await Promise.all(stale.filter(x => x !== mine).map(renew));
}

// ----------------------------------------------------------------- selection
function setMode(mode) {
  view.mode = mode;
  for (const b of $("#views").children) {
    b.setAttribute("aria-pressed", String(b.dataset.view === mode));
    if (b.dataset.view === "system") b.hidden = !view.system;
  }
}

function addChip(id, name) {
  if (state.pinned.has(id) || view.constants.bodies[id] || !/^(sb|sc|moon):/.test(id)) return;
  const chip = h("button", { class: "pinned", title: "Click to view; × removes it from the scene", onclick: e => {
    if (e.target.dataset.x) {
      state.pinned.delete(id); view.remove(id); chip.remove();
      if (state.id === id) overview();
    } else select(id);
  } }, name.replace(/\s*\(.*\)$/, ""), " ", h("span", { "data-x": "1", "aria-label": `remove ${name}` }, "×"));
  state.pinned.set(id, chip);
  $("#chips").append(chip);
}

async function describe(id) {
  const key = `${id}|${Math.round(state.t)}`;
  if (!state.cache.has(key)) state.cache.set(key, get("body", { id, t: state.t.toFixed(5) }));
  try {
    return await state.cache.get(key);
  } catch (e) {
    state.cache.delete(key);
    throw e;
  }
}

export async function select(id) {
  if (!view.constants) return;
  const token = ++state.token;
  state.id = id;
  state.info = null;
  $("#tabs").hidden = true;
  $("#title").replaceChildren(h("h1", {}, view.constants.bodies[id]?.name || "Loading…"));
  $("#content").replaceChildren(h("p", { class: "note" }, "Fetching from the data services…"));
  openPanel();
  const [kind] = id.split(":");
  if (view.constants.bodies[id]) {
    setMode("solar");
    view.setFocus(id);
    loadMoons(id);
  }
  try {
    const info = await describe(id);
    if (token !== state.token) return;
    state.info = info;
    if (kind === "star") {
      await showStars();
      view.setStarMarker({ id, name: info.name, position_pc: info.render.position_pc });
    } else if (kind === "exo") {
      view.setSystem(info);
      setMode("system");
    } else if (!view.constants.bodies[id]) {
      const render = { name: info.name.replace(/\s*\(.*\)$/, ""), kind: info.kind,
        radii: info.render.radius_km ? Array(3).fill(info.render.radius_km) : null };
      status("Fetching the trajectory…");
      await loadPath(id, render, state.t);
      if (token !== state.token) return;
      status("");
      setMode("solar");
      view.setFocus(id);
      addChip(id, info.name);
      if (info.render.shape && info.render.radius_km) {
        get("shape", { name: info.render.shape }).then(s => view.setShape(id, s, info.render.radius_km)).catch(() => {});
      }
    }
    renderPanel();
  } catch (e) {
    if (token !== state.token) return;
    status("");
    $("#content").replaceChildren(h("p", { class: "error" }, e.message), h("button", { onclick: () => select(id) }, "Try again"));
  }
}

async function showStars() {
  setMode("stars");
  if (!view.neighbours) {
    status("Loading stars within 25 parsecs from Gaia…");
    view.setNeighbourhood(await get("neighbourhood"));
    status("");
  }
}

// --------------------------------------------------------------------- panel
function openPanel() {
  $("#panel").classList.remove("closed");
  $("#panel-toggle").setAttribute("aria-expanded", "true");
}

function renderPanel() {
  const info = state.info;
  if (!info) return;
  $("#title").replaceChildren(h("h1", {}, info.name), h("p", { class: "kind" }, info.kind));
  $("#tabs").hidden = false;
  for (const b of $("#tabs").children) {
    const ok = info.capabilities[b.dataset.tab];
    b.disabled = !ok && b.dataset.tab !== "anomaly";
    b.setAttribute("aria-selected", String(b.dataset.tab === state.tab));
  }
  if (!info.capabilities[state.tab] && state.tab !== "anomaly") return setTab("analyse");
  ({ analyse: tabAnalyse, track: tabTrack, predict: tabPredict, anomaly: tabAnomaly })[state.tab]();
}

function setTab(tab) {
  state.tab = tab;
  renderPanel();
}

function table(columns, rows, cls) {
  return h("div", { class: "scroll-x" }, h("table", { class: cls },
    columns ? h("thead", {}, h("tr", {}, columns.map(c => h("th", {}, c)))) : null,
    h("tbody", {}, rows.map(r => h("tr", {}, r.map(cell => h("td", {}, cellNode(cell))))))));
}

function cellNode(cell) {
  if (cell === null || cell === undefined) return "—";
  if (typeof cell === "object") {
    if ("t" in cell) {
      const outside = cell.t < T_MIN || cell.t > T_MAX || (cell.id && source.has && !source.has(cell.id));
      return outside ? h("span", { class: "note", title: source.snapshot ? "Not in this snapshot" : "The 3-D view covers 1990 to 2099" }, "—")
        : h("button", { class: "go", title: "Show this moment in the 3-D view", onclick: () => showAt(cell) }, "view");
    }
    if ("id" in cell && source.has && !source.has(cell.id)) return cell.text;
    if ("id" in cell) return h("a", { class: "pick", tabindex: "0", onclick: () => select(cell.id), onkeydown: e => e.key === "Enter" && select(cell.id) }, cell.text);
  }
  return String(cell);
}

// jump to a moment; for a close approach, frame the planet and the object together
async function showAt(cell) {
  if (cell.id && cell.id !== state.id) await select(cell.id);
  goTo(cell.t);
  if (!cell.near || !view.constants.bodies[cell.near]) return;
  const object = state.id, t = state.t;
  setMode("solar");
  await freshSolar();                                 // planet positions for that date
  if (state.id !== object || state.t !== t) return;   // the user has moved on
  view.t = t;
  view.setFocus(cell.near, { distance: Math.max(cell.km * 3.2, view.drawRadius(cell.near) * 8), above: true });
  view.selected = object;
}

function sections(list) {
  return list.map(s => {
    // leave out columns that have nothing in them
    const keep = s.columns.map((_, i) => s.rows.some(r => r[i] !== "" && r[i] !== null && r[i] !== undefined));
    const cut = row => row.filter((_, i) => keep[i]);
    return h("section", {}, h("h2", {}, s.title),
      s.rows.length ? table(cut(s.columns), s.rows.map(cut)) : null, s.note ? h("p", { class: "note" }, s.note) : null);
  });
}

function tabAnalyse() {
  const info = state.info, c = $("#content");
  c.replaceChildren(
    ...info.notes.map(n => h("p", { class: "note warn" }, n)),
    ...info.groups.map(g => h("section", {}, h("h2", {}, g.title), table(null, g.rows, "facts"),
      g.note ? h("p", { class: "note" }, g.note) : null)),
    ...(info.sheet ? [h("details", {}, h("summary", {}, "JPL's full data sheet"), h("pre", { class: "sheet" }, info.sheet))] : []),
    h("p", { class: "note" }, `Time-dependent values are for ${utcText(info.t)}. `,
      !source.snapshot && Math.abs(info.t - state.t) > 1 ? h("button", { class: "go", onclick: () => select(info.id) }, "update to the view time") : null),
    freshness(info));
}

// ---------------------------------------------------------------------- track
const COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];

function siteControls(refresh) {
  if (source.fixedSite) return h("p", { class: "note" }, source.privacy);
  const lat = h("input", { type: "number", step: "0.01", min: "-90", max: "90", placeholder: "latitude", "aria-label": "latitude", value: state.site?.lat });
  const lon = h("input", { type: "number", step: "0.01", min: "-180", max: "180", placeholder: "longitude", "aria-label": "longitude (east positive)", value: state.site?.lon });
  const message = h("span", { class: "note" });
  return h("section", {}, h("div", { class: "row" }, lat, lon,
    h("button", { onclick: () => {
      if (lat.value === "" || lon.value === "") { message.textContent = "Enter both numbers."; return; }
      state.site = { lat: +lat.value, lon: +lon.value }; refresh();
    } }, "Set"),
    h("button", { onclick: () => navigator.geolocation ? navigator.geolocation.getCurrentPosition(
      p => { state.site = { lat: +p.coords.latitude.toFixed(2), lon: +p.coords.longitude.toFixed(2) }; refresh(); },
      () => { message.textContent = "Location was not available; type it in instead."; }) : (message.textContent = "This browser has no location service.") },
    "Use my location")), message,
    h("p", { class: "note" }, source.privacy));
}

async function tabTrack(quiet) {
  const c = $("#content"), id = state.id, token = state.token;
  if (quiet !== true) c.replaceChildren(h("p", { class: "note" }, "Computing the view from your site…"));
  const params = { id, unix: Math.round(unixFromT(state.t)) };
  if (state.site) Object.assign(params, state.site);
  let d, radio;
  try {
    [d, radio] = await Promise.all([get("track", params), id.startsWith("sc:") ? contact() : null]);
  } catch (e) {
    if (quiet === true) status(`Could not update: ${e.message}`);
    else if (token === state.token && state.tab === "track") c.replaceChildren(siteControls(tabTrack), h("p", { class: "error" }, e.message));
    return;
  }
  if (token !== state.token || state.tab !== "track") return;
  const n = d.now, up = n.el > 0;
  const sky = n.sun_el > -0.8 ? "daylight" : n.sun_el > -12 ? "twilight" : "dark sky";
  const stat = (label, value) => h("div", { class: "stat" }, h("span", {}, label), h("b", {}, value));
  const rows = [["Right ascension, declination (apparent)", `${n.ra.toFixed(4)}°, ${n.dec.toFixed(4)}°`]];
  if (n.constellation) rows.push(["Constellation", n.constellation]);
  if (n.mag !== null && n.mag !== undefined) rows.push(["Apparent magnitude", `${n.mag.toFixed(2)}${n.mag > 6 ? " (needs a telescope" + (n.mag > 20 ? "; far beyond amateur reach)" : ")") : " (naked-eye brightness)"}`]);
  if (n.delta_au) rows.push(["Distance from you", `${n.delta_au < 0.01 ? Math.round(n.delta_au * 149597870.7).toLocaleString("en") + " km" : n.delta_au.toFixed(5) + " au"}`]);
  if (n.light_min) rows.push(["Light left it", `${n.light_min.toFixed(2)} min ago`]);
  if (n.elongation !== undefined && n.elongation !== null) rows.push(["Angle from the Sun", `${n.elongation.toFixed(1)}°`]);
  const times = d.series.map((_, i) => i / 6);
  const start = new Date(d.series[0].utc);
  const hourLabel = x => new Date(start.getTime() + x * 3.6e6).toISOString().slice(11, 16);
  const nights = [];
  d.series.forEach((s, i) => {
    if (s.sun_el < -6) {
      const last = nights.at(-1);
      if (last && last.to >= times[i] - 0.2) last.to = times[i];
      else nights.push({ from: times[i], to: times[i], fill: "#111a35" });
    }
  });
  c.replaceChildren(
    siteControls(tabTrack),
    h("p", { class: "note" }, `For ${d.site.name}: ${d.site.lat}°, ${d.site.lon}°, at ${d.now.utc.replace("T", " ").replace("Z", " UTC")}.`),
    h("div", { class: "stats" },
      stat("Altitude", `${n.el.toFixed(1)}°`), stat("Direction", `${COMPASS[Math.round(n.az / 22.5) % 16]} ${n.az.toFixed(0)}°`),
      stat("Now", up ? `up, ${sky}` : "below horizon")),
    contactSection(radio, id),
    h("section", {}, h("h2", {}, "Path across your sky, next 24 hours")),
  );
  skyDome(c, d.series, "Sky path over the next 24 hours");
  const alt = h("section", {}, h("h2", {}, "Height above the horizon (shaded: Sun below −6°)"));
  c.append(alt);
  chart(alt, { series: [{ name: "altitude", color: SERIES.blue, x: times, y: d.series.map(s => s.el) }], xFmt: hourLabel, yFmt: v => `${Math.round(v)}°`, yLabel: "altitude (UTC)", bands: nights, zero: true });
  c.append(h("section", {}, h("h2", {}, "Rise and set"), d.events.length ? table(["UTC", "Your time", ""], d.events.map(e => [e.utc.slice(5, 16).replace("T", " "),
    new Date(e.utc).toLocaleString([], { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }), e.name])) : h("p", { class: "note" }, up ? "Stays above the horizon all day." : "Does not rise in this period.")),
    h("section", {}, h("h2", {}, "Position"), table(null, rows, "facts")),
    h("p", { class: "note" }, d.source + "."), d.note ? h("p", { class: "note" }, d.note) : "", freshness(d));
}

// -------------------------------------------------------------------- predict
async function tabPredict() {
  const c = $("#content"), id = state.id, token = state.token;
  c.replaceChildren(h("p", { class: "note" }, "Calculating…"));
  let d;
  try {
    d = await get("predict", { id, t: state.t.toFixed(3) });
  } catch (e) {
    if (token === state.token && state.tab === "predict") c.replaceChildren(h("p", { class: "error" }, e.message), h("button", { onclick: tabPredict }, "Try again"));
    return;
  }
  if (token !== state.token || state.tab !== "predict") return;
  c.replaceChildren(...jobBlocks(id, d.jobs), ...sections(d.sections), freshness(d));
}

async function tabAnomaly() {
  const c = $("#content"), id = state.id, token = state.token;
  c.replaceChildren(h("p", { class: "note" }, "Checking…"));
  let d;
  try {
    d = await get("anomaly", { id });
  } catch (e) {
    if (token === state.token && state.tab === "anomaly") c.replaceChildren(h("p", { class: "error" }, e.message), h("button", { onclick: tabAnomaly }, "Try again"));
    return;
  }
  if (token !== state.token || state.tab !== "anomaly") return;
  c.replaceChildren(
    d.verdict ? h("p", { class: `verdict ${d.flags.length ? "flag" : d.sections.length ? "" : "neutral"}` }, d.verdict) : "",
    ...jobBlocks(id, d.jobs), ...sections(d.sections), freshness(d));
}

// ----------------------------------------------------------------------- jobs
// a snapshot offers only the calculations whose results were saved with it
const jobBlocks = (id, jobs) => jobs.filter(j => !source.snapshot || source.hasResult(j.kind, id))
  .map(j => jobBlock(id, j, renderJob[j.kind]));

function jobBlock(id, job, render) {
  const out = h("div");
  const button = h("button", {}, job.label);
  const box = h("section", {}, button, out);
  button.addEventListener("click", async () => {
    button.disabled = true;
    const bar = h("progress", { max: "1", value: "0" }), text = h("p", { class: "note" }, "Starting…");
    out.replaceChildren(bar, text);
    try {
      const result = await source.job(job.kind, id, s => { bar.value = s.progress; text.textContent = s.message; });
      out.replaceChildren();
      render(out, result);
      button.hidden = true;
    } catch (e) {
      out.replaceChildren(h("p", { class: "error" }, e.message));
      button.disabled = false;
    }
  });
  if (source.hasResult(job.kind, id)) queueMicrotask(() => button.click());
  return box;
}

const year = t => 2000 + t / 365.25;

const renderJob = {
  check(out, r) {
    out.append(h("h2", {}, "This engine against JPL"),
      h("p", {}, `Largest difference over ${r.years.toFixed(1)} years: `, h("b", {}, `${r.max_km < 10 ? r.max_km.toFixed(3) : Math.round(r.max_km).toLocaleString("en")} km`), ` (${r.steps.toLocaleString("en")} integration steps).`));
    chart(out, { series: [{ name: "difference", color: SERIES.blue, x: r.t.map(year), y: r.difference_km }], xFmt: v => v.toFixed(0), yLabel: "difference, km (log scale)", logY: true });
    out.append(h("p", { class: "note" }, "Both start from the same state. A close planetary flyby magnifies tiny differences, which shows up as a step."), ...r.notes.map(n => h("p", { class: "note warn" }, n)));
  },
  uncertainty(out, r) {
    out.append(h("h2", {}, `How well its position is known (${r.clones.toLocaleString("en")} orbits)`));
    const x = r.growth.t.map(year);
    chart(out, { series: [{ name: "half of the orbits within", color: SERIES.blue, x, y: r.growth.median_km }, { name: "95% within", color: SERIES.orange, x, y: r.growth.p95_km }], xFmt: v => v.toFixed(0), yLabel: "distance from best orbit, km (log)", logY: true });
    const km = v => v < 7.5e6 ? `${Math.round(v).toLocaleString("en")} km` : `${(v / 149597870.7).toFixed(4)} au`;
    out.append(h("h2", {}, "Earth approaches within 0.05 au"), r.earth_approaches.length ?
      table(["Date", "Best orbit", "90% range", ""], r.earth_approaches.map(a => [new Date(unixFromT(a.t) * 1000).toISOString().slice(0, 10), km(a.nominal_km), `${km(a.p5_km)} – ${km(a.p95_km)}`, { t: a.t, near: "planet:399", km: a.nominal_km }])) :
      h("p", { class: "note" }, "None in this period."));
    out.append(h("p", {}, "Orbits that hit Earth: ", h("b", {}, `${r.impacts} of ${r.clones.toLocaleString("en")}`)),
      h("p", { class: "note" }, `With ${r.clones} samples, impact odds below about 1 in ${Math.round(r.clones / 3)} cannot be resolved; use Sentry for those.`),
      ...r.notes.map(n => h("p", { class: "note warn" }, n)));
  },
  anomaly(out, r) {
    if (r.computed && !source.snapshot) out.append(h("p", { class: "note" }, `Computed ${ago(r.computed)}.`));
    const flagged = r.verdict.startsWith("Candidate") || r.verdict.startsWith("Inconclusive");
    out.append(h("p", { class: `verdict ${flagged ? "flag" : ""}` }, r.verdict));
    const s = r.summary;
    const stat = (label, value) => h("div", { class: "stat" }, h("span", {}, label), h("b", {}, value));
    out.append(h("div", { class: "stats" }, stat("Observations used", `${s.used.toLocaleString("en")} / ${s.observations.toLocaleString("en")}`),
      stat("Fit quality (RMS/σ)", s.normalised_rms.toFixed(2)), stat("Nights set aside", `${r.quarantined.length}`)));
    const p = r.points;
    const groups = [["used in the fit", SERIES.blue, t => t === "NOMINAL" || t === "DOWNWEIGHTED", null],
      ["rejected as an outlier (×)", SERIES.orange, t => t === "REJECTED_CHI2", cross],
      ["quarantined station fault (■)", SERIES.orange, t => t === "QUARANTINED_SENSOR_FAULT", square],
      ["escalated: possibly physical", SERIES.aqua, t => t === "ESCALATED_PHYSICAL", diamond]];
    for (const [field, label] of [["ra", "east–west"], ["dec", "north–south"]]) {
      const series = groups.map(([name, color, match, shape]) => {
        const idx = p.tier.map((t, i) => match(t) ? i : -1).filter(i => i >= 0);
        return { name, color, shape, points: true, x: idx.map(i => p.year[i]), y: idx.map(i => Math.max(-3, Math.min(3, p[field][i]))) };
      }).filter(q => q.x.length);
      out.append(h("h2", {}, `Residuals ${label} (observed − predicted)`));
      chart(out, { series, xFmt: v => v.toFixed(1), yLabel: "arcseconds (clipped at ±3)", zero: true, height: 150 });
    }
    const facts = [["Orbit epoch", r.epoch], ["Scatter east–west, north–south", `${s.optical_rms_arcsec[0].toFixed(3)}″, ${s.optical_rms_arcsec[1].toFixed(3)}″`],
      ["Difference from JPL's orbit", `${Math.round(s.position_vs_jpl_m).toLocaleString("en")} m (fit uncertainty ${Math.round(s.position_sigma_m).toLocaleString("en")} m)`],
      ["Transverse acceleration A2", `${s.A2.toExponential(3)} ± ${s.A2_sigma.toExponential(1)} au/day²`], ["Station clock offsets found", r.clock_offsets]];
    if (r.wobble) facts.push(["Strongest periodicity", `${r.wobble.period_d.toPrecision(4)} d, ${r.wobble.amplitude_mas.toFixed(1)} mas, false-alarm probability ${r.wobble.fap.toExponential(1)} (${r.wobble.detected ? "detected" : "not significant"})`]);
    if (r.outgassing) facts.push(["A1, A2, A3 together", `${[r.outgassing.A1, r.outgassing.A2, r.outgassing.A3].map(v => v.toExponential(2)).join(", ")} au/day²`], ["Largest A2 sunlight could cause", `${r.outgassing.A2_yarkovsky_max.toExponential(2)} au/day²`]);
    out.append(h("h2", {}, "Details"), table(null, facts, "facts"));
    if (r.ceiling) out.append(h("p", { class: "note" }, `Sunlight limit assumes a diameter of ${r.ceiling.diameter_km.toPrecision(3)} km (${r.ceiling.diameter_source}), density ${r.ceiling.density_kg_m3.toFixed(0)} kg/m³ (${r.ceiling.density_source}).`));
    for (const [title, list] of [["Confirmed by a second observatory", r.escalated], ["Set aside as a station fault", r.quarantined]]) {
      if (list.length) out.append(h("h2", {}, `${title} (${list.length})`), table(["Night", "Station", "Points", "σ", "Cause"],
        list.slice(0, 60).map(e => [e.night, e.station, e.points, e.significance.toFixed(1), e.cause || (e.stations_agreeing ? "also seen by " + e.stations_agreeing.slice(0, 3).join(", ") : "")])));
    }
    out.append(...r.notes.map(n => h("p", { class: "note warn" }, n)));
  },
};

// ------------------------------------------------------------------- overview
async function overview() {
  const token = ++state.token;
  state.id = null;
  state.info = null;
  setMode("solar");
  view.setFocus("planet:10");
  view.selected = null;
  $("#tabs").hidden = true;
  $("#title").replaceChildren(h("h1", {}, "What's coming up"), h("p", {}, "Pick anything in the view, or search above."));
  $("#content").replaceChildren(h("p", { class: "note" }, "Fetching from JPL…"));
  try {
    await showComing(token);
  } catch (e) {
    if (token === state.token) $("#content").replaceChildren(h("p", { class: "error" }, e.message));
  }
}

async function showComing(token) {
  const [d, radio] = await Promise.all([get("upcoming"), contact()]);
  if (token !== state.token) return;
  $("#content").replaceChildren(contactSection(radio),
    ...(d.sections.length ? sections(d.sections) : [h("p", { class: "note" }, "JPL's services could not be reached just now.")]),
    freshness(d));
}

// ----------------------------------------------------------------- staying live
// While the clock shows the present, bring the open panel up to date once a minute.
// The server decides what needs downloading again.
let refreshedAt = Date.now(), refreshingPanel = false;
async function autoRefresh() {
  if (source.snapshot || refreshingPanel || document.hidden || !state.live || Date.now() - refreshedAt < 60000) return;
  const active = document.activeElement;
  if ($("#content").contains(active) && /^(INPUT|SELECT)$/.test(active.tagName)) return;   // being typed into
  refreshingPanel = true;
  refreshedAt = Date.now();
  const c = $("#content"), token = state.token, scroll = c.scrollTop;
  const open = [...c.querySelectorAll("details")].map(x => x.open);
  try {
    for (const [id, e] of view.extra) {                  // trajectories, hourly
      if (Date.now() - state.pathLoaded.get(id) > 3600e3) await loadPath(id, e.info, state.t);
    }
    if (token !== state.token) return;
    if (!state.id) await showComing(token);
    else if (state.info && state.tab === "analyse") {
      state.cache.clear();
      const info = await describe(state.id);
      if (token !== state.token || state.tab !== "analyse") return;
      state.info = info;
      tabAnalyse();
    } else if (state.info && state.tab === "track") await tabTrack(true);
    else return;          // predictions and anomaly results stay as they are until reopened
    c.querySelectorAll("details").forEach((x, i) => { x.open = open[i] || false; });
    c.scrollTop = scroll;
  } catch (e) {
    status(`Could not update: ${e.message}`);
  } finally {
    refreshingPanel = false;
  }
}
setInterval(autoRefresh, 5000);
document.addEventListener("visibilitychange", autoRefresh);

// ---------------------------------------------------------------------- search
let searchTimer = null, searchToken = 0, results = [], active = -1;

function showResults(items, note) {
  results = items;
  active = items.length ? 0 : -1;
  const list = $("#results");
  list.replaceChildren(...items.map((r, i) => h("li", { role: "option", "aria-selected": String(i === active), onpointerdown: e => { e.preventDefault(); pick(i); } },
    h("span", {}, r.name), h("small", {}, r.kind))), ...(note ? [h("li", { class: "info" }, note)] : []));
  list.hidden = !items.length && !note;
  $("#q").setAttribute("aria-expanded", String(!list.hidden));
}

function pick(i) {
  const r = results[i];
  if (!r) return;
  showResults([], "");
  $("#q").value = "";
  $("#q").blur();
  select(r.id);
}

$("#q").addEventListener("input", e => {
  clearTimeout(searchTimer);
  const q = e.target.value.trim(), token = ++searchToken;
  if (!q) return showResults([], "");
  searchTimer = setTimeout(async () => {
    showResults(results, "Searching…");
    try {
      const d = await get("search", { q });
      if (token !== searchToken) return;
      const note = d.unavailable.length ? `Could not search: ${d.unavailable.join(", ")}` : d.results.length ? "" : (source.searchHint || "Nothing by that name. Try a designation such as 433, 2024 YR4 or HIP 32349.");
      showResults(d.results, note);
    } catch (err) {
      if (token === searchToken) showResults([], err.message);
    }
  }, 300);
});
$("#q").addEventListener("keydown", e => {
  if (e.key === "Escape") { showResults([], ""); e.target.blur(); }
  if (e.key === "Enter") pick(active);
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    if (!results.length) return;
    active = (active + (e.key === "ArrowDown" ? 1 : -1) + results.length) % results.length;
    [...$("#results").children].forEach((li, i) => li.setAttribute("aria-selected", String(i === active)));
  }
});
$("#q").addEventListener("blur", () => setTimeout(() => showResults([], ""), 150));

// ------------------------------------------------------------------ time bar
function utcText(t) {
  return new Date(unixFromT(t) * 1000).toISOString().slice(0, 16).replace("T", " ") + " UTC";
}

function goTo(t) {
  state.t = Math.min(T_MAX, Math.max(T_MIN, t));
  state.playing = false;
  state.live = false;
  syncControls();
  refreshStale();
}

function syncControls() {
  $("#play").textContent = state.playing ? "❚❚" : "▶";
  $("#back").setAttribute("aria-pressed", String(state.playing && state.direction < 0));
}

$("#play").onclick = () => { state.playing = !(state.playing && state.direction > 0); state.direction = 1; state.live = false; syncControls(); };
$("#back").onclick = () => { state.playing = !(state.playing && state.direction < 0); state.direction = -1; state.live = false; syncControls(); };
$("#speed").onchange = e => { state.rate = +e.target.value; };
$("#now").onclick = () => { goTo(today()); state.live = !source.snapshot; if (state.id) select(state.id); };
$("#date").onchange = e => {
  const u = Date.parse(e.target.value + "Z");
  if (Number.isFinite(u)) { goTo(tFromUnix(u / 1000)); if (state.id) select(state.id); }
};
$("#opt-orbits").onchange = e => { view.options.orbits = e.target.checked; };
$("#opt-labels").onchange = e => { view.options.labels = e.target.checked; };
$("#opt-enlarge").onchange = e => { view.options.enlarge = e.target.checked; if (view.mode === "solar" && view.focus !== "planet:10") view.setFocus(view.focus); };
$("#home").onclick = overview;
$("#panel-toggle").onclick = () => {
  const closed = $("#panel").classList.toggle("closed");
  $("#panel-toggle").setAttribute("aria-expanded", String(!closed));
};
for (const b of $("#tabs").children) b.onclick = () => setTab(b.dataset.tab);
for (const b of $("#views").children) {
  b.onclick = async () => {
    try {
      if (b.dataset.view === "stars") await showStars(); else setMode(b.dataset.view);
    } catch (e) {
      status(e.message);
    }
  };
}

// say so when the selected spacecraft has no trajectory for the date in view
let noted = false;
function coverageNote() {
  const e = view.extra.get(state.id), limits = e?.path.coverage;
  const gap = limits && (state.t < limits[0] || state.t > limits[1]);
  const text = gap ? `Not shown: JPL's trajectory for this spacecraft runs only from ${utcText(limits[0]).slice(0, 10)} to ${utcText(limits[1]).slice(0, 10)}.`
    : source.note?.(state.t) || "";
  if (text) status(text);
  else if (noted) status("");
  noted = Boolean(text);
}

let previous = performance.now(), clockDrawn = 0;
function frame(now) {
  const dt = Math.min((now - previous) / 1000, 0.1);
  previous = now;
  if (state.playing) {
    state.t += state.direction * state.rate * dt / 86400;
    if (state.t >= T_MAX || state.t <= T_MIN) { state.t = Math.min(T_MAX, Math.max(T_MIN, state.t)); state.playing = false; syncControls(); }
    refreshStale();
  } else if (state.live) {
    state.t = tFromUnix(Date.now() / 1000);
  }
  if (now - clockDrawn > 100) {
    clockDrawn = now;
    $("#utc").textContent = utcText(state.t);
    coverageNote();
    $("#rate-note").textContent = state.playing ? `${state.direction < 0 ? "backwards, " : ""}${$("#speed").selectedOptions[0].textContent}` : state.live ? "now" : "paused";
  }
  view.render(state.t);
  requestAnimationFrame(frame);
}

async function start() {
  requestAnimationFrame(frame);
  status("Loading the Solar System…");
  try {
    const scene = await get("scene");
    view.setSceneData(scene);
    $("#credits").textContent = `Positions: JPL DE441 and Horizons · Constants: ${scene.constants_source} · Maps: ${Object.values(scene.textures).join("; ")} · Stars: ESA Gaia DR3 / Hipparcos · Exoplanets: NASA Exoplanet Archive. ${source.banner || ""}`;
    await loadSolar(state.t);
    status("");
    get("sky").then(sky => view.setSky(sky)).catch(e => status(`Star background: ${e.message}`));
    for (const [id, name] of source.quickPicks) {
      $("#chips").append(h("button", { onclick: () => select(id) }, name));
    }
    for (const moment of source.moments || []) {
      $("#chips").append(h("button", { onclick: async () => {
        goTo(moment.t);                 // first, so the panel shows that day's figures
        await select(moment.id);
        showAt(moment);
      } }, moment.label));
    }
    if (source.snapshot) $("#now").textContent = "Saved date";
    overview();
  } catch (e) {
    status(`Could not start: ${e.message}`);
  }
}

window.observatory = { select, view, state, goTo, setTab, tFromUnix };
start();
