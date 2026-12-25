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
  pathLoaded: new Map(), site: null, token: 0, occultations: new Map(), home: "coming", scout: null };

const view = new View($("#view"), $("#labels"), id => id !== "swarm" && select(id));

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
  if (id !== state.id) { view.setGroundTrack(null); status(""); }
  clearSwarm();
  $("#home-tabs").hidden = true;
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
    if ("action" in cell) return h("button", { class: "go", title: cell.title, onclick: cell.action }, cell.label);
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

function siteControls(refresh, privacy = source.privacy) {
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
      p => { state.site = { lat: +p.coords.latitude.toFixed(4), lon: +p.coords.longitude.toFixed(4) }; refresh(); },
      () => { message.textContent = "Location was not available; type it in instead."; }) : (message.textContent = "This browser has no location service.") },
    "Use my location")), message,
    h("p", { class: "note" }, privacy));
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
  c.replaceChildren(...jobBlocks(id, d.jobs), ...(canOcculter(id) ? [occultationBlock(id)] : []), ...sections(d.sections), freshness(d));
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

// --------------------------------------------------------------- occultations
// Which bodies can hide a star in a way that is predicted here
const canOcculter = id => !source.snapshot && (/^(sb|moon):/.test(id) && id !== "moon:301" || id === "planet:999");

const when = utc => utc.slice(0, 16).replace("T", " ");
const lasts = s => s < 0.1 ? `${(s * 1000).toFixed(0)} ms` : s < 100 ? `${s.toFixed(1)} s` : `${(s / 60).toFixed(1)} min`;
const odds = p => p === null || p === undefined ? "not stated" : p > 0.995 ? "over 99%" : p < 0.005 ? "under 1%" : `${Math.round(p * 100)}%`;
const starCell = e => `G ${e.g.toFixed(1)}${e.double ? " (double?)" : ""}`;
const dropCell = e => e.drop_mag === null ? "—" : `${e.drop_mag.toFixed(1)} mag`;
const kms = v => v === null || v === undefined ? "—" : `${Math.round(v).toLocaleString("en")} km`;

// show one shadow on the globe, seen from above the observer or the best place
async function showShadow(result, e) {
  const t = tFromUnix(Date.parse(e.at_site?.utc || e.utc) / 1000);
  const site = e.at_site ? [result.site.lon, result.site.lat] : e.best && [e.best.lon_deg, e.best.lat_deg];
  if (e.best && !e.at_site) goTo(tFromUnix(Date.parse(e.best.utc) / 1000));
  else goTo(t);
  setMode("solar");
  await freshSolar();
  view.t = state.t;
  view.setFocus("planet:399", { distance: 6378 * 3.6 });
  view.selected = "planet:399";
  view.setGroundTrack({ lines: e.lines, site: [result.site.lon, result.site.lat], t: state.t });
  const look = site || e.lines.centre?.[Math.floor(e.lines.centre.length / 2)];
  if (look) view.lookAtPlace(look[0], look[1], state.t);
  status(`${result.name}, ${when(e.utc)} UTC: orange is the centre of the shadow, pale lines its edges, red the 1σ uncertainty; the blue dot is you.`);
}

function occultationResults(r) {
  const out = h("div");
  out.append(h("p", { class: "note" }, `${r.name} is ${r.diameter_km < 10 ? r.diameter_km.toPrecision(2) : Math.round(r.diameter_km)} km across, ${r.diameter_source}. `
    + `${r.events} shadow${r.events === 1 ? "" : "s"} of stars to magnitude ${r.gmax} can touch the Earth from ${r.start.slice(0, 10)} to ${r.end.slice(0, 10)}; ${r.observable} can be seen from somewhere in a dark sky.`));
  const path = e => ({ action: () => showShadow(r, e), label: "path", title: "Draw this shadow on the globe" });
  const note = h("span", { class: "note" });
  out.append(h("div", { class: "row" }, h("button", { onclick: async e => {
    const button = e.currentTarget;
    button.disabled = true;
    try {
      await source.post("alerts/watch", { id: r.id, options: { name: r.name, gmax: r.gmax, near_km: r.near_km, lat: r.site.lat, lon: r.site.lon, height: r.site.height } });
      note.textContent = "Watching: searched again every week, with alerts 45 days ahead (see Alerts).";
    } catch (err) {
      note.textContent = err.message;
      button.disabled = false;
    }
  } }, "Watch this body"), note));
  out.append(h("h2", {}, `Within ${r.near_km.toLocaleString("en")} km of you`), r.near.length
    ? table(["UTC at your site", "Star", "Lasts up to", "Centre passes", "Chance at your spot", ""],
      r.near.map(e => [when(e.at_site.utc), starCell(e), lasts(e.duration_s), kms(e.at_site.ground_km), odds(e.at_site.chance), path(e)]))
    : h("p", { class: "note" }, "None with the star up and the sky dark there. A longer period, fainter stars or a wider distance may find some."));
  if (r.elsewhere.length) out.append(h("h2", {}, "Elsewhere: the brightest stars"),
    table(["UTC", "Star", "Drop", "Lasts up to", "Best seen near", ""], r.elsewhere.map(e => [when(e.utc), starCell(e), dropCell(e), lasts(e.duration_s),
      e.best ? `${Math.abs(e.best.lat_deg).toFixed(0)}°${e.best.lat_deg < 0 ? "S" : "N"}, ${Math.abs(e.best.lon_deg).toFixed(0)}°${e.best.lon_deg < 0 ? "W" : "E"}` : "—", path(e)])));
  out.append(h("p", { class: "note" }, "Predicted from JPL's orbit and Gaia DR4 star positions. “Drop” is how much the combined light fades. The chance uses JPL's stated uncertainty, which can be optimistic. Check a date against a specialist service before travelling to it."),
    ...r.notes.map(n => h("p", { class: "note warn" }, n)), h("p", { class: "note" }, r.computed ? `Computed ${ago(r.computed)}.` : ""));
  return out;
}

const searchChoices = { months: 3, gmax: 12, near_km: 500 };

function occultationBlock(id) {
  const out = h("div");
  const pick = (key, label, options) => {
    const s = h("select", { onchange: e => { searchChoices[key] = +e.target.value; } },
      options.map(([v, text]) => h("option", { value: v, selected: v === searchChoices[key] }, text)));
    return h("label", {}, label, " ", s);
  };
  const button = h("button", {}, "Find occultations");
  const box = h("section", {}, h("h2", {}, "Stars it will hide (occultations)"));
  const form = h("div");
  const draw = () => form.replaceChildren(
    siteControls(draw, "Your location is used only on this computer for this search. Without it, Greenwich is used."),
    h("div", { class: "row wrap" }, pick("months", "Next", [[1, "month"], [3, "3 months"], [6, "6 months"], [12, "12 months"]]),
      pick("gmax", "Stars to", [10, 11, 12, 13, 14, 15].map(m => [m, `mag ${m}`])),
      pick("near_km", "Within", [100, 500, 1000, 2000, 5000].map(v => [v, `${v} km`]))));
  draw();
  button.addEventListener("click", async () => {
    button.disabled = true;
    const bar = h("progress", { max: "1", value: "0" }), text = h("p", { class: "note" }, "Starting…");
    out.replaceChildren(bar, text);
    try {
      const options = { ...searchChoices, ...(state.site || {}) };
      const result = await source.job("occultation", id, s => { bar.value = s.progress; text.textContent = s.message; }, options);
      state.occultations.set(id, result);
      out.replaceChildren(occultationResults(result));
    } catch (e) {
      out.replaceChildren(h("p", { class: "error" }, e.message));
    }
    button.disabled = false;
  });
  const last = state.occultations.get(id);
  if (last) out.append(occultationResults(last));
  box.append(h("p", { class: "note" }, "A search takes from a few seconds to a few minutes, longer for long periods and faint stars."), form, button, out);
  return box;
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
const HOME = {
  coming: { title: "What's coming up", text: "Pick anything in the view, or search above.", show: token => showComing(token) },
  new: { title: "New asteroids", text: "Spotted in the last days and weeks.", show: token => showNew(token) },
  alerts: { title: "Alerts", text: "What is worth your attention, by your own rules.", show: token => showAlerts(token) },
};

async function overview(tab) {
  if (typeof tab === "string") state.home = tab;
  const token = ++state.token;
  view.setGroundTrack(null);
  clearSwarm();
  state.id = null;
  state.info = null;
  setMode("solar");
  view.setFocus("planet:10");
  view.selected = null;
  $("#tabs").hidden = true;
  $("#home-tabs").hidden = Boolean(source.snapshot);
  for (const b of $("#home-tabs").children) b.setAttribute("aria-selected", String(b.dataset.home === state.home));
  const page = HOME[state.home];
  $("#title").replaceChildren(h("h1", {}, page.title), h("p", {}, page.text));
  $("#content").replaceChildren(h("p", { class: "note" }, "Fetching from JPL…"));
  try {
    await page.show(token);
  } catch (e) {
    if (token === state.token) $("#content").replaceChildren(h("p", { class: "error" }, e.message), h("button", { onclick: () => overview() }, "Try again"));
  }
}

async function showComing(token) {
  const [d, radio] = await Promise.all([get("upcoming"), contact()]);
  if (token !== state.token) return;
  $("#content").replaceChildren(contactSection(radio),
    ...(d.sections.length ? sections(d.sections) : [h("p", { class: "note" }, "JPL's services could not be reached just now.")]),
    freshness(d));
}

// --------------------------------------------------------------- new objects
const LD_KM = 384400;
const sizeText = s => !s ? "unknown" : s[1] < 1000 ? `${Math.round(s[0])}–${Math.round(s[1])} m`
  : `${(s[0] / 1000).toPrecision(2)}–${(s[1] / 1000).toPrecision(2)} km`;
const day = t => new Date(unixFromT(t) * 1000).toISOString().slice(0, 16).replace("T", " ");
const distance = km => km < 20 * LD_KM ? `${Math.round(km).toLocaleString("en")} km (${(km / LD_KM).toFixed(2)} LD)` : `${(km / 149597870.7).toFixed(3)} au`;
const ratingText = r => r === null || r === undefined ? "not rated" : ["0: negligible", "1: small", "2: modest", "3: moderate", "4: elevated"][r] || String(r);

function clearSwarm() {
  state.scout = null;
  view.setSwarm(null);
}

async function showNew(token) {
  const d = await get("new");
  if (token !== state.token) return;
  const c = $("#content");
  c.replaceChildren(
    h("section", {}, h("h2", {}, "Awaiting confirmation"),
      d.objects_error ? h("p", { class: "note warn" }, `JPL Scout is ${d.objects_error}.`)
        : d.objects.length ? table(["Object", "Impact rating", "Closest pass", "Size", ""], d.objects.map(o => [o.name,
          o.rating === null ? "—" : String(o.rating), o.ld === null ? "—" : `${o.ld} LD`, sizeText(o.size_m),
          { action: () => showObject(o.name), label: "view", title: `Show where ${o.name} could be` }]))
        : h("p", { class: "note" }, "Nothing is waiting for confirmation just now."),
      h("p", { class: "note" }, "From JPL Scout. A few observations do not fix an orbit, so most alarms fade within a day or two, and some of these passes are already over. Rating runs from 0 (negligible) to 4; 1 LD is the distance to the Moon, 384,400 km.")),
    h("section", {}, h("h2", {}, "Confirmed near-Earth asteroids, last 30 days"),
      d.confirmed_error ? h("p", { class: "note warn" }, `JPL's database is ${d.confirmed_error}.`)
        : d.confirmed.length ? table(["Object", "First observed", "Size", "Closest orbits come"], d.confirmed.map(o => [{ id: `sb:${o.des}`, text: o.name },
          o.first_seen, sizeText(o.size_m), o.moid_au === null ? "—" : `${(o.moid_au * 149597870.7 / LD_KM).toFixed(1)} LD`]))
        : h("p", { class: "note" }, "None in this period."),
      h("p", { class: "note" }, "“Closest orbits come” is how near the two orbits get, not how near the asteroid has come. Pick one for all four tabs.")),
    freshness(d));
}

async function showObject(name) {
  const token = ++state.token;
  state.id = null;
  state.info = null;
  state.scout = name;
  view.setGroundTrack(null);
  view.setSwarm(null);
  $("#tabs").hidden = true;
  $("#home-tabs").hidden = true;
  $("#title").replaceChildren(h("h1", {}, name), h("p", { class: "kind" }, "unconfirmed object"));
  const back = h("button", { class: "back", onclick: () => overview("new") }, "← All new asteroids");
  $("#content").replaceChildren(back, h("p", { class: "note" }, "Fetching its sample orbits from JPL Scout…"));
  openPanel();
  let d;
  try {
    d = await get("newobject", { name });
  } catch (e) {
    if (token === state.token) $("#content").replaceChildren(back, h("p", { class: "error" }, e.message));
    return;
  }
  if (token !== state.token) return;
  goTo(d.t);
  setMode("solar");
  await freshSolar();
  if (token !== state.token) return;
  view.t = state.t;
  view.setSwarm({ ...d, name });
  view.setFocus("planet:399", { distance: Math.min(Math.max(2.6 * d.range_km[2], 6e5), 5e8), above: true });
  view.selected = null;
  status(`${name}: each dot is a place it could be at ${d.utc.slice(0, 16)} UTC, the lines are some of its possible orbits${d.impactors ? "; red marks ones that would hit the Earth" : ""}.`);
  const s = d.summary, a = d.approach;
  const over = a.t && a.t[2] < d.t;
  const span = t => day(t[0]).slice(0, 10) === day(t[1]).slice(0, 10) ? `on ${day(t[0]).slice(0, 10)}` : `between ${day(t[0]).slice(0, 10)} and ${day(t[1]).slice(0, 10)}`;
  const facts = [["Impact rating (JPL, 0 to 4)", ratingText(s.rating)], ["Chance it is a near-Earth object", `${s.neo}%`],
    ["Score as potentially hazardous", `${s.pha}%`], ["Observations", `${s.observations} over ${s.arc_days < 1 ? `${(s.arc_days * 24).toFixed(1)} hours` : `${s.arc_days.toFixed(1)} days`}`],
    ["Size", `${sizeText(s.size_m)} (from its brightness)`], ["Brightness now (V magnitude)", `${d.vmag[1].toFixed(1)}`],
    ["Distance now, middle estimate", distance(d.range_km[1])], ["Distance now, 90% of orbits", `${distance(d.range_km[0])} to ${distance(d.range_km[2])}`],
    ["Position on the sky uncertain by", d.sky_spread_arcmin === null ? "—" : d.sky_spread_arcmin > 120 ? `${(d.sky_spread_arcmin / 60).toFixed(0)}°` : `${d.sky_spread_arcmin.toFixed(0)}′`]];
  if (a.t && s.ld !== null) facts.push([`Closest pass${over ? ", now over" : ""} (90% of orbits)`, `${day(a.t[0])} to ${day(a.t[2])} UTC`], ["Miss distance (90% of orbits)", `${distance(a.km[0])} to ${distance(a.km[2])}`]);
  $("#content").replaceChildren(back,
    s.earth_orbit > 50 ? h("p", { class: "verdict" }, `Probably in orbit around the Earth (score ${s.earth_orbit}%): it may be a satellite or space debris rather than an asteroid.`) : "",
    d.impactors ? h("p", { class: "verdict flag" }, `${d.impactors} of ${d.samples.toLocaleString("en")} sample orbits would hit the Earth, ${span(d.impact_t)}. That fraction is not an impact probability; JPL's rating is its judgement, and more observations will usually rule the hits out.`)
      : d.past_impactors ? h("p", { class: "verdict neutral" }, `${d.past_impactors} of ${d.samples.toLocaleString("en")} sample orbits had it hitting the Earth ${span(d.impact_t)}. That time has passed. The object is still listed because it has not been confirmed or ruled out since.`) : "",
    h("section", {}, h("h2", {}, "What is known"), table(null, facts, "facts")),
    h("p", { class: "note" }, `Scout computed this from observations up to ${s.updated || "—"} UTC. Dots are JPL's sample positions; the lines are ${d.orbits.length} of the sample orbits, carried to this moment by this app's integrator.`),
    freshness(d));
}

// --------------------------------------------------------------------- alerts
const notified = new Set();

function showUnread(n) {
  const badge = $("#alert-count");
  badge.textContent = n > 99 ? "99+" : String(n);
  badge.hidden = !n;
}

function notify(alerts) {
  if (!("Notification" in window) || Notification.permission !== "granted") return;
  const fresh = alerts.filter(a => a.new && !notified.has(a.key));
  fresh.forEach(a => notified.add(a.key));
  if (fresh.length) new Notification(fresh.length === 1 ? "Observatory" : `Observatory: ${fresh.length} new alerts`,
    { body: fresh.slice(0, 3).map(a => a.text).join("\n"), tag: "observatory" });
}

async function change(path, body) {
  try {
    await source.post(path, body);
  } catch (e) {
    status(e.message);
    return;
  }
  if (!state.id && state.home === "alerts") overview();
}

function alertRow(a) {
  const open = a.scout ? () => showObject(a.scout) : a.id ? () => select(a.id) : null;
  return h("div", { class: a.new ? "alert new" : "alert" },
    h("p", {}, h("span", { class: "kind-tag" }, a.new ? `new · ${a.kind}` : a.kind), " ", a.text),
    open && h("button", { class: "go", onclick: open }, "open"));
}

function alertSettings(s) {
  const pick = (key, label, options) => h("label", { class: "setting" }, h("span", {}, label),
    h("select", { onchange: e => change("alerts/settings", { [key]: +e.target.value }) },
      [...new Map([...options, [s[key], options.find(o => o[0] === s[key])?.[1] ?? String(s[key])]])].sort((a, b) => a[0] - b[0])
        .map(([v, text]) => h("option", { value: v, selected: v === s[key] }, text))));
  return h("section", {}, h("h2", {}, "Alert me about"),
    pick("scout_rating", "New objects rated at least", [[0, "0 (all)"], [1, "1"], [2, "2"], [3, "3"], [4, "4"]]),
    pick("approach_ld", "Asteroids passing within", [0.5, 1, 2, 5, 10].map(v => [v, `${v} lunar distance${v > 1 ? "s" : ""}`])),
    pick("approach_days", "…in the next", [7, 30, 60, 90].map(v => [v, `${v} days`])),
    pick("palermo", "Impact risk list, Palermo from", [[-1, "−1 (serious)"], [-2, "−2 (worth watching)"], [-3, "−3"], [-4, "−4 (most)"]]),
    h("p", { class: "note" }, "The Palermo scale compares an object's risk with the everyday background: 0 equals it, −2 is a hundredth of it. Anything rated 1 or more on the Torino scale is always included."));
}

function watchList(list) {
  return h("section", {}, h("h2", {}, "Watched for occultations"),
    list.length ? table(["Body", "Stars, distance", "Last searched", ""], list.map(w => [
      { id: w.id, text: w.name }, `mag ${w.gmax}, ${w.near_km} km`,
      w.searching ? "searching now…" : w.error ? `failed: ${w.error}` : w.computed ? ago(w.computed) : "waiting",
      { action: () => change("alerts/unwatch", { id: w.id }), label: "remove", title: `Stop watching ${w.name}` }]))
    : h("p", { class: "note" }, "None yet. Pick an asteroid or moon, open Predict, find its occultations, then press “Watch this body”."));
}

function deliverySection(sending) {
  const note = h("span", { class: "note" });
  const browser = !("Notification" in window) ? h("p", { class: "note" }, "This browser cannot show notifications.")
    : Notification.permission === "granted" ? h("p", { class: "note" }, "Browser notifications are on while this page is open.")
    : h("button", { onclick: async () => { await Notification.requestPermission(); overview(); } }, "Turn on browser notifications");
  const elsewhere = sending.enabled
    ? h("div", { class: "row" }, h("span", { class: "note" }, `Also sent by ${sending.channels.join(", ")} while the app runs.`),
      h("button", { onclick: async () => {
        note.textContent = "Sending…";
        try {
          const r = await source.post("alerts/test", {});
          note.textContent = r.failed.length ? `Not sent by ${r.failed.join(", ")}.` : `Sent by ${r.delivered.join(", ")}.`;
        } catch (e) { note.textContent = e.message; }
      } }, "Send a test"), note)
    : h("p", { class: "note" }, "To get them by Telegram, Discord or email as well, start the app with --send-alerts after setting up a channel; the README in the observatory folder says how.");
  return h("section", {}, h("h2", {}, "How you hear about them"), browser, elsewhere);
}

async function showAlerts(token) {
  const d = await get("alerts");
  if (token !== state.token) return;
  showUnread(0);
  notify(d.alerts);
  $("#content").replaceChildren(
    h("section", {}, d.problems.map(p => h("p", { class: "note warn" }, p)),
      d.alerts.length ? d.alerts.map(alertRow) : h("p", { class: "note" }, "Nothing meets your limits just now.")),
    watchList(d.watch), alertSettings(d.settings), deliverySection(d.sending), freshness(d));
  const unread = d.alerts.filter(a => a.new).map(a => a.key);
  if (unread.length) source.post("alerts/read", { keys: unread }).catch(() => {});
  if (d.watch.some(w => w.searching)) setTimeout(() => {
    if (token === state.token && !$("#content").contains(document.activeElement)) overview();
  }, 15000);
}

// the count on the Alerts tab, and notifications, while the page is open
async function checkAlerts() {
  if (source.snapshot) return;
  try {
    const d = await get("alerts");
    notify(d.alerts);
    showUnread(!state.id && !state.scout && state.home === "alerts" ? 0 : d.unread);
  } catch { /* the screen itself reports what is wrong */ }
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
    if (state.scout) return;              // a cloud stays as it is until reopened
    if (!state.id && state.home === "alerts") return;   // refreshed by checkAlerts and on opening
    if (!state.id) await HOME[state.home].show(token);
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
$("#home").onclick = () => overview("coming");
$("#panel-toggle").onclick = () => {
  const closed = $("#panel").classList.toggle("closed");
  $("#panel-toggle").setAttribute("aria-expanded", String(!closed));
};
for (const b of $("#tabs").children) b.onclick = () => setTab(b.dataset.tab);
for (const b of $("#home-tabs").children) b.onclick = () => overview(b.dataset.home);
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
    checkAlerts();
    setInterval(checkAlerts, 600e3);
  } catch (e) {
    status(`Could not start: ${e.message}`);
  }
}

window.observatory = { select, view, state, goTo, setTab, tFromUnix };
start();
