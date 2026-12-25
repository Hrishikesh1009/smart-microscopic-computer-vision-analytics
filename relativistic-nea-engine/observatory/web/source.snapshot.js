// Where the read-only snapshot gets its data: answers saved from the local app by
// ../snapshot.py. It is published as source.js and offers the same interface.
const index = await (await fetch("data/index.json")).json();

const J2000_UNIX = 10957.5 * 86400, TDB_MINUS_UTC = 69.184;
const MISSING = "Not in this snapshot. The full app can look up any body and date.";
const cache = new Map();

async function load({ file, record }) {
  if (!cache.has(file)) {
    cache.set(file, fetch(`data/${file}`).then(r => {
      if (!r.ok) throw new Error(`Could not load the saved data (${r.status}).`);
      return r.json();
    }));
  }
  let body;
  try {
    body = (await cache.get(file))[record];
  } catch (e) {
    cache.delete(file);
    throw e;
  }
  if (body.error) throw new Error(body.error);
  return body;
}

const nearest = (list, t) => list.reduce((a, b) => Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a);

export const source = {
  snapshot: true,
  fixedSite: true,
  start: index.start,
  range: index.range,
  moments: index.moments,

  async get(path, params = {}) {
    if (path === "search") {
      const q = params.q.toLowerCase();
      const results = Object.entries(index.names).filter(([, b]) => b.name.toLowerCase().includes(q))
        .slice(0, 12).map(([id, b]) => ({ id, ...b }));
      return { results, unavailable: [] };
    }
    const t = path === "track" ? (Number(params.unix) + TDB_MINUS_UTC - J2000_UNIX) / 86400 : Number(params.t ?? index.start);
    const list = index.entries[path]?.[(path === "shape" ? params.name : params.id) ?? ""];
    if (!list) throw new Error(MISSING);
    const hit = nearest(list, t);
    const body = await load(hit);
    return path === "solar" ? { ...body, centre: hit.t } : body;
  },

  async job(kind, id) {
    const saved = index.jobs[`${kind}|${id}`];
    if (!saved) throw new Error(MISSING);
    return load(saved);
  },

  hasResult: (kind, id) => Boolean(index.jobs[`${kind}|${id}`]),
  has: id => id in index.names,

  // planets are interpolated from JPL over the whole range; the rest only near saved dates
  note(t) {
    const near = [index.start, ...index.moments.map(m => m.t)].some(x => Math.abs(x - t) < 3);
    return near ? "" : "Snapshot: away from its saved dates, moons and spacecraft are only approximate.";
  },

  privacy: "This snapshot uses Greenwich as the observing site, at the saved dates. The full app can use your location.",
  banner: `Read-only snapshot saved ${index.captured}.`,
  searchHint: MISSING,
  quickPicks: index.quickPicks,
};
