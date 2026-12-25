// Where the viewer gets its data: the local Python server. (The hosted snapshot
// replaces this file with one that reads saved answers.)
async function request(url, options) {
  let r;
  try {
    r = await fetch(url, options);
  } catch {
    throw new Error("The observatory server is not reachable. Is it still running?");
  }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `request failed (${r.status})`);
  return body;
}

export const source = {
  get(path, params) {
    const q = params ? "?" + new URLSearchParams(params) : "";
    return request(`api/${path}${q}`);
  },

  post(path, body) {
    return request(`api/${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  },

  async job(kind, id, onProgress, options) {
    const { key } = await request("api/job", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, id, options }) });
    for (;;) {
      const s = await request(`api/job?key=${key}`);
      if (s.status === "done") return s.result;
      if (s.status === "error") throw new Error(s.message);
      onProgress(s);
      await new Promise(resolve => setTimeout(resolve, 800));
    }
  },

  hasResult: () => false,
  privacy: "Your location stays on this computer except that, rounded to about 1 km, it is sent to JPL Horizons to compute the view. Without it, Greenwich is used.",
  banner: "",
  searchHint: "",
  quickPicks: [["planet:399", "Earth"], ["moon:301", "Moon"], ["planet:499", "Mars"], ["planet:599", "Jupiter"], ["planet:699", "Saturn"],
    ["sb:99942", "Apophis"], ["sb:1P", "Halley"], ["sc:-31", "Voyager 1"], ["sc:-170", "Webb"], ["star:hip32349", "Sirius"],
    ["star:hip70890", "Proxima"], ["exo:TRAPPIST-1", "TRAPPIST-1"]],
};
