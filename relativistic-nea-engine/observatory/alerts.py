"""Alerts in the app: JPL's impact risk list, newly spotted objects, close
approaches and occultations of watched bodies, judged by the user's own limits.

The list, the limits and the watch list stay in data/observatory/alerts/. An
alert leaves this computer only when the app was started with --send-alerts and
a channel is set up in the environment, as for analysis/alert_bot_daemon.py."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone

from . import ROOT, actions, bodies, jobs, jpl, net, scout

sys.path.insert(0, str(ROOT / "analysis"))
import alert_bot_daemon as bot  # noqa: E402

DIR = net.CACHE / "alerts"
# Palermo -2 is where JPL and ESA say an entry starts to merit careful monitoring
DEFAULTS = {"palermo": -2.0, "scout_rating": 2, "approach_ld": 1.0, "approach_days": 30}
LIMITS = {"palermo": (-6.0, 2.0), "scout_rating": (0, 4), "approach_ld": (0.05, 20.0), "approach_days": (1, 90)}
SCOUT_FRESH_DAYS = 4           # an unconfirmed object not updated for longer is old news
WATCH_AGE_S = 7 * 86400        # then search again
RETRY_S = 6 * 3600             # after a search that failed
AHEAD_DAYS = 45                # how far ahead an occultation is announced
MAX_WATCHED = 5
_lock = threading.RLock()
sending = False                # set by start_sender()


# ----------------------------------------------------------------------- state
def load() -> dict:
    path = DIR / "state.json"
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        state = {}
    state["settings"] = DEFAULTS | {k: v for k, v in state.get("settings", {}).items() if k in DEFAULTS}
    for key, empty in (("watch", []), ("seen", {}), ("read", []), ("sent", {})):
        state.setdefault(key, empty)
    return state


def save(state: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    temporary = DIR / "state.tmp"
    temporary.write_text(json.dumps(state, indent=1))
    temporary.replace(DIR / "state.json")


def change_settings(changes: dict) -> dict:
    with _lock:
        state = load()
        for key, value in changes.items():
            if key not in DEFAULTS:
                raise ValueError(f"unknown setting {key!r}")
            value = type(DEFAULTS[key])(float(value))
            low, high = LIMITS[key]
            if not low <= value <= high:
                raise ValueError(f"{key} must be between {low:g} and {high:g}")
            state["settings"][key] = value
        save(state)
        return state["settings"]


def mark_read(keys: list[str]) -> None:
    with _lock:
        state = load()
        state["read"] = sorted((set(state["read"]) | set(map(str, keys))) & set(state["seen"]))
        save(state)


def watch(ident: str, options: dict) -> None:
    """Search this body's occultations again every week, with these settings."""
    bodies.parse(ident)
    checked = actions.occultation_options(options | {"months": 3})
    with _lock:
        state = load()
        others = [w for w in state["watch"] if w["id"] != ident]
        if len(others) >= MAX_WATCHED:
            raise ValueError(f"at most {MAX_WATCHED} bodies can be watched; remove one first")
        entry = {k: checked[k] for k in ("gmax", "near_km", "lat", "lon", "height")}
        state["watch"] = others + [entry | {"id": ident, "name": str(options.get("name") or ident)[:80]}]
        save(state)


def unwatch(ident: str) -> None:
    with _lock:
        state = load()
        state["watch"] = [w for w in state["watch"] if w["id"] != ident]
        save(state)


# --------------------------------------------------------------------- sources
def sentry(settings: dict) -> list[dict]:
    """Entries at or above the chosen Palermo value, and any rated 1 or more on the Torino scale."""
    out = []
    for r in sorted(jpl.sentry().get("data", []), key=lambda r: -float(r["ps_cum"])):
        torino = int(r.get("ts_max") or 0)
        if float(r["ps_cum"]) < settings["palermo"] and torino < 1:
            continue
        first, _, last = r["range"].partition("-")
        years = f"in {first}" if first == last else f"between {first} and {last}"
        out.append({"key": f"sentry:{r['des']}", "value": float(r["ip"]), "kind": "impact risk", "id": f"sb:{r['des']}",
                    "text": f"Impact risk list: {r['fullname'].strip()}, {float(r['ip']):.1e} chance of hitting "
                            f"{years} (Palermo {float(r['ps_cum']):+.2f}, Torino {torino})."})
    return out


def newly_spotted(settings: dict, now: datetime | None = None) -> list[dict]:
    now = now or datetime.now(timezone.utc)
    out = []
    for s in scout.objects():
        if s["rating"] is None or s["rating"] < settings["scout_rating"] or not s["updated"]:
            continue
        updated = datetime.strptime(s["updated"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        if (now - updated).total_seconds() > SCOUT_FRESH_DAYS * 86400:
            continue
        passing = "" if s["ld"] is None else f", closest pass {s['ld']:g} lunar distances"
        out.append({"key": f"scout:{s['name']}", "value": float(s["rating"]), "kind": "new object", "scout": s["name"],
                    "text": f"New object {s['name']}: impact rating {s['rating']} of 4{passing}, "
                            f"{s['observations']} observations, updated {s['updated']} UTC. Not yet confirmed."})
    return out


def approaches(settings: dict) -> list[dict]:
    rows = jpl.close_approaches(**{"date-min": "now", "date-max": f"+{settings['approach_days']}",
                                   "dist-max": f"{settings['approach_ld']:g}LD", "fullname": "true"})
    return [{"key": f"cad:{a['des']}:{a['cd'][:11]}", "value": 1.0, "kind": "close approach", "id": f"sb:{a['des']}",
             "text": f"{a['fullname'].strip()} passes {float(a['dist']) * jpl.AU_KM / 384400:.2f} lunar distances from "
                     f"Earth on {a['cd']} TDB ({actions._size(a.get('h'))} across)."} for a in rows]


def occultation_events(entry: dict, result: dict, now: float) -> list[dict]:
    """Events near the watched site in the next AHEAD_DAYS days."""
    out = []
    for e in result["near"]:
        if not -0.05 <= e["t"] - now <= AHEAD_DAYS:
            continue
        at = e["at_site"]
        where = ("your site is on the predicted shadow" if at["covered"]
                 else f"the shadow passes about {at['ground_km']:,.0f} km from your site")
        odds = "" if at["chance"] is None else f" (chance at your spot {at['chance']:.0%})"
        out.append({"key": f"occ:{entry['id']}:{e['star']}:{at['utc'][:10]}", "value": 1.0, "kind": "occultation",
                    "id": entry["id"],
                    "text": f"{result['name']} covers a magnitude {e['g']:.1f} star on {at['utc'][:16].replace('T', ' ')} "
                            f"UTC: {where}{odds}."})
    return out


# ----------------------------------------------------------------------- watch
def _search(entry: dict) -> dict | None:
    """The latest finished search for a watched body, starting a new one when it
    is over a week old. Changes `entry`."""
    now = time.time()
    pending = entry.get("pending")
    if pending:
        if jobs.stored("occultation", entry["id"], pending):
            entry["params"] = entry.pop("pending")
            entry.pop("error", None)
        else:
            try:
                job = jobs.status(jobs.key_for("occultation", entry["id"], pending))
            except (KeyError, OSError):            # the app was restarted, or the saved result removed
                jobs.submit("occultation", entry["id"], pending)
            else:
                if job["status"] == "error":
                    entry.update(error=job["message"], failed=now)
                    entry.pop("pending")
    result = jobs.stored("occultation", entry["id"], entry["params"]) if entry.get("params") else None
    stale = result is None or now - result["computed"] > WATCH_AGE_S
    if stale and not entry.get("pending") and now - entry.get("failed", 0) > RETRY_S:
        params = actions.occultation_options({k: entry[k] for k in ("gmax", "near_km", "lat", "lon", "height")}
                                             | {"months": 3})
        entry["pending"] = params
        jobs.submit("occultation", entry["id"], params)
    return result


def _watched(state: dict) -> tuple[list[dict], list[dict]]:
    found, status = [], []
    now = bodies.now_tdb()
    for entry in state["watch"]:
        result = _search(entry)
        if result:
            found += occultation_events(entry, result, now)
        status.append({"id": entry["id"], "name": entry["name"], "gmax": entry["gmax"], "near_km": entry["near_km"],
                       "searching": bool(entry.get("pending")), "error": entry.get("error"),
                       "computed": result and result["computed"]})
    return found, status


# ----------------------------------------------------------------------- check
ORDER = {"new object": 0, "occultation": 1, "close approach": 2, "impact risk": 3}


def check() -> dict:
    with _lock:
        state = load()
        watched, status = _watched(state)
        save(state)                                 # keep track of the searches just started
    found, problems = list(watched), []
    for name, source in (("New objects", newly_spotted), ("Close approaches", approaches), ("The impact risk list", sentry)):
        try:
            found += source(state["settings"])
        except (net.UpstreamError, OSError, ValueError, KeyError) as e:
            problems.append(f"{name} could not be read just now ({type(e).__name__}).")
    with _lock:
        state = load()
        now = time.time()
        for a in found:
            state["seen"].setdefault(a["key"], now)
        keep = {a["key"] for a in found}
        state["seen"] = {k: v for k, v in state["seen"].items() if k in keep or now - v < 90 * 86400}
        state["read"] = [k for k in state["read"] if k in state["seen"]]
        save(state)
    for a in found:
        a["new"] = a["key"] not in state["read"]
    found.sort(key=lambda a: (not a["new"], ORDER[a["kind"]]))
    return {"alerts": found, "unread": sum(a["new"] for a in found), "problems": problems,
            "settings": state["settings"], "watch": status,
            "sending": {"enabled": sending, "channels": bot.configured(os.environ)}}


# --------------------------------------------------------------------- sending
def deliver(text: str, env=os.environ) -> tuple[list[str], list[str]]:
    """Send one message to every configured channel; names only, never settings."""
    delivered, failed = [], []
    for name in bot.configured(env):
        try:
            bot.CHANNELS[name][1](text, env)
            delivered.append(name)
        except Exception as e:                      # one broken channel must not stop the others
            failed.append(f"{name} ({type(e).__name__})")
    return delivered, failed


def send_new(found: list[dict], env=os.environ) -> int:
    """Send what has not been sent before (or has at least doubled in weight)."""
    with _lock:
        new = bot.fresh(found, load()["sent"])
    sent = {}
    for i in range(0, len(new), 10):
        chunk = new[i:i + 10]
        delivered, failed = deliver("\n".join(a["text"] for a in chunk), env)
        for f in failed:
            print(f"warning: alert not sent by {f}", file=sys.stderr)
        if delivered:                               # otherwise try again next time
            sent.update({a["key"]: a["value"] for a in chunk})
    if sent:
        with _lock:
            state = load()
            state["sent"].update(sent)
            save(state)
    return len(sent)


def test_message() -> dict:
    if not sending:
        raise ValueError("start the app with --send-alerts to send messages")
    delivered, failed = deliver("Test message from Observatory. Alerts will arrive here.")
    return {"delivered": delivered, "failed": failed}


def start_sender(interval: float = 3600.0) -> list[str]:
    """Check every hour in the background and send what is new."""
    global sending
    channels = bot.configured(os.environ)
    if not channels:
        raise SystemExit("--send-alerts needs a channel in the environment; see observatory/README.md")
    sending = True

    def loop():
        while True:
            try:
                send_new(check()["alerts"])
            except Exception as e:                  # keep checking
                print(f"warning: alert check failed: {type(e).__name__}", file=sys.stderr)
            time.sleep(interval)

    threading.Thread(target=loop, daemon=True).start()
    return channels
