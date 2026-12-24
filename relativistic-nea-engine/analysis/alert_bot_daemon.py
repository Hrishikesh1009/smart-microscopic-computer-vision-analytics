#!/usr/bin/env python3
"""Alert bot (blueprint section 12.3): Telegram, Discord and email.

Sources
  * JPL Sentry: cumulative impact probability at or above a threshold.
  * JPL Scout: unconfirmed objects whose impact rating is at or above a level.
  * The occultation solver: predicted shadows that cross the observer's site.

Nothing is sent unless --send is given; without it the messages are printed.
Channels are read from the environment, never from the repository:

    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
    DISCORD_WEBHOOK_URL
    SMTP_HOST, SMTP_PORT (587), SMTP_USER, SMTP_PASSWORD,
    ALERT_EMAIL_FROM, ALERT_EMAIL_TO

    python analysis/alert_bot_daemon.py --once
    python analysis/occultation_solver.py --observer -17.879 28.761 2396 --near-km 5 --out outputs/near.json
    python analysis/alert_bot_daemon.py --occultations outputs/near.json --send --interval 3600
"""
from __future__ import annotations

import argparse
import json
import os
import smtplib
import sys
import time
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from nea_engine import ingest  # noqa: E402


# --------------------------------------------------------------------- sources
def sentry_alerts(min_ip: float, fetch=ingest.fetch_sentry) -> list[dict]:
    rows = fetch().get("data", [])
    out = []
    for r in sorted(rows, key=lambda r: -float(r["ip"])):
        ip = float(r["ip"])
        if ip < min_ip:
            continue
        out.append({"key": f"sentry:{r['des']}", "value": ip,
                    "text": f"Sentry: {r['fullname'].strip()} cumulative impact probability {ip:.2e} "
                            f"({r['range']}, Palermo {float(r['ps_cum']):+.2f}, Torino {r.get('ts_max') or 0})"})
    return out


def scout_alerts(min_rating: int, fetch=ingest.fetch_scout) -> list[dict]:
    out = []
    for r in fetch().get("data", []):
        rating = r.get("rating")
        if rating is None or int(rating) < min_rating:
            continue
        out.append({"key": f"scout:{r['objectName']}", "value": float(rating),
                    "text": f"Scout: unconfirmed object {r['objectName']} has impact rating {rating} of 4 "
                            f"(H {r.get('H')}, {r.get('nObs')} observations over {r.get('arc')} days, "
                            f"V {r.get('Vmag')}); follow-up observations are needed"})
    return out


def occultation_alerts(path: Path, sigmas: float = 3.0, days_ahead: float = 45.0,
                       now: datetime | None = None) -> list[dict]:
    """Events from the solver's --observer output whose shadow (plus `sigmas`
    position uncertainty) covers the site."""
    data = json.loads(path.read_text())
    if "observer_events" not in data:
        raise SystemExit(f"{path} has no observer_events; run occultation_solver.py with --observer")
    site = data["observer_site"]
    now = now or datetime.now(timezone.utc)
    out = []
    for e in data["observer_events"]:
        contact = e["observer"]
        when = datetime.fromisoformat(contact["closest_utc"].replace("Z", "+00:00"))
        ahead = (when - now).total_seconds() / 86400.0
        reach = e["shadow_half_width_km"] + sigmas * e.get("cross_track_sigma_km", 0.0)
        if not (-0.01 <= ahead <= days_ahead) or contact["miss_km"] > reach:
            continue
        chance = ("on the predicted shadow" if contact["occulted"]
                  else f"{contact['miss_km']:.2f} km from the predicted centre")
        out.append({"key": f"occ:{data['target']}:{e['star_source_id']}:{contact['closest_utc'][:10]}",
                    "value": 1.0,
                    "text": f"Occultation: ({data['target']}) covers Gaia DR4 {e['star_source_id']} "
                            f"(G {e['g_mag']:.1f}) at {contact['closest_utc']} from "
                            f"lat {site['lat_deg']:.4f}, lon {site['lon_deg']:.4f}; {chance}, "
                            f"at most {1000 * 2 * e['shadow_half_width_km'] / contact['speed_km_s']:.0f} ms"})
    return out


# -------------------------------------------------------------------- channels
def send_telegram(text: str, env=os.environ) -> None:
    base = env.get("TELEGRAM_API_BASE", "https://api.telegram.org")
    r = requests.post(f"{base}/bot{env['TELEGRAM_BOT_TOKEN']}/sendMessage",
                      json={"chat_id": env["TELEGRAM_CHAT_ID"], "text": text[:4096]}, timeout=30)
    if r.status_code >= 300:   # never echo the URL: it contains the token
        raise RuntimeError(f"Telegram returned HTTP {r.status_code}")


def send_discord(text: str, env=os.environ) -> None:
    r = requests.post(env["DISCORD_WEBHOOK_URL"], json={"content": text[:2000], "allowed_mentions": {"parse": []}},
                      timeout=30)
    if r.status_code >= 300:
        raise RuntimeError(f"Discord returned HTTP {r.status_code}")


def send_email(text: str, env=os.environ) -> None:
    msg = EmailMessage()
    msg["Subject"] = "Near-Earth object alert"
    msg["From"] = env.get("ALERT_EMAIL_FROM") or env["SMTP_USER"]
    msg["To"] = env["ALERT_EMAIL_TO"]
    msg.set_content(text)
    with smtplib.SMTP(env["SMTP_HOST"], int(env.get("SMTP_PORT", 587)), timeout=30) as smtp:
        if env.get("SMTP_STARTTLS", "1") != "0":
            smtp.starttls()
        if env.get("SMTP_USER"):
            smtp.login(env["SMTP_USER"], env["SMTP_PASSWORD"])
        smtp.send_message(msg)


CHANNELS = {"telegram": (("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"), send_telegram),
            "discord": (("DISCORD_WEBHOOK_URL",), send_discord),
            "email": (("SMTP_HOST", "ALERT_EMAIL_TO"), send_email)}


def configured(env=os.environ) -> list[str]:
    return [name for name, (keys, _) in CHANNELS.items() if all(env.get(k) for k in keys)]


# ----------------------------------------------------------------------- daemon
def fresh(alerts: list[dict], state: dict) -> list[dict]:
    """New alerts, and known ones whose value at least doubled."""
    return [a for a in alerts if a["key"] not in state or a["value"] >= 2.0 * state[a["key"]]]


def run_once(args, env=os.environ) -> int:
    alerts, problems = [], []
    for name, source in (("Sentry", lambda: sentry_alerts(args.min_impact_probability)),
                         ("Scout", lambda: scout_alerts(args.min_scout_rating)),
                         ("occultations", lambda: [a for p in args.occultations for a in occultation_alerts(p)])):
        try:
            alerts += source()
        except (requests.RequestException, OSError, ValueError, KeyError) as exc:
            problems.append(f"{name} could not be read: {type(exc).__name__}")
    state_path = args.state
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    new = fresh(alerts, state)
    for p in problems:
        print("warning:", p, file=sys.stderr)
    if not new:
        print(f"nothing new ({len(alerts)} items over the thresholds)")
        return 0
    text = "\n".join(a["text"] for a in new)
    if not args.send:
        print(f"DRY RUN, not sent. Channels configured: {', '.join(configured(env)) or 'none'}\n{text}")
        return len(new)
    channels = configured(env)
    if not channels:
        raise SystemExit("--send was given but no channel is configured (see --help)")
    delivered = []
    for name in channels:
        try:
            # one message per ten alerts keeps within the chat services' limits
            for i in range(0, len(new), 10):
                CHANNELS[name][1]("\n".join(a["text"] for a in new[i:i + 10]), env)
            delivered.append(name)
        except Exception as exc:  # one broken channel must not stop the others
            print(f"warning: {name} failed: {type(exc).__name__}", file=sys.stderr)
    if delivered:  # remember only what reached somebody, so failures are retried
        state.update({a["key"]: a["value"] for a in new})
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=1))
    print(f"sent {len(new)} alerts via {', '.join(delivered) or 'no channel'}")
    return len(new)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-impact-probability", type=float, default=1e-3)
    ap.add_argument("--min-scout-rating", type=int, default=2, help="Scout impact rating, 0 to 4")
    ap.add_argument("--occultations", type=Path, nargs="*", default=[])
    ap.add_argument("--state", type=Path, default=ROOT / "data/alert_state.json")
    ap.add_argument("--send", action="store_true", help="really send (default: print only)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=3600.0, help="seconds between checks")
    return ap


def main() -> None:
    args = parser().parse_args()
    while True:
        run_once(args)
        if args.once:
            return
        time.sleep(max(args.interval, 600.0))   # be polite to the JPL services


if __name__ == "__main__":
    main()
