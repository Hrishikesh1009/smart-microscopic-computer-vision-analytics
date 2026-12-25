# Observatory

Pick a body, then **track** it in your sky, **analyse** it, **predict** what it will do and check it for **anomalies**, with a to-scale 3-D view. It runs on your own computer and uses the engine in this directory.

## Run it

Built and tested on Linux. On Windows, use WSL (Ubuntu); macOS is untested. On Ubuntu or WSL:

```bash
sudo apt install g++ cmake ninja-build liberfa-dev python3-dev python3-venv
git clone -b claude/nice-pasteur-rbesyd https://github.com/Hrishikesh1009/smart-microscopic-computer-vision-analytics.git
cd smart-microscopic-computer-vision-analytics/relativistic-nea-engine
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cmake -S . -B build -G Ninja && cmake --build build
python -m observatory
```

It opens `http://127.0.0.1:8000`. Next time, only `. .venv/bin/activate && python -m observatory` is needed. Options: `--port 8080`, `--no-browser`.

It needs an internet connection. The first start downloads about 20 MB of ephemeris and Earth-orientation data and takes a minute or so; maps, shape models and catalogue entries are downloaded when first shown and cached in `data/`.

JPL's [fair-use policy](https://ssd-api.jpl.nasa.gov/doc/index.php) allows one API request at a time, which the app does, and asks automated clients to give contact details. To send yours with each request, start it as `NEA_CONTACT=you@example.com python -m observatory`. Nothing about you is sent unless you set it, apart from a location you enter for tracking.

## Live data

While the clock shows **now**, the open panel updates once a minute, and every panel built from downloaded data says how old that data is. Downloads are reused for these periods:

| Data | Fetched again after |
|---|---|
| Antennas in contact (NASA Deep Space Network) | 10 seconds |
| Close approaches, impact risk, fireballs, small-body orbits, telescope observations, your sky view | 1 hour |
| Trajectories | 6 hours |
| Exoplanet archive | 1 day |
| Star catalogues, maps, data sheets | a week or more; they are fixed releases |

The antenna list is what NASA's antennas report they are doing. It comes from the feed behind "DSN Now", which NASA does not document for other programs, so it may stop working. Everything else is calculated from orbits and catalogues fitted to earlier measurements: current, but not a live signal from the object.

If a service cannot be reached, the app serves its last copy, says so on the panel and waits five minutes before trying again.

## A read-only copy for sharing

With the app running, `python observatory/snapshot.py OUTPUT_DIR` saves a static copy that any web host can serve:
the planets, the major moons and the quick-pick bodies, at the day it is made and at Apophis's 2029 pass, seen from
Greenwich. It cannot look up other bodies or compute anything new, and moons and spacecraft are only approximate away
from those two dates.

## Choose a body

Type in the search box, click a body in the view, or use the buttons under the search box.

| Kind | How bodies are found | Examples |
|---|---|---|
| Sun, planets, major moons | built in | Mars, Europa, Titan |
| Other moons | JPL Horizons | small satellites of the giant planets |
| Asteroids and comets | any entry in JPL's Small-Body Database | Apophis, 433, 2024 YR4, 1P/Halley, 3I |
| Spacecraft | any with a JPL Horizons trajectory | Voyager 1, Webb, Juno, ISS |
| Stars | IAU proper names, Hipparcos number, Gaia DR3 | Sirius, HIP 70890 |
| Planet systems | NASA Exoplanet Archive | TRAPPIST-1, 51 Peg |

## What each tab does

| Body | Analyse | Track | Predict | Anomaly |
|---|---|---|---|---|
| Planets and our Moon | size, mass, rotation, orbit, current distance | altitude, direction, rise and set | oppositions, conjunctions, elongations, eclipses | no |
| Other moons | size, orbit | yes | no | no |
| Asteroids | orbit, physical data, impact risk | yes | close approaches, engine re-integration, 1,000-orbit Monte Carlo | 4-stage pipeline on telescope observations |
| Comets | orbit, physical data | yes | as for asteroids | the non-gravity accelerations JPL fits |
| Spacecraft | orbit and distance | yes | from JPL's trajectory | no |
| Stars | distance, motion, brightness | yes | drift across the sky, closest pass to the Sun | unseen-companion indicators |
| Planet systems | star and planet properties | yes | transits | flags in the archive |

There is no anomaly test for planets, moons or spacecraft: their ephemerides are fitted to ranging and tracking data this app does not hold, so there is nothing independent to test them against.

**Track** uses Greenwich until you enter a location. Your location is rounded to two decimals (about 1 km) and sent to JPL Horizons to compute the view.

## How accurate it is

Positions come from JPL (DE441 and Horizons), star positions from ESA Gaia DR3 and Hipparcos, and body sizes and rotation from the IAU values in NAIF `pck00011`. Measured on 24 December 2026:

| Check | Result |
|---|---|
| Which face of each planet and the Moon is turned to Earth, against Horizons | longitude within 0.01° (Earth 0.09°, an approximate IAU model) |
| Drawn position between samples, Apophis within 3 days of its 2029 flyby | within 1.3 km |
| The same for ISS, Webb and Juno | within 0.27 km, 0.04 km and 0.16 km |
| This engine re-integrating Apophis for 10 years, against JPL | under 1 km before the 2029 flyby, up to about 3,000 km after it |
| Monte Carlo, 1,000 Apophis orbits | 2029 distance 38,011 km (38,009 to 38,013), no impacts; JPL gives 38,011 km |
| Anomaly pipeline, Apophis | 9,409 of 9,576 observations used; orbit 162 m from JPL's; sunlight-recoil term −2.897 ± 0.015 × 10⁻¹⁴ au/day² (JPL −2.901 × 10⁻¹⁴) |

These measure how faithfully the app reproduces its sources and fits. They are not the uncertainty of the sources themselves.

A flag from the anomaly tab is a lead to check, not a discovery. Chance, a star-catalogue error or a timing error can produce one.

## What is simplified

- **Surface maps** exist for Mercury, Earth, the Moon, Mars and Jupiter. Other bodies are plain globes. Jupiter's clouds are as they were in December 2000, so the Great Red Spot is not at its current longitude.
- **Saturn's rings** are drawn at their real boundary radii and cast true shadows; their colour and opacity are approximate.
- **Shapes** are measured models only for Apophis (approximate) and Bennu. Other small bodies, including Halley, are spheres. Comet tails are not drawn.
- **Atmosphere glow and city lights** are illustrative. The direction of sunlight is true.
- **Planet systems** are face-on diagrams: orbit sizes and periods are measured, but orientations and appearance are not known.
- **Star motion** is a straight line, without the Galaxy's gravity. Radial velocity comes from Gaia DR3 only, so some bright stars, Sirius among them, have no closest-approach prediction.
- **Dates** run from 1990 to 2100. A spacecraft is not drawn outside the span of its JPL trajectory.
- **Enlarge bodies** is off by default, so everything is drawn at true size; a distant body is shown as a labelled dot.

## For developers

| File | Role |
|---|---|
| `server.py`, `jobs.py`, `worker.py` | local JSON API; heavy work in separate processes |
| `bodies.py`, `actions.py`, `smallbody.py` | the four tabs and the 3-D paths |
| `jpl.py`, `solar.py`, `stars.py`, `exo.py`, `events.py`, `dsn.py`, `net.py` | data sources, constants, events, caching |
| `web/` | three.js viewer, charts and panels |

The server listens on this computer only. `--host` can open it to your network; it has no password, so do that only on a network you trust.

Tests: `python -m pytest tests/test_observatory.py` (tests that need a data service are skipped when it cannot be reached).
