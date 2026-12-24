# Relativistic NEA Ephemeris and Occultation Engine

Propagates near-Earth asteroids with relativistic N-body dynamics, fits their orbits from raw astrometry, models their thermal recoil, finds B-plane keyholes and stellar occultations, and renders the results. Built for 99942 Apophis and 101955 Bennu.

- [observatory/README.md](observatory/README.md): **the app**. Pick any body, then track, analyse, predict and check it for anomalies in 3-D (`python -m observatory`)
- [docs/BLUEPRINT.md](docs/BLUEPRINT.md): the specification (revised, with errata)
- [docs/VERIFICATION.md](docs/VERIFICATION.md): what was measured, what passed, what did not

This directory is self-contained. It does not depend on the rest of the repository.

## Install

System packages (Debian or Ubuntu):

```bash
sudo apt install g++ cmake ninja-build liberfa-dev python3-dev ffmpeg
```

Python and the C++ core:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cmake -S . -B build -G Ninja && cmake --build build
export PYTHONPATH=$PWD/python
python -m nea_engine.daemon --once        # downloads kernels, EOP, astrometry, radar, shapes
```

Build options: `-DNEA_ENABLE_CUDA=ON` for the GPU kernels (needs the CUDA toolkit), `-DNEA_CUDA_EMULATE=ON` to test the kernel code on a CPU.

## Run

| Step | Command |
|---|---|
| Ten-year residuals against Horizons | `python scripts/validate_horizons.py` |
| Orbit determination (least squares) | `python scripts/run_orbit_determination.py --target 99942` |
| Orbit determination (unscented filter) | `python analysis/ukf_orbit.py --target 99942` |
| Four-stage anomaly engine | `python analysis/anomaly_engine.py --target 99942` |
| Signal-injection tests | `python scripts/run_anomaly_validation.py` |
| Thermal model and Yarkovsky | `python scripts/run_thermophysics.py` |
| Tidal spin and atmospheric entry | `python scripts/run_spin_and_entry.py` |
| B-plane keyholes | `python scripts/run_keyholes.py` |
| Impact probability against Sentry, with airburst modelling of the impactors | `python scripts/validate_sentry.py` |
| Occultations for six months | `python analysis/occultation_solver.py --target 99942 --start 2027-01-01` |
| Occultation prediction check | `python scripts/validate_occultations.py` |
| Deflection and porkchop | `python scripts/run_deflection.py` |
| Neural thermal surrogate | `python analysis/pinn_thermal_surrogate.py` |
| Synthetic lightcurves and radar | `python analysis/synthetic_obs_gen.py` |
| Export to HDF5 and VTK | `python viz/export_vtk_hdf5.py` |
| 4K flyby video | `python viz/render_pipeline.py --scene flyby` |
| Occultation animation | `python viz/occultation_map_anim.py` |
| Covariance collapse | `python viz/covariance_collapse.py` |
| 4K demo reel (after the two animations and the 4K stills) | `python viz/demo_reel.py` |
| Dashboard | `python viz/mission_control_cesium/build_data.py` then `python viz/mission_control_cesium/serve.py` |
| Telescope plan | `python viz/telescope_pointing.py --site LON LAT HEIGHT_M` |
| Alerts (dry run) | `python analysis/alert_bot_daemon.py --once` |
| Tests | `python -m pytest tests` |

Every script has `--help`.

## Alerts and telescope control

Nothing is sent and no mount moves unless you add `--send`.

The alert bot reads its channels from the environment: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `DISCORD_WEBHOOK_URL`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL_FROM`, `ALERT_EMAIL_TO`. Keep these out of the repository.

For occultation alerts at your site:

```bash
python analysis/occultation_solver.py --observer LON LAT HEIGHT_M --out outputs/my_site.json
python analysis/alert_bot_daemon.py --occultations outputs/my_site.json
```

Before using a real mount, read the safety rules in section 12.5 of the blueprint and test against a simulator. ASCOM rate signs have been tested only against a mock server.

## Data sources and credit

JPL (DE441, SB441-N16, Horizons, SBDB, Sentry, Scout, radar astrometry), Minor Planet Center, IERS and USNO, ESA Gaia, [DAMIT](https://damit.cuni.cz) shape and lightcurve data (CC BY 4.0), OSIRIS-REx shape model (NASA PDS / NAIF), NASA Blue Marble. Downloaded data are not committed.
