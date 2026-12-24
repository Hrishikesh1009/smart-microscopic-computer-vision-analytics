# Relativistic N-Body and Thermophysical Ephemeris Engine

**Master Technical Specification and Engineering Blueprint, Revision 3**

Targets: 99942 Apophis and 101955 Bennu. Validation baselines: JPL Horizons (DE441), JPL Sentry, Gaia DR4, DAMIT, and published values.

This revision is built on the 11-page blueprint, the second source document, which adds the energy watchdog, the four-stage anomaly engine and new gates for a five-phase roadmap. Every statement was checked against the implementation in this repository. Where the source was wrong, incomplete or not achievable, the text says so and section 15 lists the change. Measured results are in [VERIFICATION.md](VERIFICATION.md).

## Summary of Enhancements

**Structure**

- Restored what the source leaves unsaid: the daemon, bindings, build and tests in the repository layout, the deep boundary condition of the heat equation, and a measured status for every gate.
- Put the anomaly engine in its own section with the exact decision rules, which the source leaves open (how significant, how coherent, how many peers).
- Added achievable replacements for the gates that the data cannot meet.

**New in the 11-page source, now implemented**

| Feature | Implementation | Result |
|---|---|---|
| Brouwer-law energy watchdog with rollback | `src/watchdog.hpp` | No unresolved fault; repairs a deliberately coarse tolerance |
| Vereš weights and note-flag de-weighting | `python/nea_engine/weighting.py` | Bennu moves from 3σ to 1.4σ of JPL |
| Studentized rejection with hysteresis | `analysis/orbit_determination.cpp` | Converges for all targets |
| Two-tier routing and physical-signal search | `analysis/anomaly_engine.py` | 21 station-nights quarantined, 2 events escalated, no wobble, no outgassing |
| Signal-injection harness | `scripts/run_anomaly_validation.py` | Kick test passes; clock and wobble tests fail |

**Gaps closed by checking the source line by line**

| Source requirement | Now |
|---|---|
| Virtual impactors handed automatically to the airburst solver | `python/nea_engine/entry.py`, used by the impact-probability run |
| Zoomable 3-D Solar System view in the dashboard | Solar System tab |
| Shadow centre computed every 0.05 s | Set to 0.05 s |

**Technical corrections that change results**

| Topic | Source | This revision |
|---|---|---|
| Energy check | Conserve the asteroid's barycentric energy | Not conserved in a moving planetary field: compare the change with the work done |
| Clock-glitch gate | +2.5 s must be caught 100 % | 0.15σ on a typical night: undetectable |
| Wobble gate | Recover 5 mas | Below the 8.4 mas measurement limit of the whole data set |
| Studentized residual | `e / (σ √(1−h))` | Only for data inside the fit; rejected data need `(1+h)` or they never return |
| Periodogram | Post-fit residuals | Night means with station offsets removed, or a false 0.99 d signal appears |
| Stellar aberration | Apply it | Do **not** apply it (0.51″ rms without it, 15.6″ with it) |
| Radiation pressure | Negative sign | Positive, away from the Sun |
| IAS15 step control | `(ε / |b6|)^(1/7)`, not normalised | Pham–Rein–Spiegel (2024) timescale |
| Occultation star search | Stars within 2″ | Radius set by horizontal parallax |
| Fitted parameter | Thermal inertia Γ | Transverse acceleration A2 |

**Added insight**

- Sentry check with a listed object (2010 RF12): 10.8 % impact probability against Sentry's 10.2 % with JPL's orbit.
- A chronological occultation forecast: once earlier events are in the fit, later ones are predicted to hundredths of a second.
- Which quantity limits each product: spin phase for tides, orbit error for occultations, density and thermal inertia for Yarkovsky, astrometric noise for the anomaly gates.

## 1. Mission, scope and performance targets

The engine propagates near-Earth asteroids over decades, maps gravitational keyholes, predicts stellar occultations, and renders the results. It couples first post-Newtonian gravity, zonal harmonics, non-gravitational forces, a facet-by-facet thermal solver and measured Earth orientation.

| Metric | Target | Driver | Benchmark | Status |
|---|---|---|---|---|
| 10-year trajectory residual | < 50 m 3-D RMS | 1PN EIH, 16 main-belt asteroids, IAS15 | Horizons, `500@0`, ICRF | Met for Apophis when the initial state is fitted (21–29 m); not met for Bennu (166 m) |
| Non-gravitational sensitivity | 1×10⁻¹⁵ au/d² | Thermal recoil, radar | Radar-constrained A2 | Met: A2 formal σ is 2×10⁻¹⁶ au/d² |
| Keyhole resolution | < 10 m | LOV with 100k clones plus refinement | Sentry-II / Scout | Edges resolved to 5 m; Sentry probability reproduced for 2010 RF12 |
| Occultation track | < 100 m and < 0.1 s | Gaia DR4, IERS EOP | Observed chords | Chronological forecast: < 0.1 s for 5 of 7 events, < 100 m for 2 of 7 |
| Anomaly rejection | catch sensor faults, keep physics | Station-night routing | Signal injection | Kick passes; 2.5 s clock and 5 mas wobble are undetectable |

## 2. System architecture

```mermaid
flowchart LR
  A[1 Ingestion daemon<br/>MPC, JPL, IERS, Gaia, DAMIT] --> B[2 Orbit determination<br/>least squares and unscented filter]
  B --> C[3 C++20 IAS15 core<br/>1PN EIH, harmonics, 16 asteroids]
  C --> D[4 Thermophysics<br/>facet heat solver, recoil, YORP]
  D --> C
  B --> R[Anomaly engine<br/>weights, routing, discovery]
  R --> B
  W[Energy watchdog] --- C
  C --> E[5 Events<br/>B-plane keyholes, occultations]
  E --> F[6 Export<br/>HDF5 and VTK]
  F --> G[7 Rendering<br/>Blender, ParaView, Cartopy, FFmpeg]
  E --> H[Alerts, dashboard, telescope control]
```

All propagation is in the ICRF with origin at the Solar System Barycentre, with Barycentric Dynamical Time (TDB) as the independent variable. Distances are in au, velocities in au per day.

C++20 owns every inner loop; Python orchestrates data, analysis and rendering through pybind11. CUDA kernels exist for the two parallel workloads (facet heat columns and LOV clones) and have a CPU twin with identical physics.

### Repository layout

```text
relativistic-nea-engine/
├── include/nea/        headers: constants, ephemeris, forces, IAS15, propagator,
│                       time scales, mesh, thermal, orbit determination, keyholes
├── src/                eih_1pn.cpp, ias15.cpp, watchdog.hpp, timescales.cpp, ephemeris_spk.cpp,
│                       mesh.cpp, thermal_pde.cpp, thermal_pde.cu,
│                       rotational_tidal.cpp, srp_airburst.cpp, bindings.cpp
├── analysis/           orbit_determination.cpp, ukf_orbit.py, anomaly_engine.py, bplane_keyholes.{cpp,cu},
│                       deflection_lambert.cpp, occultation_solver.py,
│                       pinn_thermal_surrogate.py, synthetic_obs_gen.py, alert_bot_daemon.py
├── viz/                export_vtk_hdf5.py, blender_thermal_scene.py, hud_overlay.py,
│                       render_pipeline.py, paraview_thermal.py, occultation_map_anim.py,
│                       covariance_collapse.py, demo_reel.py, telescope_pointing.py,
│                       mission_control_cesium/
├── python/nea_engine/  ingestion, daemon, astrometry, weighting, debiasing, spin,
│                       thermophysics, keyholes
├── scripts/            one runnable script per verification gate
├── tests/              pytest suite, CUDA emulation shim
├── docs/               this blueprint and the verification report
└── outputs/            results (JSON, figures, videos)
```

## 3. Phase 1: data ingestion

No spacecraft stream public asteroid telemetry. Accuracy comes from fusing ground-based astrometry and radar with measured Earth orientation and archival catalogues.

| Feed | Source | Refresh | Used for |
|---|---|---|---|
| Earth orientation | `finals2000A.all` and `.daily` (USNO, IERS mirror as fallback) | daily | polar motion, UT1−UTC, dX, dY, LOD |
| Optical astrometry | MPC `get-obs`, ADES | daily | RA, Dec, rmsRA, rmsDec, station, catalogue |
| Observatory codes | MPC `obscodes` | monthly | parallax constants |
| Radar astrometry | JPL `sb_radar` | daily | round-trip delay, Doppler |
| Planets and asteroids | JPL SPK `de441.bsp`, `sb441-n16.bsp`, `header.441` | once | states and GM values |
| Reference trajectories | JPL Horizons API | on demand | validation |
| Orbit solutions | JPL SBDB | weekly | start values, comparison |
| Risk lists | JPL Sentry and Scout | on demand | alerts |
| Stars | Gaia DR4 (TAP, asynchronous) | cached per query | occultations |
| Shapes | DAMIT model 2509 tumbler (Apophis); OSIRIS-REx DSK (Bennu) | once | thermal, spin, photometry, silhouettes |
| Lightcurves | DAMIT export (CC BY 4.0) | once | photometry validation |
| Debiasing tables | JPL `debias_2018` | once | catalogue corrections |
| Earth texture | NASA Blue Marble Next Generation | once | rendering |

Requirements added in this revision:

- Cache every download; retry with back-off; one failed feed must not stop the others.
- The space-based and roving records in ADES need their own observer positions.
- Occultation-derived astrometry is tagged separately so it can be held out for validation.

### Mandatory perturbers

The Sun, the eight planets, the Moon (separate from the Earth), Pluto, and 16 main-belt asteroids: 1, 2, 3, 4, 7, 10, 15, 16, 31, 52, 65, 87, 88, 107, 511 and 704. These are exactly the set in JPL's `sb441-n16` kernel. GM values come from the DE441 header; all 27 match.

## 4. Phase 2: frames, time scales, forces and integration

### 4.1 Time and frames

- UTC → TAI → TT → TDB with ERFA (leap seconds, `eraDtdb`).
- ITRS → GCRS with the IAU 2006/2000A CIO-based model, the measured dX and dY offsets, Earth rotation angle from UT1, and polar motion.
- Geocentric observer states are added to the DE441 Earth.

### 4.2 Relativistic equations of motion

For a test particle *i*, with sums over the massive bodies *j*, β = γ = 1:

```text
a_i = Σ_j μ_j (r_j − r_i)/r_ij³ · { 1 − (4/c²) Σ_{k≠i} μ_k/r_ik − (1/c²) Σ_{k≠j} μ_k/r_jk
        + v_i²/c² + 2 v_j²/c² − (4/c²) v_i·v_j − (3/(2c²)) [ (r_i − r_j)·v_j / r_ij ]²
        + (1/(2c²)) (r_j − r_i)·a_j }
    + (1/c²) Σ_j (μ_j / r_ij³) [ (r_i − r_j)·(4 v_i − 3 v_j) ] (v_i − v_j)
    + (7/(2c²)) Σ_j μ_j a_j / r_ij
```

The perturbers' states and accelerations come from the ephemeris, so no fixed-point iteration is needed for a massless particle. The original text attributes the flyby errors partly to "frame-dragging"; the Einstein–Infeld–Hoffmann point-mass equations contain no spin term.

### 4.3 Other accelerations

| Term | Model |
|---|---|
| Oblateness | J2 of Sun, Earth, Jupiter, Saturn, each with its pole; optional Earth J4 inside 0.02 au (off by default because JPL's small-body solutions use J2 only) |
| Non-gravitational | Marsden–Sekanina A1, A2, A3 in the radial, transverse, normal frame |
| Radiation pressure | `a = +C_R (A/m) (Φ/c) (1 au / r)² r̂`, with r̂ pointing away from the Sun |
| Thermal surrogate | Fourier series in true anomaly from section 5 |
| Gravity tractor | constant along-track acceleration in a time window |

### 4.4 IAS15 integrator

- Gauss–Radau spacings with 8 force evaluations per step (the start point and 7 nodes) and a 7th-order series for the acceleration.
- Predictor–corrector until the change in the last coefficient, relative to the acceleration, is below 10⁻¹⁶.
- Compensated summation on every position and velocity update.
- Step control with ε = 10⁻⁹ using the Pham–Rein–Spiegel timescale criterion, which avoids the step collapse the original error estimate can suffer.
- Dense output for event finding and light-time solutions.
- Variational equations that include **every** acceleration's partial derivative. Newtonian terms alone leave errors of parts in 10⁴ per decade, enough to stop a nearly degenerate fit from converging.

In the 2029 flyby the step falls to about 668 s (not "seconds"), from days in cruise.

### 4.5 Energy watchdog

A massless asteroid in a moving planetary field does **not** conserve its own energy, so the source's `|ΔE/E0|` test would fire on every flyby. The watchdog tests the work–energy balance instead:

```text
defect = E(t+Δt) − E(t) − ∫ P dt          (8-point Gauss–Legendre on each step)
E = v²/2 − Σ μ_j / d_j ,   P = v·a + Σ μ_j d_j·(v − v_j) / d_j³
accept while |Σ defect| / |E0| ≤ ε_w √N   (ε_w = 10⁻¹⁴, plus a round-off floor)
```

The floor allows for the finite precision of the time stamp during a close pass. On violation the step is rolled back, the tolerance tightened from 10⁻⁹ to 10⁻¹¹ and the step halved; a violation that survives is logged as `NUMERICAL_ANOMALY`.

## 5. Phase 3A: thermophysics, Yarkovsky and YORP

### 5.1 Heat equation under each facet

```text
ρ c_p ∂T/∂t = κ ∂²T/∂z²,        Γ = √(κ ρ c_p)
surface:  ε σ T⁴ − κ ∂T/∂z = (1 − A_B) S₀ (1 au / r)² cos θ · V + Q_self
depth:    ∂T/∂z = 0          (boundary condition missing from the original)
```

- Crank–Nicolson with a Newton iteration on the surface node; 20–30 layers over 5 diurnal skin depths.
- V from ray-traced self-shadowing; Q_self from facet view factors.
- Rotations repeat until the surface temperature changes by less than 0.05 K.
- One-dimensional conduction on each facet of a three-dimensional shape. Lateral conduction is negligible: the diurnal skin depth is a few centimetres and the facets are metres across.
- **Not modelled:** the seasonal effect. Five diurnal skin depths cannot represent it.

### 5.2 Recoil and torque

```text
F = −(2 ε σ / 3c) Σ A_k T_k⁴ n̂_k        τ = −(2 ε σ / 3c) Σ A_k T_k⁴ (r_k × n̂_k)
```

YORP is very sensitive to small-scale shape; the values are not predictive (for Bennu the sign differs from the measurement).

### 5.3 Surrogates for large ensembles

Solve the heat equation at points around the orbit and store r²·a(true anomaly) as a Fourier series per radial, transverse and normal component. The original proposes a table in (r, ν, ω); r and ν are redundant on a fixed orbit, and the meaningful third argument is spin obliquity, not ω.

A second surrogate, a small physics-informed neural network, maps declination of the Sun and the thermal parameter Θ to the rotation-averaged recoil and emitted power, with radiative energy balance in its loss. The thermal parameter makes it independent of distance, albedo, emissivity and period separately.

### 5.4 What astrometry can and cannot determine

Orbit fitting determines the transverse drift (A2), not Γ. Converting A2 into physical properties needs size, density, spin axis and thermal inertia. For Apophis, density and thermal inertia are unmeasured: between Γ = 100 and 600 J m⁻² K⁻¹ s^-1/2 the predicted drift changes from −89 to −190 m/yr.

## 6. Spin, tides, radiation pressure and atmospheric entry

**Rotation.** Unit-quaternion Euler equations with Earth's gravity-gradient torque `τ = (3 μ_⊕ / r⁵) (r × I r)`. Apophis is a tumbler: the model reproduces the published precession period (27.356 h against 27.374 h). Its phase cannot be predicted to 2029, so the flyby result is a distribution over phases, not a single answer. The post-flyby spin axis feeds back into the thermal model.

**Handoff.** Every virtual impactor stopped at the 100 km interface goes to the entry model with its own speed relative to the rotating atmosphere, its entry angle and its ground point. Entries shallower than 0.5° are counted but not integrated. Size, density and strength are inputs, not results.

**Atmospheric entry.** Drag, ablation and pancake spreading (Chyba, Thomas and Zahnle 1993) in an exponential atmosphere, starting at 100 km: energy deposition with height, airburst altitude, TNT equivalent, overpressure radii and a strewn-field ellipse. Air-burst overpressure uses the Kinney–Graham free-air relation with ground reflection, because the common Collins et al. (2005) fit is unsuitable for bursts as high as Chelyabinsk. Ground impacts use the Collins surface-burst fit.

## 7. Phase 3B: orbit determination

### 7.1 Observation model

1. Observation time: UTC → TDB. Observer: ITRS → GCRS with measured EOP, or the reported position for space observatories.
2. Light time, iterated, with the solar Shapiro delay.
3. Solar gravitational light deflection. **No stellar aberration** for catalogue-referred astrometry.
4. Catalogue debiasing (Eggl et al. 2020) for non-Gaia catalogues.
5. Weights from the reported rmsRA and rmsDec (never below 0.1″); otherwise section 8.1.
6. Radar: round-trip delay and Doppler with the transmit and receive stations modelled separately.

### 7.2 Estimators

- **Weighted nonlinear least squares** on the state and A2, optionally A1 and A3, with outlier handling and the full covariance.
- **Unscented Kalman filter** (Figure 1 of the source) on the same parameters. It integrates sigma-point orbits instead of using derivatives, and takes the observations in apparition by apparition, nearest the epoch first.

The two agree for Apophis: A2 = −2.9340×10⁻¹⁴ and −2.9346×10⁻¹⁴ au/d², both ±2.0×10⁻¹⁶.

## 8. Phase 3C: four-stage anomaly detection and signal discovery

Goal: stop a clock glitch or a misidentified star from corrupting the covariance **without** throwing away real physics such as a binary companion or outgassing. No machine-learning classifier takes part in the orbit fit.

### 8.1 Stage 1: before the fit

- Debias star-catalogue positions (Eggl et al. 2020).
- Never delete a record. MPC note codes are case-sensitive: **T** (time uncertain), **P** (position uncertain), **f** (plate or CCD flaw). One inflates σ by 3, two or more by 5. Lower-case `t` and `p` mean something else.
- Without rmsRA/rmsDec, use the Vereš et al. (2017) value for the station, epoch, catalogue and mode: 0.2″ (F51) to 1.5″ (no catalogue); photographic 2.5″ to 10″.
- More than four positions from one station in one night share their errors: scale σ by √(N/4).

### 8.2 Stage 2: inside the fit

Coupled 2-D optical and 1-D radar χ² rejection (Carpino et al. 2003). With residual vector `e`, weights `σ` and hat-matrix block `h`, the residual covariance is

```text
1 − h   for an observation inside the fit
1 + h   for an observation outside it
```

Reject above χ = 3.2; recover below χ = 2.5. The source's `r = e / (σ √(1−h))` covers only the first line; applying it to rejected data keeps good observations out for ever. Rejection is annealed during the first iterations so that sub-milliarcsecond data survive a poor starting orbit.

### 8.3 Stage 3: routing

The unit is the station-night mean. A night is examined when its mean exceeds 4σ or contains a rejected record. Peers are other stations within ±3 days.

| Tier | Rule | Action |
|---|---|---|
| `ESCALATED_PHYSICAL` | a peer deviates in the same direction (within 45°), by at least half as much, and significantly after correcting for the number of peers | kept, passed to stage 4 |
| `QUARANTINED_SENSOR_FAULT` | no peer agrees; or the offset is along-track (> 4σ) with a quiet cross-track (< 2σ), logged with Δt = −Δs / v_sky | zero weight, written to the observatory-health table |

The correction for the number of peers matters: with dozens of peers, one of them agreeing by chance is likely. A night with nothing to compare with keeps the stage 2 verdict.

### 8.4 Stage 4: discovery

- **Wobble:** weighted Lomb–Scargle of station-night means along four position angles, periods 0.5–100 d, false-alarm probability below 10⁻⁴ after the four trials. Subtract each station's mean offset first (stations with three or more nights); otherwise the clean data show a false period near one day.
- **Outgassing:** fit A1, A2 and A3 together. Flag |A1| > 3σ, or |A2| above the largest Yarkovsky value the heat solver allows (thermal inertia 50–600, spin prograde and retrograde) plus 3σ. For Apophis the ceiling assumes Itokawa's density, 1900 kg/m³, because the real density is unmeasured.
- **Numerics:** the watchdog of section 4.5.

### 8.5 Signal-injection harness

| Test | Source requirement | Outcome | Achievable replacement |
|---|---|---|---|
| A | +2.5 s on 5 points: quarantine all, shift < 10 m | Undetectable (0.15σ typical) | Offset of at least 8σ in the night mean: quarantine all, recover Δt within 20 % |
| B | 5 mas, P = 4.2 d: recover P ± 0.05 d | Undetectable (limit 8.4 mas at 1σ) | 50 mas with current astrometry, or occultation-grade data |
| C | A1 = 10⁻¹¹ au/d²: alert | Passes (23σ) | As stated, with occultation astrometry included |

The replacements are proposals made after seeing the data; they are not passes of the original gates.

## 9. Phase 4A: Line of Variations and B-plane keyholes

1. Carry the 7×7 covariance to a date just before the encounter.
2. Take the principal eigenvector **after scaling position, velocity and A2 to comparable units**; without a stated scaling the direction is arbitrary.
3. Propagate 10⁴–10⁵ clones along it through the encounter.
4. Record (ξ, ζ) on the Öpik B-plane, the plane normal to the incoming asymptote.
5. Follow each clone to later returns; refine around every near miss by bisection to find impact intervals and their widths.

Sample spacing matters: with 100 000 clones over ±4000 km the spacing is 80 m, and narrower keyholes can be missed. State the spacing with any keyhole list.

**Validation against Sentry.** Use an object that is currently listed. For 2010 RF12, draw clones from the 9×9 covariance (state, A1, A2, A3), propagate past 2095 and count entries below 100 km. A Line of Variations in A2 alone is not enough here, because A3 carries much of the uncertainty.

## 10. Phase 4B: stellar occultations

1. Astrometric sky track over a 6-month window.
2. Query Gaia DR4 along the track to G < 16 with a radius equal to the horizontal parallax plus a margin.
3. Move each star to the event epoch with proper motion and parallax.
4. Besselian fundamental plane through the geocentre, normal to the star direction, with the shadow centre every 0.05 s; apply the difference in solar light deflection between star and asteroid; aberration cancels.
5. Intersect the shadow, using the silhouette of the 3-D shape, with the rotating WGS84 ellipsoid.
6. Output centre line, limits, 1σ lines, and disappearance and reappearance times; keep only events that someone can see (Sun down, star up).

For an asteroid of 340 m the shadow is about 0.3 km wide and lasts about 10 ms at typical speeds, so observers need video at high frame rates and several stations.

**Accuracy.** The track is only as good as the orbit. Check predictions against observed events that were kept out of the fit.

## 11. Visualization and animation

Simulation and rendering are decoupled through HDF5 (trajectories, clones) and VTK/VTP (time-varying surfaces).

| Animation | Tool | Content |
|---|---|---|
| 1. 2029 flyby and B-plane | Blender Cycles | Earth with Blue Marble texture and procedural clouds, LOV clone ribbon, B-plane grid and capture disc |
| 2. Thermal inertia and recoil | Blender or ParaView | per-facet temperature, thermal lag, recoil and torque vectors |
| 3. Occultation shadow sweep | Cartopy and Matplotlib; CesiumJS | orthographic globe, silhouette, UTC countdown, 1σ corridor, light-curve drop |
| 4. Covariance collapse | Matplotlib | uncertainty shrinking from 6,600 km to 0.65 km (four orders of magnitude) as data arrive, 60 fps |
| 5. Demo reel | FFmpeg and Pillow | 3840×2160, 60 fps, assembled from native 4K material only |

The temperature colour scale of 150–380 K is a false-colour display range, not blackbody colour. Modelled temperatures for Apophis span a wider range over the orbit.

**Rendering workflow**

```bash
python viz/render_pipeline.py --scene flyby        # export, Blender 4K (128 samples), HUD, H.264
python viz/occultation_map_anim.py outputs/occultations_99942_2027-01-01.json
python viz/covariance_collapse.py
python viz/demo_reel.py                            # needs the 4K stills; commands in its header
```

CRF 16 is visually lossless, not lossless. Use `-crf 0` or a lossless codec for an archival master. OptiX denoising needs an NVIDIA GPU; OpenImageDenoise is the CPU equivalent. A full-motion 4K Blender sequence needs a GPU: on four CPU cores one frame takes about six minutes.

## 12. Phase 5: defence, AI and mission control

### 12.1 Deflection

- Kinetic impactor: `Δv = β m v_rel / M` along a chosen direction and date. Gravity tractor: `a = G m / d²`.
- Re-propagate to the B-plane and report displacement along ζ per unit Δv. It falls from 228 km per mm/s (2027) to almost nothing in early 2029: deflect years ahead.
- Multi-revolution Izzo Lambert solver, porkchop plots, latest launch date that still clears the keyhole.

### 12.2 Synthetic observations

Ray-traced facet model with Hapke (with Lommel–Seeliger for comparison), tumbling attitude from the DAMIT solution, reduced-magnitude lightcurves compared with archival photometry, and delay-Doppler images for the 2029 pass.

### 12.3 Alert bot

Watches Sentry (impact probability threshold), Scout (impact rating threshold) and occultation results for a configured site (shadow plus 3σ across the track). Sends to Telegram, Discord and e-mail. **Dry run by default**; an alert repeats only if its value doubles.

### 12.4 Mission control dashboard

CesiumJS view of the flyby, a zoomable 3-D view of the orbits around the Sun, an interactive B-plane, clickable occultation corridors and observed-minus-computed charts that refresh.

### 12.5 Telescope pointing

Topocentric apparent coordinates, refraction-corrected Alt/Az, non-sidereal rates, observing windows, FITS tables, ASCOM Alpaca and INDI control. **Safety rules:** dry run unless asked; never point near the Sun; never below the altitude limit; no daytime slews without an explicit flag; only for the present moment.

Rate conventions differ and must not be mixed: ASCOM `RightAscensionRate` is an offset from sidereal in seconds of RA per sidereal second; INDI `TRACK_RATE_RA` is the total mount rate in arcsec/s (sidereal is 15.041).

## 13. Roadmap and verification gates

| Phase | Deliverables | Gate | Status |
|---|---|---|---|
| 1 Ingestion and baseline | MPC ADES, IERS EOP, Gaia DR4, Horizons DE441, 16 main-belt perturbers | exact ICRF state at t₀ (TDB) cached with a 10-year ground truth | **Passed** |
| 2 Relativistic core | IAS15 with compensated summation, EIH 1PN, J2/J4, watchdog | 10-year Apophis within 50 m 3-D RMS of Horizons, zero watchdog faults | **Passed with a fitted initial state** (21–29 m); unfitted arcs exceed 50 m |
| 3 Orbit, thermal, anomaly | least squares, four-stage engine, two-tier routing, Yarkovsky/YORP solver | all three injection tests; match radar-constrained A2 | **Failed**: one of three tests passes; A2 within 1.1 % |
| 4 Prediction and 4K | LOV keyhole mapper, Gaia occultation predictor, 4K pipeline | Sentry-II/Scout geometry; a real event to < 0.1 s; 4K/60 reel | **Passed with limits**: Sentry reproduced with JPL's orbit (own orbit gives half the probability); 5 of 7 events; reel contains no full-motion 4K Blender |
| 5 Defence, AI, control | tidal spin, SRP and airburst, deflection and Lambert, surrogate, synthetics, alerts, dashboard, pointing | lightcurves match; surrogate within 1 % at 1000×; deflection behaves; end-to-end run | **Passed except the strict surrogate bound** (worst case 1.14 %, against the CPU solver) |

The YORP solver exists but is not predictive. CUDA kernels compile and are emulated on the CPU; they have never run on a GPU.

## 14. Running the system

See the project [README](../README.md) for installation and one command per gate.

## 15. Errata

Items 1–28 were found in the first (9-page) document. All of them still apply to the 11-page one except 21, which the second document fixes.

1. MPC `get-obs` does not supply the radar astrometry; use JPL `sb_radar`.
2. Eggl et al. debiasing is referred to Gaia DR2, not DR4.
3. Stellar aberration must not be applied to catalogue-referred astrometry.
4. Solar light deflection was missing.
5. The radiation-pressure sign was inverted.
6. The IAS15 step rule was not normalised by the acceleration and can collapse.
7. A 2″ star search misses almost every near-Earth-object occultation.
8. FFmpeg CRF 16 is not lossless.
9. 150–380 K is a display range.
10. Apophis was removed from Sentry in 2021; a 2036 keyhole demonstration needs a stretched LOV (about 1960σ). The 2036 return is the 7:6 resonance.
11. Bennu's Horizons solution uses DE424 and a much larger perturber set, so a DE441 + 16-asteroid model cannot reproduce it at 50 m.
12. Horizons' Apophis solution includes Earth J2 only, and needs A1 and A2.
13. The EIH point-mass equations contain no frame-dragging.
14. A 6×6 state transition matrix cannot carry a 7-parameter fit.
15. Fit A2, not Γ.
16. Keyholes are not all metre-wide.
17. Earth orientation parameters come from VLBI, GNSS, SLR and DORIS together, not from satellites alone.
18. The 16 asteroids are the SB441-N16 set.
19. The flyby time step is about 668 s.
20. Five diurnal skin depths cannot represent the seasonal Yarkovsky effect.
21. The roadmap was truncated and one sentence broken.
22. The repository layout omitted daemon, bindings, build and tests.
23. The heat equation lacked its deep boundary condition.
24. Converting thermal force to acceleration needs mass, hence density.
25. The LOV eigenvector depends on the scaling of the variables.
26. Radar constrains round-trip delay rather than geocentric distance.
27. A surrogate in (r, ν, ω) has a redundant variable and the wrong third one.
28. A track better than 100 m needs occultation data in the orbit fit.

Added for the 11-page version:

29. A massless asteroid does not conserve energy in an ephemeris field; the watchdog must compare the change with the work done.
30. The studentized residual needs `1+h` for observations outside the fit.
31. "Multi-observatory coherent" needs a significance rule corrected for the number of peers.
32. A clock offset can only be diagnosed when the along-track offset is significant and the cross-track one is not.
33. Note codes T, P and f are case-sensitive; the Apophis records carry none of them.
34. A periodogram of raw residuals finds a false period near one day from station biases.
35. A 2.5 s clock error cannot be detected in Apophis astrometry.
36. A 5 mas wobble is below what the whole data set can measure.
37. The outgassing test needs occultation astrometry.
38. The Yarkovsky ceiling depends on the unmeasured density.
39. The surrogate gate names the CUDA solver; it was measured against the CPU solver.
40. Apophis is not on Sentry, so the keyhole gate has to use another listed object.
41. Section 2 announces four data feeds and lists five.
42. A grazing entry can skip back out of the atmosphere; it must not be scored as a surface burst.

## References

- Rein and Spiegel (2015), IAS15, *MNRAS* 446, 1424.
- Carpino, Milani and Chesley (2003), automatic outlier rejection, *Icarus* 166, 248.
- [Vereš, Farnocchia, Chesley and Chamberlin (2017)](https://arxiv.org/pdf/1703.03479), astrometric weights, *Icarus* 296, 139.
- [MPC ADES field values](https://docs.minorplanetcenter.net/mpc-ops-docs/observations/valid-ades-values/), note codes.
- Fujiwara et al. (2006), Itokawa density, *Science* 312, 1330.
- Pham, Rein and Spiegel (2024), a new timestep criterion for IAS15.
- Park, Folkner, Williams and Boggs (2021), DE440 and DE441, *AJ* 161, 105.
- Eggl, Farnocchia, Chamberlin and Chesley (2020), *Icarus* 339, 113596.
- Farnocchia et al. (2021), Bennu ephemeris, *Icarus* 369, 114594 ([copy](https://astro.troja.mff.cuni.cz/davok/papers/bennu_Icarus2021.pdf)).
- [Pérez-Hernández and Benet (2022)](https://www.nature.com/articles/s43247-021-00337-x), Apophis Yarkovsky.
- [Bennu YORP](https://arxiv.org/pdf/2110.06548).
- [Müller et al. (2014)](https://arxiv.org/pdf/1404.5847) and [Licandro et al. (2016)](https://arxiv.org/pdf/1510.06248), Apophis thermal properties.
- [DAMIT, asteroid 2509 record](https://damit.cuni.cz/projects/damit/asteroids/view/2509) (CC BY 4.0).
- Chyba, Thomas and Zahnle (1993), *Nature* 361, 40.
- Izzo (2015), Lambert's problem, *Celest. Mech. Dyn. Astron.* 121, 1.
- [INDI standard properties](https://docs.indilib.org/drivers/standard-properties); [ASCOM tracking offsets](https://ascom-standards.org/newdocs/trkoffset-faq.html).
