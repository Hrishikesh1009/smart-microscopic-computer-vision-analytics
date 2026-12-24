# Relativistic N-Body and Thermophysical Ephemeris Engine

**Master Technical Specification and Engineering Blueprint, Revision 2**

Targets: 99942 Apophis and 101955 Bennu. Validation baselines: JPL Horizons (DE441), Gaia DR4, DAMIT, and published values.

This revision replaces the original nine-page blueprint. Every statement in it was checked against the implementation in this repository. Where the original was wrong, incomplete or not achievable, the text says so and section 14 lists the change. Measured results are in [VERIFICATION.md](VERIFICATION.md).

## Summary of Enhancements

**Structure**

- Restored the missing content of the roadmap: the original PDF keeps only the Phase 4 and Phase 5 headings. Phases 1 to 3 here are reconstructed from the body of the document and marked as such.
- Completed the broken sentence in section 1 (the frame is ICRF at the Solar System Barycentre, the time scale is TDB).
- Added the components the original layout omits: ingestion daemon, language bindings, build system, tests, result files.
- Added an acceptance criterion and an honest status to every gate.

**Technical corrections (the ones that change results)**

| Topic | Original | Revision 2 |
|---|---|---|
| Stellar aberration | Apply it in the light-time step | Do **not** apply it: reported astrometry is already astrometric (0.51″ rms without it, 15.6″ with it) |
| Solar light deflection | Not mentioned | Required |
| Radiation pressure | Negative sign | Positive, away from the Sun |
| IAS15 step control | `(ε / |b6|)^(1/7)`, not normalised | Normalised criterion; this build uses the Pham–Rein–Spiegel (2024) timescale |
| Occultation star search | Stars within 2″ | Radius set by horizontal parallax (8.794″ per au⁻¹ of distance) |
| Fitted parameter | Thermal inertia Γ | Transverse acceleration A2 (Γ is not observable from astrometry alone) |
| State transition matrix | 6×6 | 7 parameters (position, velocity, A2) |
| Radar astrometry | From MPC ADES mode `RAD` | From JPL's small-body radar API |
| Star-catalogue bias | Gaia DR4 debiasing | Eggl et al. (2020), whose reference is Gaia DR2 |
| Keyholes | Universally metre-wide | 26 m to 620 m for the Apophis cases found |
| Ground track accuracy | Under 100 m | Limited by the orbit: about 0.8 km (1σ) from this engine's own fit without occultation data |

**Added insight**

- A scenario for keyhole and deflection work: Apophis left JPL's Sentry risk list on 2021-02-21, so no real impact keyhole is reachable within its uncertainty. The 2036 keyhole sits about 1960σ from the real orbit; the engine stretches the Line of Variations to study it and calls it a virtual impactor.
- A second orbit estimator (unscented filter) as an independent check on least squares.
- Uncertainty that limits each product: spin phase for the 2029 tidal effect, orbit error for occultations, unmeasured density and thermal inertia for Yarkovsky.

## 1. Mission, scope and performance targets

The engine propagates near-Earth asteroids over decades, maps gravitational keyholes, predicts stellar occultations, and renders the results. It couples first post-Newtonian gravity, zonal harmonics, non-gravitational forces, a facet-by-facet thermal solver and measured Earth orientation.

| Metric | Target | Driver | Benchmark | Status |
|---|---|---|---|---|
| 10-year trajectory residual | < 50 m 3-D RMS | 1PN EIH, 16 main-belt asteroids, IAS15 | Horizons, `500@0`, ICRF | Met for Apophis when the initial state is fitted (21–29 m); not met for Bennu (166 m) |
| Non-gravitational sensitivity | 1×10⁻¹⁵ au/d² | Thermal recoil, radar | Radar-constrained A2 | Met: A2 formal σ is 2×10⁻¹⁶ au/d² |
| Keyhole resolution | < 10 m | LOV with 100k clones plus refinement | Sentry-II / Scout | Edges resolved to 5 m; no live Sentry object to compare geometry with |
| Occultation track | < 100 m and < 0.1 s | Gaia DR4, IERS EOP | Observed chords | Time met and track 33–257 m **with JPL's orbit**; not met with this engine's own fit |

## 2. System architecture

```mermaid
flowchart LR
  A[1 Ingestion daemon<br/>MPC, JPL, IERS, Gaia, DAMIT] --> B[2 Orbit determination<br/>least squares and unscented filter]
  B --> C[3 C++20 IAS15 core<br/>1PN EIH, harmonics, 16 asteroids]
  C --> D[4 Thermophysics<br/>facet heat solver, recoil, YORP]
  D --> C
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
├── src/                eih_1pn.cpp, ias15.cpp, timescales.cpp, ephemeris_spk.cpp,
│                       mesh.cpp, thermal_pde.cpp, thermal_pde.cu,
│                       rotational_tidal.cpp, srp_airburst.cpp, bindings.cpp
├── analysis/           orbit_determination.cpp, ukf_orbit.py, bplane_keyholes.{cpp,cu},
│                       deflection_lambert.cpp, occultation_solver.py,
│                       pinn_thermal_surrogate.py, synthetic_obs_gen.py, alert_bot_daemon.py
├── viz/                export_vtk_hdf5.py, blender_thermal_scene.py, hud_overlay.py,
│                       render_pipeline.py, paraview_thermal.py, occultation_map_anim.py,
│                       covariance_collapse.py, telescope_pointing.py, mission_control_cesium/
├── python/nea_engine/  ingestion, daemon, astrometry, debiasing, spin, thermophysics, keyholes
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
- Dense output for event finding and light-time solutions; variational equations for all 7 fitted parameters.

In the 2029 flyby the step falls to about 668 s (not "seconds"), from days in cruise.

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

**Atmospheric entry.** Drag, ablation and pancake spreading (Chyba, Thomas and Zahnle 1993) in an exponential atmosphere, starting at 100 km: energy deposition with height, airburst altitude, TNT equivalent, overpressure radii and a strewn-field ellipse. Overpressure uses the Kinney–Graham free-air relation with ground reflection; the common Collins et al. (2005) fit is unsuitable for bursts as high as Chelyabinsk.

## 7. Phase 3B: orbit determination

### 7.1 Observation model

1. Observation time: UTC → TDB. Observer: ITRS → GCRS with measured EOP, or the reported position for space observatories.
2. Light time, iterated, with the solar Shapiro delay.
3. Solar gravitational light deflection. **No stellar aberration** for catalogue-referred astrometry.
4. Catalogue debiasing (Eggl et al. 2020) for non-Gaia catalogues.
5. Weights from the reported rmsRA and rmsDec, with floors for older data.
6. Radar: round-trip delay and Doppler with the transmit and receive stations modelled separately (radar constrains round-trip delay, not geocentric distance directly).

### 7.2 Estimators

- **Weighted nonlinear least squares** on the state and A2, with 7-parameter variational equations, automatic outlier rejection, and the 7×7 covariance.
- **Unscented Kalman filter** (Figure 1 of the original) on the same parameters. It integrates sigma-point orbits instead of using derivatives, and takes the observations in apparition by apparition, nearest the epoch first.

The two agree for Apophis: A2 = −2.9342×10⁻¹⁴ and −2.9338×10⁻¹⁴ au/d², both ±2.0×10⁻¹⁶.

## 8. Phase 4A: Line of Variations and B-plane keyholes

1. Carry the 7×7 covariance to a date just before the encounter.
2. Take the principal eigenvector **after scaling position, velocity and A2 to comparable units**; without a stated scaling the direction is arbitrary.
3. Propagate 10⁴–10⁵ clones along it through the encounter.
4. Record (ξ, ζ) on the Öpik B-plane, the plane normal to the incoming asymptote.
5. Follow each clone to later returns; refine around every near miss by bisection to find impact intervals and their widths.

Sample spacing matters: with 100 000 clones over ±4000 km the spacing is 80 m, and narrower keyholes can be missed. State the spacing with any keyhole list.

## 9. Phase 4B: stellar occultations

1. Astrometric sky track over a 6-month window.
2. Query Gaia DR4 along the track to G < 16 with a radius equal to the horizontal parallax plus a margin.
3. Move each star to the event epoch with proper motion and parallax.
4. Besselian fundamental plane through the geocentre, normal to the star direction; apply the difference in solar light deflection between star and asteroid; aberration cancels.
5. Intersect the shadow, using the silhouette of the 3-D shape, with the rotating WGS84 ellipsoid.
6. Output centre line, limits, 1σ lines, and disappearance and reappearance times; keep only events that someone can see (Sun down, star up).

For an asteroid of 340 m the shadow is about 0.3 km wide and lasts about 10 ms at typical speeds, so observers need video at high frame rates and several stations.

**Accuracy.** The track is only as good as the orbit. Check predictions against observed events that were kept out of the fit.

## 10. Visualization and animation

Simulation and rendering are decoupled through HDF5 (trajectories, clones) and VTK/VTP (time-varying surfaces).

| Animation | Tool | Content |
|---|---|---|
| 1. 2029 flyby and B-plane | Blender Cycles | Earth with Blue Marble texture and procedural clouds, LOV clone ribbon, B-plane grid and capture disc |
| 2. Thermal inertia and recoil | Blender or ParaView | per-facet temperature, thermal lag, recoil and torque vectors |
| 3. Occultation shadow sweep | Cartopy and Matplotlib; CesiumJS | orthographic globe, silhouette, UTC countdown, 1σ corridor, light-curve drop |
| 4. Covariance collapse | Matplotlib | B-plane uncertainty shrinking as data arrive, 60 fps |

The temperature colour scale of 150–380 K is a false-colour display range, not blackbody colour. Modelled temperatures for Apophis span a wider range over the orbit.

**Rendering workflow**

```bash
blender --background --python viz/blender_thermal_scene.py      # 3840×2160, 128 samples, denoised
python viz/hud_overlay.py outputs/render/<folder>               # JD TDB, range, speed, 1PN ratio, drift
ffmpeg -framerate 60 -i frames/frame_%05d.png -c:v libx264 -crf 16 \
       -pix_fmt yuv420p -movflags +faststart apophis_4k_master.mp4
```

CRF 16 is visually lossless, not lossless. Use `-crf 0` or a lossless codec for an archival master. OptiX denoising needs an NVIDIA GPU; OpenImageDenoise is the CPU equivalent.

## 11. Phase 5: defence, AI and mission control

### 11.1 Deflection

- Kinetic impactor: `Δv = β m v_rel / M` along a chosen direction and date. Gravity tractor: `a = G m / d²`.
- Re-propagate to the B-plane and report displacement along ζ per unit Δv. It falls from 228 km per mm/s (2027) to almost nothing in early 2029: deflect years ahead.
- Multi-revolution Izzo Lambert solver, porkchop plots, latest launch date that still clears the keyhole.

### 11.2 Synthetic observations

Ray-traced facet model with Hapke (with Lommel–Seeliger for comparison), tumbling attitude from the DAMIT solution, reduced-magnitude lightcurves compared with archival photometry, and delay-Doppler images for the 2029 pass.

### 11.3 Alert bot

Watches Sentry (impact probability threshold), Scout (impact rating threshold) and occultation results for a configured site (shadow plus 3σ across the track). Sends to Telegram, Discord and e-mail. **Dry run by default**; an alert repeats only if its value doubles.

### 11.4 Mission control dashboard

CesiumJS views of the flyby, an interactive B-plane, clickable occultation corridors and observed-minus-computed charts that refresh.

### 11.5 Telescope pointing

Topocentric apparent coordinates, refraction-corrected Alt/Az, non-sidereal rates, observing windows, FITS tables, ASCOM Alpaca and INDI control. **Safety rules:** dry run unless asked; never point near the Sun; never below the altitude limit; no daytime slews without an explicit flag; only for the present moment.

Rate conventions differ and must not be mixed: ASCOM `RightAscensionRate` is an offset from sidereal in seconds of RA per sidereal second; INDI `TRACK_RATE_RA` is the total mount rate in arcsec/s (sidereal is 15.041).

## 12. Roadmap and verification gates

Phases 1 to 3 are **reconstructed**; the source PDF does not contain them.

| Phase | Scope | Gate | Status |
|---|---|---|---|
| 1 Ingestion | feeds, cache, time scales | all feeds fetched and parsed | Passed |
| 2 Dynamics | EIH, harmonics, IAS15 | < 50 m RMS over 10 years against Horizons | Passed for Apophis (fitted start); failed for Bennu |
| 3 Physics and fitting | thermal, spin, entry, orbit determination | fitted A2 and drift agree with published values | Passed for orbits and drift (within 5 %); YORP not predictive |
| 4 Prediction and visualization | keyholes, occultations, 4K pipeline | Sentry-II/Scout geometry; a real event to < 0.1 s; 4K/60 reel | Partly: see VERIFICATION.md |
| 5 Defence, AI, mission control | deflection, surrogate, synthetics, alerts, dashboard | lightcurves match; surrogate within 1 % at 1000× speed; end-to-end run | Partly: see VERIFICATION.md |

## 13. Running the system

See the project [README](../README.md) for installation and one command per gate.

## 14. Errata to Revision 1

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
28. A track better than 100 m is not reachable with typical orbit uncertainty.

## References

- Rein and Spiegel (2015), IAS15, *MNRAS* 446, 1424.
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
