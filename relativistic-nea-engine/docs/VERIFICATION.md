# Verification report

What was built, what was measured, and what did not meet the blueprint. Numbers come from the files in `outputs/`. Run date: 24 December 2026, on a 4-core Linux machine with **no GPU**.

## Roadmap gates

The gates are those of section 10 of the 11-page blueprint.

| Phase | Gate | Result |
|---|---|---|
| 1 Ingestion | ICRF state vectors at t₀ (TDB) cached with a 10-year DE441 ground truth | **Pass** |
| 2 Relativistic core | 10-year Apophis within 50 m 3-D RMS of Horizons, zero watchdog faults | **Pass with a fitted initial state** (21–29 m), zero faults. Unfitted: 67 m to 116 km |
| 3 Orbit, thermal, anomaly | All three injection tests; match the radar-constrained A2 | **Fail.** Kick test passes; clock and wobble tests fail because the signals are below the noise. A2 is within 1.1 % of JPL |
| 4 Prediction and 4K | Keyholes match Sentry-II/Scout; an occultation to < 0.1 s; 4K/60 reel | **Pass, with limits**: probability matches Sentry only with JPL's orbit; 5 of 7 events; no full-motion 4K Blender |
| 5 Defence, AI, control | Lightcurves match; surrogate within 1 % at 1000× speed; deflection; dashboard and bot | **Pass except the strict surrogate bound**: worst case 1.14 % |

## Performance targets

| Area | Result |
|---|---|
| Trajectory against Horizons (< 50 m) | **Pass** for Apophis with a fitted start; **fail** for Bennu (166 m) |
| Orbit determination from raw astrometry | **Pass**, two independent estimators agree |
| Yarkovsky drift against published values | Within 5 % |
| YORP | Not predictive (wrong sign for Bennu) |
| Impact probability against Sentry | 10.8 % against 10.2 % with JPL's orbit; 5.4 % with this engine's own |
| Occultation timing (< 0.1 s) | 5 of 7 events in a chronological forecast |
| Occultation path (< 100 m) | 2 of 7 in the forecast (19 m, 40 m); 33–257 m with JPL's orbit |
| CUDA kernels | Compile; checked in CPU emulation; **never run on a GPU** |

## 1. Trajectory residuals against Horizons

`python scripts/validate_horizons.py`. "Unfitted" starts from the Horizons state vector. "Fitted" adjusts only the initial state by least squares, with all forces unchanged.

| Arc | Unfitted RMS | Fitted RMS | Verdict |
|---|---|---|---|
| Apophis 2019–2029 | 66.8 m | 28.8 m | pass (fit) |
| Apophis 2016–2026 | 336 m | 28.2 m | pass (fit) |
| Apophis 2024–2034, through the flyby | 116 km | 21.4 m | pass (fit) |
| Bennu 2005–2015 | 44.6 km | 166 m | **fail** |

- Through a flyby, a metre-level start error grows to kilometres, so the unfitted figure measures the start vector as much as the model.
- Without the 16 asteroids the Apophis errors are 208 m, 335 m and 1067 km.
- Bennu: JPL's solution uses DE424, a much larger perturber set and its own thermal model. This force model cannot reproduce it at 50 m.
- The ephemeris reader agrees with the ASSIST library, all 27 GM values match the DE441 header, and integrations agree with ASSIST to centimetres without asteroids.

**Energy watchdog** (`src/watchdog.hpp`). The asteroid's own energy is not conserved in a moving planetary field, so the watchdog compares each step's energy change with the work done on the particle over that step, against a Brouwer √N bound.

- No unresolved fault in any of the eight runs above (four arcs, two force models).
- It rolled back one step on Apophis 2024–2034 and one on Bennu 2005–2015. On Bennu the end point moved from 3.36 m to 0.013 m off a tight-tolerance reference.
- A deliberately coarse tolerance (ε = 10⁻²) gives a 2,190 km error; with the watchdog it is 0.5 mm.
- Through the 2029 flyby the two tight-tolerance references differ by 50 m, which is round-off, so no improvement can be claimed there.

## 2. Orbit determination

Weights follow Vereš et al. (2017) where a record has no formal uncertainty; rejection is on studentized residuals with hysteresis (3.2 / 2.5).

| | Apophis | Bennu |
|---|---|---|
| Observations (optical + delay + Doppler) | 9519 + 20 + 30 | 603 + 22 + 7 |
| Rejected | 56 | 11 |
| Normalised RMS | 0.360 | 0.470 |
| Optical RMS (RA, Dec) | 0.508″, 0.470″ | 0.737″, 0.341″ |
| Difference from JPL position | 1.21 km (1σ 0.77 km) | 10.2 km (1σ 7.1 km) |
| A2 (au/d²) | (−2.934 ± 0.020)×10⁻¹⁴ | (−4.535 ± 0.024)×10⁻¹⁴ |

- Apophis JPL A2 is −2.902×10⁻¹⁴: within 1.1 %, about 1.6σ.
- Bennu is 1.4σ from JPL. Debiasing matters most here: without it the difference is 45.6 km.
- **Held-out test:** seven occultation positions not used in the Apophis fit are matched to 7–26 milliarcseconds. Including them: 173 m from JPL, σ 118 m.
- **Unscented filter** (`analysis/ukf_orbit.py`): A2 = (−2.935 ± 0.020)×10⁻¹⁴, 1.09 km from JPL, σ 0.76 km. It needs the newest-first order: in date order the A2 uncertainty comes out 8 times too large.
- Adding stellar aberration raises Apophis residuals to 15.6″ and 6.5″, which confirms it must not be applied.

**A defect found and fixed.** The variational equations left out the partial derivatives of the non-gravitational, 1PN and oblateness accelerations. The error (parts in 10⁴ over a decade) was harmless for Apophis and Bennu but for 2010 RF12, where A1 is nearly degenerate with the orbit, it stopped the fit converging and reported an A1 uncertainty 13 times too small. The partials now agree with finite differences to 4×10⁻⁷.

## 3. Anomaly engine

`python analysis/anomaly_engine.py` on Apophis, occultation data included.

| Stage | Result on the real data |
|---|---|
| 1 Note flags | No record carries T, P or f, so nothing is de-weighted by notes |
| 2 χ² rejection | 9520 of 9576 observations used |
| 3 Routing | 21 station-nights (158 records) quarantined, 2 events (12 records) escalated, 1 other rejection |
| 4 Wobble search | Nothing below the 10⁻⁴ false-alarm limit (best 0.61 d, 8×10⁻⁴) |
| 4 Outgassing | A1 = (1.0 ± 0.5)×10⁻¹², A2 = −2.90×10⁻¹⁴ against a Yarkovsky ceiling of 3.50×10⁻¹⁴: no alert |

Ten of the quarantined nights are offsets purely along the track, consistent with clock errors of 7 to 116 seconds. That is an inference from the geometry; no observatory has confirmed it. Quarantine lowers the normalised RMS from 0.362 to 0.343 and moves the position by less than 1σ.

### Signal-injection tests

`python scripts/run_anomaly_validation.py` injects each signal into the real astrometry and reruns the whole pipeline.

| Test | Requirement | Measured | Verdict |
|---|---|---|---|
| A: +2.5 s clock glitch, 5 points, one station | all quarantined, state shift < 10 m | 0 of 390 eligible station-nights detected at 2.5 s; shift < 0.6 m | **fail** |
| B: 5 mas sinusoid, P = 4.2 d, all stations | detected, P within 0.05 d, nothing quarantined | not detected | **fail** |
| C: A1 = 10⁻¹¹ au/d² | outgassing alert | recovered change 9.99×10⁻¹², 23σ, alert | **pass** |

**Why A fails.** On a typical night the glitch moves the positions by 0.15σ; on the most sensitive night by 2.4σ. No gate can see that. The detected fraction rises with the size of the error:

| Clock error | 2.5 s | 10 s | 30 s | 100 s | 300 s |
|---|---|---|---|---|---|
| Station-nights quarantined | 0 % | 2 % | 7 % | 47 % | 80 % |

On the most sensitive night a 9 s glitch is caught (5 of 5), the clock error is recovered as 10.0 s and the state moves 1.2 m.

**Why B fails.** The median night is uncertain by 500 mas. Even using every night, the amplitude can only be measured to ±8.4 mas (Cramér–Rao bound), so 5 mas is a 0.6σ signal. The smallest amplitude the full pipeline recovers is 50 mas (P = 4.169 d), and it also quarantines 5 extra records.

**Test C depends on occultation data.** Without the seven occultation positions the same kick is only 2σ and raises no alert.

**False positive removed.** Without subtracting each station's mean offset, the clean data show a "wobble" at 0.99 d with a false-alarm probability of 7×10⁻⁵. It is station bias sampled once a night.

## 4. Thermophysics

| | Model | Published |
|---|---|---|
| Bennu da/dt | −276.5 m/yr | −284.6 ± 0.2 (Farnocchia et al. 2021) |
| Apophis da/dt | −189.7 m/yr | −199.0 ± 1.5 (Pérez-Hernández and Benet 2022) |
| Bennu YORP | −0.69×10⁻⁶ °/d² | +3.63×10⁻⁶ (**wrong sign**) |
| Energy imbalance | ≤ 0.04 % | |

Bennu's inputs are measured. Apophis' density and thermal inertia are **not measured**; 2400 kg/m³ and 600 were chosen within published ranges, so its agreement is a consistency check, not a prediction. The Fourier surrogate reproduces the solver's drift within 0.4 %.

The Crank–Nicolson solver produced negative temperatures for very low thermal inertia; it now switches to backward Euler for those stiff cases. Other cases are bit-identical.

## 5. Spin, tides and entry

- Tumbling model: precession period 27.356 h against 27.374 h published.
- 2029 closest approach: 2029-04-13 21:44:50.82 UTC, 38 011 km from the geocentre.
- Effect of the flyby over 200 spin phases (5th, 50th, 95th percentile): precession period afterwards 16.8, 25.8, 45.8 h; angular momentum change −41, +6, +62 %; axis tilt 1.7, 8.9, 23.8°.
- Drift before and after the flyby in the nominal case: −174.1 and −173.3 m/yr.
- Chelyabinsk check: 588 kt (observed 440–590), peak deposition 30.1 km (observed 29.7), 2.8 kPa at 40 km (observed 3.2).

## 6. Keyholes and impact probability

`python scripts/run_keyholes.py` fits the orbit, stretches the Line of Variations and follows each clone to its later returns.

| Run | Clones, spacing | Impact keyholes found | Width | Distance from the best orbit |
|---|---|---|---|---|
| to 2037 | 100,000, 80 m | 2036-04-13 | 619 m | 1957σ |
| to 2070 | 30,000, 267 m | 2036, 2037, 2054 | 619, 575, 26 m | 1957σ, 4010σ, 4101σ |

- The real orbit passes 9,475 km (ξ) and 47,362 km (ζ) from the Earth's centre on the B-plane, with a 1σ of 634 m in ζ. No keyhole is a realistic threat; they show where the asteroid would have had to pass.
- Narrower keyholes than the clone spacing can be missed.
- The 100,000-clone run takes 338 s on four CPU cores.

**Handoff to the entry model.** The clone in the middle of each keyhole is stopped at 100 km and passed to the airburst solver with an assumed 340 m body of 2,400 kg/m³. The four cases (the 2036 keyhole in both runs, 2037 and 2054) enter at 47–59° with 12.4–12.5 km/s and about 915 Mt, and all reach the ground; the 1 kPa overpressure radius is about 550 km (surface-burst fit, extrapolated at that range). These four sample one line across each keyhole, not the whole impact cross-section.

### Check against JPL Sentry

Apophis left Sentry on 2021-02-21, so the comparison uses 2010 RF12, which Sentry lists for 5 September 2095. `python scripts/validate_sentry.py` propagates 8,000 Monte Carlo clones per case to 2095.

| Case | Impact probability | Median time at 100 km (UTC) |
|---|---|---|
| JPL Sentry | 10.24 % | 2095-09-05.99 (23:46) |
| This engine, JPL's orbit and covariance | 10.84 ± 0.35 % | 2095-09-05 23:43 |
| This engine, its own orbit fit | 5.39 ± 0.25 % | 2095-09-05 23:44 |

- With JPL's orbit the propagation and impact counting agree with Sentry within 1.7σ.
- The own-orbit A1, A2 and A3 agree with JPL within their uncertainties and the position is 4.0 km away (σ 9.9 km), yet the probability halves. The number depends strongly on how the few 2010 observations are weighted.
- Scout lists only newly found objects, which have too little data for this test.
- All virtual impactors go to the entry model (assumed 7 m, 2,700 kg/m³, 2 MPa). With JPL's orbit: median 8.5 kt; entry angle 16–63° and peak energy deposition at 29–34 km (5th–95th percentiles); 99 % burst in the air.

**A defect found and fixed.** The impact event often recorded a point near closest approach, inside the Earth, instead of the 100 km crossing: the search started at the last integrator step, which could already be inside. Impact counts and keyholes were right; entry speed, angle and time were not (an Apophis impactor appeared to graze at 2°). A test now checks the event against the two-body orbit.

**A second one.** Ground impacts were given the air-burst blast formula with the pressure doubled, which put the 1 kPa radius of a 340 m impactor at 1,590 km instead of about 550 km. They now use the Collins et al. surface-burst fit; the Chelyabinsk air-burst result is unchanged.

## 7. Occultations

Seven observed Apophis events (2021–2022). "Held out" fits without any occultation. "Forecast" uses only data taken before each event's date, earlier occultations included: what could have been predicted at the time.

| Event | Held out: time, track | Forecast: time, track | JPL orbit: time, track |
|---|---|---|---|
| 2021-03-07 | −0.12 s, 1.8 km | **+0.06 s**, 1.4 km | +0.05 s, 243 m |
| 2021-03-22 | −0.42 s, 1.9 km | −0.16 s, 574 m | −0.04 s, 67 m |
| 2021-04-04 | −0.80 s, 1.7 km | −0.75 s, 1.3 km | −0.07 s, 33 m |
| 2021-04-10 | −1.06 s, 1.6 km | **−0.04 s, 19 m** | −0.10 s, 36 m |
| 2021-04-11 | −1.06 s, 1.6 km | **−0.01 s, 40 m** | −0.08 s, 54 m |
| 2021-05-06 | −0.81 s, 2.3 km | **−0.01 s**, 152 m | −0.09 s, 178 m |
| 2022-04-09 | +0.03 s, 2.4 km | **−0.00 s**, 265 m | −0.02 s, 257 m |

- The forecast meets 0.1 s for five events. The JPL solution already used these events, so it is not independent.
- The 4 April miss: the two earlier occultations disagreed with each other and the automatic rejection dropped both. The rule was not tuned to repair this.
- With no occultation data the own-orbit errors are about 2σ, so its formal uncertainty is optimistic.

**Search for January to June 2027.** `python analysis/occultation_solver.py` found 690 geometric events with Gaia DR4 stars down to G = 16; 614 have a place on the track where it is dark and the star is up. Twelve ground tracks are stored. The brightest is a G 8.2 star on 2027-03-09 at 07:25:27 UTC: shadow 316 m wide, 70 m 1σ across the track, at most 9.8 ms long. Test the track against the accuracy figures above before travelling to it.

## 8. Phase 5

**Deflection** (a virtual impactor in the middle of the 2036 keyhole)

| Push applied | ζ shift per mm/s | Δv to leave the keyhole |
|---|---|---|
| 2027-01-01 | 228 km | 1.4 µm/s |
| 2028-01-01 | 101 km | 3.1 µm/s |
| 2029-01-01 | 7.4 km | 42 µm/s |
| 2029-02-01 | 0.05 km | 6.6 mm/s |

- The linear sensitivity matches a full re-propagation (10.09 km for 0.1 mm/s).
- A 570 kg impactor (β = 1, C3 ≤ 30 km²/s²) can leave the keyhole with a launch as late as 2028-07-23, but cannot clear ten keyhole widths. With β = 3.6 the dates are 2028-12-30 and 2028-07-18.
- A 1 t gravity tractor from July 2027 is not enough after one month and is after six.

**Synthetic observations** (976 archival brightness points)

| Law | One scale factor | One zero point per night |
|---|---|---|
| Hapke | RMS 0.099 mag (33 outliers excluded; 0.146 with them) | median 0.021 mag, RMS 0.087 |
| Lommel–Seeliger | median 0.22 mag | median 0.027 mag, RMS 0.089 |

The model shape was derived from data like these, so this tests the forward model rather than predicting independently. Delay-Doppler images for 2029 have no archival counterpart to compare with. The DAMIT tumbler model implies a diameter of 0.417 ± 0.014 km, larger than the 0.34 km radar value used elsewhere.

**Alert bot.** Run against live Sentry and Scout and a predicted occultation (dry run). Telegram, Discord and e-mail delivery were tested against local stand-ins only; no real message has been sent.

**Dashboard.** All five views (2029 flyby, Solar System, B-plane keyholes, occultation corridors, residuals) were checked in a headless browser, desktop and mobile. CesiumJS loads from a CDN with integrity hashes, so it needs a network connection.

**Telescope pointing.** Against Horizons for three times: astrometric position 0.000″, apparent place within 0.4″, Alt/Az within 0.4″. Slew, custom rate and site upload were tested on the INDI telescope simulator. The simulator stops short by the sidereal drift during a long slew; the client re-sends the target. ASCOM Alpaca was tested against a mock server only; confirm the RA rate sign on first use.

## 9. Neural surrogate

900 training and 200 independent test cases.

| Measure | Result |
|---|---|
| Recoil force error: median, 95th percentile, worst | 0.07 %, 0.30 %, **1.14 %** |
| Apophis drift, surrogate against solver | −190.67 against −190.61 m/yr (0.03 %) |
| Speed-up over the solver on one CPU core | about 900,000× |
| Radiative energy balance | within 0.09 % |

The gate asks for 1 % against the **CUDA** solver at 1000×. The reference here is the CPU solver (same temperatures as the CUDA kernels in emulation). A GPU would narrow the speed-up by an amount that was not measured. A million-clone Monte Carlo of A2 before and after the flyby runs in under a minute per epoch.

## 10. Rendering

| File in `outputs/video/` | Content | Resolution |
|---|---|---|
| `demo_reel_4k.mp4` (32 s) | title; Blender stills with slow zoom (closest approach, B-plane, keyholes, thermal); covariance collapse; occultation sweep; credits | 3840×2160, 60 fps, all native |
| `flyby_preview.mp4`, `thermal_preview.mp4` | full Blender motion | 1280×720 |
| `occultation_preview.mp4`, `covariance_collapse_preview.mp4` | Matplotlib animations | 1280×720 |

The full-motion Blender scenes exist only at 1280×720: one 4K frame takes about six minutes on this machine, so a 300-frame 4K flyby would take 30 hours.

## 11. Performance targets not demonstrated

- No GPU: the CUDA kernels have not run on hardware, and no speed figure for them is claimed.
- A 100,000-clone keyhole run takes about six minutes on four CPU cores, so no GPU-scale figure is shown.
- Blender's OptiX denoiser needs NVIDIA hardware; OpenImageDenoise is used instead.

## 12. Tests

`python -m pytest tests`: 49 pass. They cover time scales, integrator reversibility and the watchdog, relativity, forces, orbit recovery from synthetic data, observation weighting and the anomaly gate, Lambert, the thermal solver, CUDA emulation against CPU, tumbling, entry and the impactor handoff, B-plane geometry, the surrogate's gradients, the unscented update, radar and lightcurve synthesis, alert channels, telescope rate conventions, safety refusals and clients. Tests that need downloaded data or the INDI simulator are skipped when these are missing.
