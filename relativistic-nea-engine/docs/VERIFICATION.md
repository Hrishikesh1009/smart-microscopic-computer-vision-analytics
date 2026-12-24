# Verification report

What was built, what was measured, and what did not meet the blueprint. Numbers come from the files in `outputs/`. Run date: December 2026, on a 4-core Linux machine with **no GPU**.

## Summary

| Area | Result |
|---|---|
| Trajectory against Horizons (< 50 m) | **Pass** for Apophis with a fitted start; **fail** for Bennu |
| Orbit determination from raw astrometry | **Pass**, two independent estimators agree |
| Yarkovsky drift against published values | Within 5 % |
| YORP | Not predictive |
| Keyholes | Found and resolved to 5 m; comparison with a live Sentry geometry not possible |
| Occultation timing (< 0.1 s) | **Pass with JPL's orbit**; **fail with this engine's own orbit** |
| Occultation path (< 100 m) | 33–257 m with JPL's orbit; 1.6–2.5 km with own orbit |
| CUDA kernels | Compile; checked in CPU emulation; **never run on a GPU** |
| 4K, 60 fps | Frames and encoder verified on stills and previews; **no full-length 4K master rendered** |

## 1. Trajectory residuals against Horizons

`python scripts/validate_horizons.py`. "Unfitted" starts from the Horizons state vector. "Fitted" adjusts only the initial state by least squares, with all forces unchanged.

| Arc | Unfitted RMS | Fitted RMS | Verdict |
|---|---|---|---|
| Apophis 2019–2029 | 66.8 m | 28.8 m | pass (fit) |
| Apophis 2016–2026 | 336 m | 28.2 m | pass (fit) |
| Apophis 2024–2034, through the flyby | 116 km | 20.9 m | pass (fit) |
| Bennu 2005–2015 | 44.6 km | 166 m | **fail** |

- Through a flyby, a metre-level start error grows to kilometres, so the unfitted figure measures the start vector as much as the model.
- Without the 16 asteroids the Apophis errors are 208 m, 335 m and 1067 km. With relativity from the Sun only: 179 m, 170 m and 2283 km.
- Bennu: JPL's solution uses DE424, a much larger perturber set and its own thermal model. This blueprint's force model cannot reproduce it at 50 m.
- The ephemeris reader agrees with the ASSIST library exactly, all 27 GM values match the DE441 header, and integrations agree with ASSIST to centimetres without asteroids.

## 2. Orbit determination

| | Apophis | Bennu |
|---|---|---|
| Observations (optical + delay + Doppler) | 9519 + 20 + 30 | 603 + 22 + 7 |
| Rejected | 69 | 16 |
| Normalised RMS | 0.353 | 0.417 |
| Optical RMS (RA, Dec) | 0.506″, 0.466″ | 0.501″, 0.330″ |
| Difference from JPL position | 1.31 km (1σ 0.78 km) | 33.2 km (1σ 10.9 km) |
| A2 (au/d²) | (−2.934 ± 0.020)×10⁻¹⁴ | (−4.526 ± 0.024)×10⁻¹⁴ |

- Apophis JPL A2 is −2.902×10⁻¹⁴: within 1.1 %, about 1.6σ.
- Bennu differs from JPL by 3σ: the JPL solution has a different model (see above).
- **Held-out test:** seven occultation positions not used in the Apophis fit are matched to 7–27 milliarcseconds. Including them: 171 m from JPL, σ 118 m.
- **Unscented filter** (`analysis/ukf_orbit.py`): A2 = (−2.934 ± 0.020)×10⁻¹⁴, 1.08 km from JPL, σ 0.76 km, in agreement with least squares. It needs the newest-first order: taken in date order the A2 uncertainty comes out 8 times too large.
- Adding stellar aberration raises Apophis residuals to 15.6″ and 6.5″, which confirms it must not be applied.
- Debiasing changes the Apophis result by 27 m and Bennu's by 12 km.

## 3. Thermophysics

| | Model | Published |
|---|---|---|
| Bennu da/dt | −276.5 m/yr | −284.6 ± 0.2 (Farnocchia et al. 2021) |
| Apophis da/dt | −189.7 m/yr | −199.0 ± 1.5 (Pérez-Hernández and Benet 2022) |
| Bennu YORP | −0.69×10⁻⁶ °/d² | +3.63×10⁻⁶ (**wrong sign**) |
| Energy imbalance | ≤ 0.04 % | |

Bennu's inputs are measured. Apophis' density and thermal inertia are **not measured**; 2400 kg/m³ and 600 were chosen within published ranges, so its agreement is a consistency check, not a prediction. The Fourier surrogate reproduces the solver's drift within 0.4 %.

## 4. Spin, tides and entry

- Tumbling model: precession period 27.356 h against 27.374 h published.
- 2029 closest approach: 2029-04-13 21:44:50.82 UTC, 38 011 km from the geocentre.
- Effect of the flyby over 200 spin phases (5th, 50th, 95th percentile): precession period afterwards 16.8, 25.8, 45.8 h; angular momentum change −41, +6, +62 %; axis tilt 1.7, 8.9, 23.8°.
- Drift before and after the flyby in the nominal case: −174.1 and −173.3 m/yr.
- Chelyabinsk check: 588 kt (observed 440–590), peak deposition 30.1 km (observed 29.7), 2.8 kPa at 40 km (observed 3.2).

## 5. Keyholes

100 000 clones to 2037, CPU, 382 s. No 2029 impacts. Nominal 2029 B-plane point: ξ = 9475 km, ζ = 47 362 km, σ_ζ = 634 m.

| Return | Width | Distance from the real orbit |
|---|---|---|
| 2036-04-13 | 620 m | 1956σ |
| 2037 | 576 m | 4008σ |
| 2054 | 26 m | 4098σ |

The 2037 and 2054 entries come from a 30 000-clone run to 2070 with 267 m spacing, which can miss narrow keyholes. These are **virtual impactors** far outside the uncertainty of the real asteroid. Apophis left the Sentry list on 2021-02-21, so no Sentry geometry exists to compare with.

The B-plane 1σ along ζ, refitting with data up to successive dates, falls from 6551 km (2004-12) to 0.64 km (2022-05).

## 6. Occultations

Seven observed Apophis events (2021–2022), predicted without using them in the fit:

| Orbit | Time error | Across-track error | Chord crosses the model shape |
|---|---|---|---|
| JPL | −0.096 to +0.048 s | 33–257 m | 5 of 7 |
| This engine | −1.13 to +0.03 s | 1.6–2.5 km (1σ 0.76–0.90 km) | 0 of 7 |

So the 0.1 s gate is met only with JPL's orbit. The own-orbit errors are about 2σ, which suggests its formal uncertainty is optimistic.

Search for January to June 2027: 690 events cross the Earth, 614 observable somewhere. The 12 listed tracks have 1σ across the track of 43–71 m from the fit that includes the occultation data. The first of these events will test the prediction for real.

## 7. Phase 5

**Deflection** (virtual impactor in the 2036 keyhole)

- Displacement along ζ per mm/s: 228 km (2027), 101 km (2028), 7.4 km (January 2029), 0.05 km (February 2029).
- Nonlinear check: 10.0879 km against 10.0879 km linear; the 2036 impact disappears.
- 570 kg impactor, C3 ≤ 30 km²/s²: latest launch to leave the keyhole 2028-07-23 (β = 1) or 2028-12-30 (β = 3.6).
- 1000 kg gravity tractor from July 2027: one month is not enough; six months clears the keyhole.

**Neural surrogate** — see the table in section 8.

**Synthetic observations** (976 archival brightness points)

| Law | One scale factor | One zero point per night |
|---|---|---|
| Hapke | RMS 0.099 mag (33 outliers excluded; 0.146 with them) | median 0.021 mag, RMS 0.087 |
| Lommel–Seeliger | median 0.22 mag | median 0.027 mag, RMS 0.089 |

The model shape was derived from data like these, so this tests the forward model rather than predicting independently. Delay-Doppler images for 2029 have no archival counterpart to compare with. The DAMIT tumbler model implies a diameter of 0.417 ± 0.014 km, larger than the 0.34 km radar value used elsewhere.

**Alert bot.** Run against live Sentry and Scout and a predicted occultation (dry run). Telegram, Discord and e-mail delivery tested against local stand-ins only; no real message has been sent.

**Dashboard.** All four views checked in a headless browser, desktop and mobile. CesiumJS loads from a CDN with integrity hashes, so it needs a network connection.

**Telescope pointing.** Against Horizons for three times: astrometric position 0.000″, apparent place within 0.4″, Alt/Az within 0.4″. Slew, custom rate and site upload tested on the INDI telescope simulator. The simulator stops short by the sidereal drift during a long slew; the client now re-sends the target. ASCOM Alpaca tested against a mock server only; confirm the RA rate sign on first use.

## 8. Neural surrogate

Pending: the surrogate was still training when this version was committed. No accuracy or speed figure is claimed yet.

## 9. Performance targets not demonstrated

- No GPU: the CUDA kernels have not run on hardware, and no speed figure for them is claimed.
- A 100 000-clone keyhole run takes about six minutes on four CPU cores.
- No full 4K video master: a 4K frame at 128 samples takes several minutes on this machine.
- Blender's OptiX denoiser needs NVIDIA hardware; OpenImageDenoise is used instead.

## 10. Tests

`python -m pytest tests` covers time scales, integrator reversibility, relativity, forces, orbit recovery from synthetic data, Lambert, the thermal solver, CUDA emulation against CPU, tumbling, entry, B-plane geometry, the surrogate's gradients, the unscented update, radar and lightcurve synthesis, alert channels, telescope rate conventions, safety refusals and clients. Tests that need downloaded data or the INDI simulator are skipped when these are missing.
