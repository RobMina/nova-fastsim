# On-device, differentiable detector simulation (`novafastsim_detsim`)

Goal: the whole Near Detector simulation — primary particles to read-out cells to event-level reconstruction —
runs on the accelerator in JAX, in float32 or float64, and is differentiable end to end: in the response
parameters (light yield, attenuation, quenching, electronics), in the shower and range model parameters, and in
the particle kinematics (vertex, direction, energy). The stock collaboration simulation is the validation
reference for this package, not part of its runtime.

## Who owns what

| Layer | Owner |
|---|---|
| Particles, deposits (mean tracks and showers), plane/cell geometry, energy sharing, reco, calibration fits | this package |
| Cell definition (`Cell`, `nova_cell_tdr`), cell optics (Birks quenching, looped-fibre transport, `CellTable`), NOvA APD + front end (expected, sampled, `PhotosensorBackend`) | [scint-fibre-fastsim](https://github.com/RobMina/scint-fibre-fastsim): `geometry.cell`, `response.cell`, `backends.nova_apd` |
| Fitting and gradient-check tooling | hep-simlib (`fit`, `testing`) |

Parameters `optics.<field>` and `apd.<field>` are scint-fibre-fastsim's `CellOptics` and `APDParams` fields in its
units (mm, ns, MeV); the detector config passes them through unchanged. The default cell cross-section, wall and
fibre come from `nova_cell_tdr()`.

## Chain

```text
Particles [N]            from_bdnmc (generator rows, on device) | from_hepevt (text) | make (arrays)
   │ deposits            mean track (range table) + mean EM shower (quadrature) → Segments [S]
   ▼
Segments [S]             p0, p1, edep, t0, t1, kind, mask
   │ geometry.pieces     segment ∩ (plane window × cell window) → path length, along-cell distance
   ▼
pieces [S, K]            mass-weighted energy share per cell
   │ scintfibrefastsim.response.light   Birks quenching, looped-fibre collection and delay (analytic or CellTable)
   │ × apd.qe, scatter-add
   ▼
Response [P, C]          edep, evis, expected PE, light-weighted time, expected DCS peak, hit probability
   │ nova_apd.expected   expected DCS peak, hit probability     (scintfibrefastsim.backends)
   │ nova_apd.sample     Poisson PE, APD excess noise, per-sample noise, DCS threshold, time jitter
   ▼
Hits [P, C]              pe, adc, time, hit
   │ reco                attenuation-corrected calorimetric energy, view regressions → direction, θ²
   ▼
event quantities         E, θ, Eθ²
```

Everything has fixed shapes, so one event is one `jit` call and a batch is `vmap` over a leading axis
(`expected_batch`, `sampled_batch`). `expected` is deterministic; `sampled` draws around it and its mean is the
expected response (tested). With `Settings.n_stoch > 0`, `sampled` also draws the showers' deposits
(`sampled_deposits`, the stochastic tier); with `Settings.track_stoch` it steps the charged tracks and draws their
secondaries. Every draw uses fixed random keys, so it is differentiable in the parameters. Fits use the expected response with a Poisson likelihood (or the hit probability as a
detection term) and never differentiate the sampled chain, following the hep-simlib calibration design.

## Models

| Stage | Model | Differentiable in |
|---|---|---|
| Geometry | planes of extruded cells, views alternating; scintillator interior `cell_width × cell_depth`, inert webs and faces; path length = overlap of three parameter intervals. A tabulated detector can have planes with fewer cells (padded with zero-width cells), a cell length per plane (`plane_length`), explicit region boxes of plane material (`regions`, so empty space beside a partial-height section is not taken as wall) and absorber boxes (`absorbers`, e.g. muon-catcher steel) | segment endpoints (piecewise linear: kinks where an endpoint crosses a wall) |
| Tracks (μ, π, K, p), expected path | straight line; mean CSDA loss from a Bethe + Sternheimer table in scintillator-equivalent column density (`rho_stop` in the region boxes, `rho_abs × stop_abs` in absorber boxes, none elsewhere); stopping muons add the mean Michel deposit (with `track_stoch`) | vertex, direction, energy, `rho_stop`, `rho_abs`, `stop_abs` |
| Tracks, sampled path (`Settings.track_stoch`) | stepped every `track_step` cm with `lax.scan`: Moyal (Landau) straggling of each step's loss (`track_xi_scale`), Highland scattering over the accumulated path in radiation lengths (`track_ms_scale`), range straggling from the drawn losses; muons that stop decay at rest (μ⁻ capture with `mu_capture_mix` / `mu_capture_abs`) into a Michel electron. With `subcritical_tracks`, electrons below E_c are stepped tracks (electron range table: Møller collision loss plus radiative loss) instead of showers. With `n_delta` / `n_brem`, heavy tracks emit δ-rays above `delta_tcut` and electron tracks bremsstrahlung photons above `brem_kmin`; secondary electrons are stepped (`secondary_steps`, `secondary_step`) or showered above E_c, photons travel to their first interaction (Klein–Nishina Compton plus pair production on a `photon_steps` grid) and give their energy to one electron. No hadronic interactions | every parameter at fixed random numbers |
| EM showers (e±, γ) | gamma longitudinal profile, t_max = ln(E/E_c) ∓ 0.5 + `shower_tmax_shift` (Longo–Sestili form); electrons add an on-axis ionisation head of E_c per X0 over the first `head_x0` X0, taken from the shower energy; two-component radial profile of the Grindhammer–Peters form in Molière radii, widths scaled by `lat_core` and `lat_tail` and the core fraction by `lat_pcore`; fixed quadrature (`n_long × 2 n_rad × n_phi` short segments along the axis). The extras are neutral at their defaults (0, 0, 1, 1, 1) | vertex, direction, energy, `x0`, `ec`, `rm`, `shower_b`, `z_eff`, the extras |
| Stochastic deposit tier (sampled path, `Settings.n_stoch > 0`) | each shower's maximum shifted by `stoch_tmax_sigma` X0 × a standard normal; the fraction `stoch_frac` of its energy in up to `n_stoch` straight charged-track pieces of length `stoch_len` at `stoch_dedx` MeV/cm (the track-length picture of a low-Z shower: cells crossed by tracks, not a thin haze), centred by inverse-CDF draws from the mean profile and tilted from the axis by a Rayleigh angle of scale `stoch_theta`; the rest stays in the mean shower (`stoch_frac` 1 leaves no smooth remainder). The piece count follows the energy; a shower that needs more than `n_stoch` pieces gets hotter pieces instead. Pieces stop and quench as tracks by default, as shower particles with `stoch_as_shower`, or with the shower's inert stopping and their own dE/dx for quenching with `quench_own_dedx`. With `n_shower_photons > 0` the fraction `stoch_gamma_frac` of the shower energy is emitted as transported photons (1/k² from `shower_photon_kmin` to E_c, isotropic, origins drawn from the profile), whose first-interaction electrons are stepped as sub-critical tracks; the pieces carry the rest. Every draw conserves energy; the mean of draws follows the expected shower (tested). Off by default: `sampled` then uses the expected deposits | every parameter at fixed random numbers (reparameterised draws) |
| Energy sharing | a segment's energy is shared over the materials it crosses (scintillator, inert walls, absorber boxes) in proportion to density × relative stopping power; shower segments scale the inert ratio by `shower_inert_scale` (low-energy shower particles favour a higher-Z inert material). Showers in an absorber keep the plane mixture's X0 and Molière radius (limitation) | `rho_*`, `stop_inert`, `stop_abs`, `shower_inert_scale` |
| Quenching (scint-fibre-fastsim) | Birks–Chou with `optics.birks_kb`, `optics.birks_kc`; tracks use their own dE/dx, shower segments `shower_dedx` | all three |
| Fibre (scint-fibre-fastsim) | looped fibre, both ends on one pixel: half the light travels `d`, half `fibre_length − d`; two-exponential attenuation; light-weighted delay. Or a `CellTable` (`params["optics_table"]`): collection and delay vs distance, interpolated | analytic: `optics.*`, along-cell position; table: table values, `optics.yield_per_mev`, position |
| Channel efficiency | optional `channel_eff [P, C]` multiplies the light | each channel |
| APD + front end (scint-fibre-fastsim) | QE; unit-peak CR-RC shaper, samples every `tick`, dual-correlated sampling with `dcs_lag`; expected DCS peak; hit probability = average over the charge fluctuation (gamma-shaped, variance F·PE; Gauss–Hermite through Wilson–Hilferty) of P(any DCS sample > threshold) with per-sample noise. Agrees with the sampled hit rate within 0.03 near threshold. Optional ADC ceiling (`apd.adc_max`, spread `apd.adc_max_sigma`; none by default): the recorded ADC is capped, a saturated hit's charge grows as `apd.sat_recovery` × ln(peak / ceiling), and the expected ADC is E[min(ADC, ceiling)]. Optional board crosstalk (`Settings.apd_group` cells of a plane per APD / front-end board, `apd.crosstalk`; off by default): each channel's charge is reduced by `apd.crosstalk` times the summed charge of the other channels on its board | `apd.*`, hit time |
| Reco | per view weighted regression of u on z → direction; each view's cells attenuation-corrected at the other view's centroid → visible energy; `reco_scale` | the charges, hence everything above |

### Speed settings (opt-in; the results do not change)

- `Settings.segment_capacity` (default 0 = off): the sampled path keeps at most this many segment rows per event, the
  ones that carry energy, before the cell overlaps are computed. Rows without energy add exact zeros, so the response
  is unchanged while nothing is dropped; `diag["capacity_overflow"]` counts dropped rows (`diag["e_dropped"]`: their
  energy, which is lost) and must be 0. Not used for the expected (mean) deposits.
- `Settings.channel_capacity` (default 0 = off): the expected front end is evaluated only on the lit channels (charge
  above zero after the board coupling), at most this many per event; every other channel gets the value of a
  zero-charge channel, which does not depend on the time. `diag["channel_overflow"]` counts lit channels beyond the
  capacity and must be 0.
- `Settings.readout_capacity` (default 0 = off): `sim.sampled` draws the photoelectron counts of the sampled read-out
  for the lit channels only (expected photoelectrons nonzero in float32), at most this many per event, through
  scint-fibre-fastsim's `nova_apd.sample_live`, which gives the hits of the dense draw bit for bit (same random
  numbers). It needs jax >= 0.12.1 (hence Python >= 3.12) and raises on an older JAX. The gain, noise
  and time draws stay dense: an unlit channel can still fire on noise. `diag["readout_overflow"]` counts lit channels
  beyond the capacity (they get no photoelectrons) and must be 0.
- `Settings.photon_capacity` (default 0 = off; with `n_shower_photons` > 0): each shower call (the primary particles'
  showers, the secondaries' showers) searches for a conversion and steps only the first this-many live shower
  photons, with the random numbers of all its slots, so a kept photon gives exactly the segments it gives without the
  capacity and the dead slots (non-showering particles, unused budget) give none. `diag["photon_overflow"]` counts
  live photons beyond the capacity (`diag["e_photon_dropped"]`: their energy, which is lost) and must be 0. The
  sampled path through `sim.sampled_deposits` only; the deposit functions refuse it without a diagnostics dict.
- `Settings.primary_shower_capacity` and `Settings.secondary_shower_capacity` (default -1 = off; stochastic tier):
  the primary particles' shower call, and each secondaries' shower call (Michel electrons, delta rays), gives a
  sampled shower (mean part, pieces, photons) to at most this many showering particles, the first in order, with the
  random numbers they get without the capacity, so a kept shower gives exactly its segments and the other slots give
  none; 0 drops the call's shower parts (a sample whose primaries never shower, such as a muon gun, needs no primary
  shower slots). `diag["shower_overflow"]` counts showering particles beyond the capacity (`diag["e_shower_dropped"]`:
  their energy, which is lost) and must be 0. The sampled path through `sim.sampled_deposits` only, like
  `photon_capacity`, with which it combines.
- `Settings.primary_brem` (default True) and `Settings.brem_photon_capacity` (default 0 = off; with `n_brem` > 0):
  without primary brem the primary tracks emit no brem photons (their slots stay, dead, so the other draws are kept;
  only the capacity removes them from the photon stepping; a sample whose primaries are muons has none to
  fill; `diag["brem_overflow"]` counts primary electron tracks, which would then lose that energy on the track, and
  must be 0); with the capacity only the first live brem photons of an event (primary tracks and secondary electrons)
  are converted and stepped, with the random numbers of all their slots, so the kept photons give exactly their
  segments (`diag["brem_photon_overflow"]` and `diag["e_brem_photon_dropped"]` report the rest, lost, and must be 0).
  The other draws of the event are unchanged by either. The sampled path through `sim.sampled_deposits` only.
- `Settings.block_windows` (default off): blocks of segments known to be short use smaller plane and cell windows
  (the same overlaps up to round-off in the sums over a segment's pieces).
- `Settings.scan_unroll` (default 1): the stepping scans (tracks, secondary and photon electrons) run this many steps
  per loop iteration, so the compiler can fuse across steps and a batch launches fewer kernels. The steps, their
  random numbers and their order are the same; results agree up to round-off, gradients included.

`Settings.shower_dtype = "float32"` (default `""`: the run's float type) is an approximation, not a speed setting
of the list above: in a float64 run the sampled showers (draws, profiles, pieces, shower photons and their electrons)
are computed in float32 and their segments join the float64 tracks, accumulation and gradients. The showers are then
those of a float32 run (other draws, float32 round-off), so the run is no longer float64 throughout; its records say
so. Which particles shower (against the critical energy) and the shower-capacity accounting stay float64, as for the
tracks; the photon-capacity accounting is that of the float32 photons, summed in float64. No effect in a float32 run.

Speed presets set these per sample: `speed_preset(detector, "muon")` (single muons: `segment_capacity` and
`channel_capacity` 512, `photon_capacity` 64, `primary_shower_capacity` 0, `brem_photon_capacity` 32,
`readout_capacity` 512, `scan_unroll` 4) and `"electron"` (`segment_capacity` 2048, `channel_capacity` 1024,
`secondary_shower_capacity` 0, `readout_capacity` 1024, `scan_unroll` 4). `readout_capacity` is set only where the
live photoelectron draw reproduces the dense one (scint-fibre-fastsim's `live_poisson_supported()`: jax 0.12.1 with
partitionable threefry); elsewhere `speed_preset` warns and keeps the detector's value (0 by default), which gives the
same hits drawn densely. Apply presets with `speed_preset`, not by unpacking `SPEED_PRESETS`, and note that a detector
saved with a live `readout_capacity` refuses to sample on a JAX without the live draw;
`SPEED_HIT_CAPACITY` holds the matching hit capacity for `sim.sparse_hits` (512 and 1024), and the throughput
harness takes `--preset`. They change only the work done: every capacity fails closed, so a preset gives the plain
settings' response up to round-off (`scan_unroll`; tested for muons and for an electron whose shower is all pieces) or
its diagnostics say it did not (an electron under the muon preset reports its shower in `shower_overflow`; so does a
Michel or delta-ray electron above the critical energy under the electron preset). The muon capacities were sized on a
muon-gun sample; the brem-photon capacity acts only on events with more brem-photon slots than it (`n_brem * (2 +
n_delta)` per particle row). The electron preset's secondary showers cannot occur in an electron-only sample (electrons
emit no delta rays, and Michel electrons come only from muons). Its segment capacity was sized on a model whose showers
are all pieces (`stoch_frac` 1): with a mean-shower part, one shower needs `n_long * 2 n_rad * n_phi` rows (2304 at the
default binning) and `capacity_overflow` reports it. Check the overflow counters on another sample or model.

The cell lookup inside a plane is a binary search over the cell edges; it gives the same cells as the comparison it
replaces (tested, ties and NaN included). The capacities keep the gradients (tested). Size them from the overflow
counters of a representative sample: a capacity that overflows loses energy or light.

## Detector description

`Detector(geometry, settings)` is static (a jit argument); parameters are a dict of arrays. Defaults are a
public caricature: cell interior 3.9 × 6.6 cm, 0.7 mm looped fibre and the ND front-end sampling of public papers
(e.g. arXiv:1807.02665); generic liquid scintillator, PVC, fibre and photodetector constants. They are **not** the
collaboration's geometry, materials or calibration. The private inputs bundle provides a detector-config JSON:

```json
{"geometry": {"n_planes": 192, "n_cells": 96, "cell_width": 3.9, "readout_end": [1, 1]},
 "settings": {"n_long": 64},
 "materials": {"inert": {"density": 1.4, "x0": 24.0}},
 "params": {"optics.yield_per_mev": 11.8, "optics.atten_long": 7000.0, "apd.threshold_pe": 10.0}}
```

`materials` overrides fields of the scintillator, inert and absorber materials (density g/cm³, `x0` g/cm², `ec` MeV,
`stopping` MeV cm²/g); `x0`, `ec`, `rm`, `rho_*`, `stop_inert` and `rho_stop` are derived from them and the
geometry's scintillator fraction, and `params` can still override any of them. A material given as an element
`composition` gets its minimum-ionisation stopping power from the Bethe formula (`ranges.material_from_composition`,
`ranges.mip_stopping`). A tabulated description (`config.load_description`) fills `materials` from its per-material
density and radiation length, and can describe ragged planes, region boxes and absorber boxes (a muon catcher).

`config.load(path)` fails closed on unknown keys. `python -m novafastsim_detsim describe [--config F]` prints the
resolved description.

## Validation status

| Check | State |
|---|---|
| Geometry: axial and transverse exact cases; random-segment scintillator fraction; window overflow | pytest |
| Energy closure: contained track = kinetic energy; contained shower = kinetic energy; scintillator + inert = total | pytest |
| Shower depth: mean depth = (a/b) X0; photon − electron = 1 X0 | pytest |
| Sampled mean = expected (PE); sampled hit rate = Σ hit probability | pytest |
| Stochastic tier: energy closure per draw (f32, f64); mean of draws = expected profile; clumpier cells; depth spread from `stoch_tmax_sigma`; gradients at fixed keys | pytest |
| float32 vs float64 | pytest (PE to 1e-3) |
| Autodiff vs central differences: kinematics, response parameters, shower parameters | pytest (hepsimlib.testing) |
| Calibration closure: light yield and long attenuation from Poisson-sampled muons (hepsimlib.fit) | pytest |
| Cell response = scint-fibre-fastsim `light` × QE cell by cell; `CellTable` path = analytic path | pytest |
| Cell optics and APD (FD gradients, sampled vs expected, backend over arrivals) | scint-fibre-fastsim pytest |
| Cell optics and front-end timing against public NOvA data (Test Beam cell, fibre attenuation curve, a Far Detector cell, ND and FD timing resolution), criteria declared first | scint-fibre-fastsim [`validation/nova_cell`](https://github.com/RobMina/scint-fibre-fastsim/tree/main/validation/nova_cell) and the NOVA-CELL benchmark. Train references pass. Test references fail: the fibre-spool attenuation over-attenuates a 15 m cell, and timing between 30 and 400 PE is too optimistic. The sampler's timing is now fitted to the ND curve, but does not transfer to the FD (see limitations 4 and 8) |
| Reco: attenuation correction closes on visible energy; θ² within 25 % for a 0.15 rad shower | pytest |
| Stepped tracks, secondaries, shower photons, materials from composition, piece kinds | pytest (energy closure per draw, f32 and f64, gradients at fixed keys) |
| Against the stock simulation | **in progress**: the D1 benchmark ([`benchmarks/d1`](../benchmarks/d1)) runs the same HEPEVT electrons and single muons through the stock simulation and through detsim on the real ND description, and compares truth deposits per cell (level 1) and cell hits (level 2) on test chunks after fitting on train chunks, in both floats. Each study declares its change, tests and expectations in a criteria file before it runs; stock data and scores stay in a private record. Most level-1 and level-2 histograms still differ from stock beyond the declared criteria. Not yet compared: hadrons, the overlay with beam spills, reconstruction and selection variables |
| Accelerator throughput | laptop CPU, mean showers on the public caricature: ~160 events/s (sampled chain + reco, 18 432 channels, both dtypes). With the stochastic showers and 768 photon slots on the real ND description, the deposit draw alone runs at about 3 events/s per CPU core (float64) and takes about 12 GB per 25-event batch. GPU not measured |

## Limitations (in order of what to replace)

1. **Sampled showers are parametrised, not transported.** The stochastic tier (charged-track pieces drawn from the
   mean profile, plus transported shower photons) gives shower-to-shower fluctuations and is fitted to the stock
   simulation on train events, but its cell spectrum, lateral spread and hit-energy distribution do not yet match
   stock across energies (D1 benchmark). A shower that needs more than `n_stoch` pieces gets hotter pieces. The
   alternative is still open: Geant4-matched kernels (hep-simkernels e± stepping, with photon processes) or a
   recorded hep-simlib component bank, sharing the `Segments` interface. The mean model stays the differentiable
   surrogate.
2. **No hadronic interactions.** The sampled path steps charged tracks with straggling and scattering and draws
   muon decay, δ-rays and bremsstrahlung photons, but π and p do not interact, and the expected path keeps straight
   mean-loss tracks. Muon radiative losses are ignored.
3. **Single hit per cell, no noise.** Pulses from separate times in one cell are merged at the light-weighted
   time; no pile-up, no noise hits, no dead channels beyond `channel_eff`.
4. **Cell optics are analytic, and their defaults are not tuned to NOvA.**
   - The `CellTable` path is in place. The table should come from scint-fibre-fastsim's photon Monte Carlo of the
     NOvA cell (liquid scintillator, PVC walls, looped Y11 fibre). That needs the kernel to model a cell; its
     transport is built for the extruded strip today.
   - Against public data, the looped two-exponential form fits a 2.6 m and a 15 m cell, but with an in-cell
     attenuation (about 40 % short component, 2 m and 10 m). The fibre-spool curve over-attenuates a 15 m cell.
   - The package defaults give 0.37 of the Test Beam light, so a detector config must set `optics.*`.
5. **Hard cell walls** make the response piecewise linear in segment positions. Gradients are exact almost
   everywhere but rough at the cell scale; an optional wall-smoothing width is a planned knob for optimisation
   problems that need smooth objectives.
6. **No survey alignment.** A tabulated description can carry a muon catcher (absorber boxes and its own planes)
   and region boxes; showers inside an absorber still use the plane mixture's X0 and Molière radius. Per-plane
   offsets are the next differentiable geometry parameters.
7. **Reco is a stand-in.** It gives differentiable E and θ² for sensitivity and design studies, not the
   collaboration's reconstruction.
8. **Sampled hit times follow a Near Detector fit, not a validated front-end model.**
   - The sampler jitters times by scint-fibre-fastsim's `nova_apd.time_resolution`: the front-end Cramér–Rao bound,
     plus (`apd.time_kappa` x `tau_rise`)^2 / PE, plus `apd.time_floor`^2, combined in quadrature.
   - Its defaults (0.449, 6.09 ns) are fitted to the public ND resolution curve and are within about 25 % of it from
     12 to 400 PE. (The previous `apd.time_res / sqrt(PE)` gave 2.6 ns at 15 PE, where the ND measures about 27 ns.)
   - The same form does not carry over to the Far Detector front end: the declared test fails. Between 12 and 100 PE
     the data fall faster than this form allows, roughly as PE^-0.75.
   - A front-end model that explains that dependence is open.

## References (public)

- E. Longo and I. Sestili, Nucl. Instrum. Meth. 128 (1975) 283 — longitudinal profile.
- G. Grindhammer and S. Peters, arXiv:hep-ex/0001020 — parametrised showers.
- Particle Data Group, *Passage of particles through matter* — Bethe formula, Sternheimer density effect,
  material constants.
- NOvA public papers on detector construction and electronics (e.g. arXiv:1807.02665) — cell and readout scales.
