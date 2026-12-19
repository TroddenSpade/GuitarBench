# Objective, evidence-based GuitarBench

## Why this document exists

GuitarBench should be a neutral judge. A profile must describe what the instrument
*is* (topology), not what result the user wants. Verdicts must come from
measurements and captures taken during the session, compared against generic,
versioned criteria — never from numbers copied from the expected answer and never
from thresholds edited to make one guitar pass.

This document records the design and the audit of the current code so the
implementation can proceed without inventing per-guitar rules.

## Design rules

1. **Profile = topology only.** Pickup ids/positions/families, selector map,
   controls actually fitted, VariCoil scope/targets/zero end/steps. No expected
   DCR values and no expected audio numbers.
2. **Evidence = what was measured now.** Audio captures (raw WAV + analysis
   metrics) and multimeter readings taken during the session, each tied to a
   condition (pickup, control position) and a timestamp. A value copied from a
   previous test or from the expected answer is not evidence.
3. **Criteria = generic, versioned, documented.** All thresholds live in one
   versioned module with units, rationale and calibration notes. They are frozen
   before a run and are not editable per guitar.
4. **Verdict = evidence + topology + criteria.** The profile cannot override
   evidence. If evidence contradicts the declared topology, the result fails or
   is inconclusive — it does not silently pass.
5. **Every verdict cites numbers.** A PASS/CHECK/FAIL must show the measured
   quantity, the criterion and the margin.
6. **Negative controls must fail.** Known-bad wiring (open coil, shorted coil,
   two series links tied together, reversed VariCoil end, no hum rejection, dead
   spot, wrong selector routing) must produce FAIL or CHECK in unit tests.
7. **Repeatability.** Capture each condition at least twice when possible;
   excessive spread becomes CHECK/INCONCLUSIVE instead of PASS.
8. **Blind capture.** Expected ranges/thresholds are not shown while capturing.
9. **Descriptive layers stay descriptive.** The classifier / live readout never
   changes a verdict.

## Three layers

### 1. Profile (topology)

- `pickups`: `id`, `position`, pickup family, whether it is splittable.
- `selector_map`: which pickup(s) each position connects.
- fitted controls: master/individual volume, master/individual tone, VariCoil
  knob/switch, coil split, phase, series/parallel.
- VariCoil: scope (`shared`/`per_pickup`), targets, which end is split or
  humbucker (`varicoil_zero`), number of sweep points.

Nothing in this layer answers "what should the measurement be?".

### 2. Evidence (session)

- Audio captures: raw samples, sample rate, action/condition, analysis metrics
  (`dbfs`, `peak`, `centroid`, `high_band_ratio`, `hum_dbfs`, band levels, etc.).
- Electrical measurements: DCR at defined conditions (pickup full, split,
  link-to-link), entered during the session with condition and time.
- Repeat captures are kept separately, not averaged away before repeatability is
  assessed.

### 3. Criteria (versioned module)

Generic physical/statistical rules, for example:

| Check | PASS | CHECK | FAIL |
|---|---|---|---|
| Split/full DCR ratio (two-coil pickup, one coil shorted) | 0.35–0.65 | 0.25–0.35 or 0.65–0.90 | ≥ 0.90 or < 0.25 |
| Link-to-link isolation (different pickups' series links) | > 1 MΩ (meter shows OL) | — | any finite low reading |
| Hum rejection, muted strings, same gain: split hum minus humbucker hum | ≥ 6 dB | 3–6 dB | < 3 dB |
| Audible signal (existing) | within level window, no clipping | quiet/clipping warning | unusable/no signal |
| VariCoil sweep | monotonic in declared direction, span over threshold, no dead spot | small span/uneven step | no change/direction reversed/dead spot |
| Repeatability | spread within tolerance | spread marginal | unstable |

These numbers are examples of the **kind** of rule the criteria module should
own. The final values must be calibrated on a reference corpus and frozen; they
must not be changed to satisfy one instrument.

## Checks a dual-coil VariCoil guitar should prove

1. **Electrical split.** Measure DCR of the pickup with VariCoil at the split
   end and at the humbucker end. Split should be roughly one coil (about 40–60%
   of series). If split ≈ full, the lower coil is still in circuit → FAIL.
2. **Link isolation.** The neck and bridge series links must not be connected.
   Measure between the two links: must be open (OL). This is multimeter evidence;
   the current app has no field for it.
3. **Hum rejection.** Strings muted, same gain: capture 50/60 Hz hum at the split
   end and at the humbucker end. Humbucker must be measurably quieter. This is
   the direct evidence for the humbucking function and is currently missing from
   the plan.
4. **VariCoil sweep.** Captures at every sweep point: direction matches
   `varicoil_zero`, change is monotonic, total span exceeds the criterion, no
   dead spots; repeatability checked.
5. **Pickup output.** Each pickup audible, clean, not clipping. Same-family
   bridge/neck comparison (bridge brighter) uses the captures, not profile
   numbers.
6. **Selector routing.** Every position compared with solo reference captures of
   the configured active pickups; combined positions checked for phase
   cancellation.
7. **Volume/tone.** Attenuation, treble cut, monotonicity, dead spots from
   captures.

## Audit of the current code

- `guitarbench/models.py`: `PickupConfig.dc_resistance` and
  `dc_resistance_split` are stored in the profile. `README.md` describes them as
  reference metadata that the app does not measure.
- `guitarbench/validators.py` `_evaluate_pickup` (around lines 761–810) uses the
  entered DCR values for the catalog-range check, the neck/bridge ratio and the
  split/full ratio. This is only objective if the numbers are fresh independent
  measurements; it is circular if they are copied from what the user expects.
- `guitarbench/validators.py` `build_test_plan` has `noise_floor` (one muted
  capture) but no split-vs-humbucker hum comparison. `guitarbench/analysis.py`
  already computes `hum_dbfs` for the 50/60 Hz region, so the validator can reuse
  it.
- Thresholds are numeric constants scattered through `validators.py` (for
  example around lines 584, 955–1013, 1051–1112, 1153–1200, 1292–1338,
  1437–1445). They are generic today but not documented or versioned.
- `guitarbench/reporting.py` summarizes statuses but does not produce an evidence
  ledger (measured value, criterion, margin) for each verdict.
- Current V100MU temporary profile: `varicoil_targets = ["neck"]` matches the
  temporary single-pot wiring, but the bridge still has
  `dc_resistance_split = 7.9` even though the bridge is not wired for splitting
  yet. For the temporary run this should be null; restore it when the dual-gang
  pot is installed. This is a topology correction, not a criteria change.

## Implementation plan

1. **Done (v1.0):** Add `guitarbench/criteria.py`: named, documented, versioned thresholds.
   Imported in validators without changing any existing numeric value.
2. **Remaining:** Move DCR measurements into session evidence (or mark profile DCR
   fields as "measured at setup" with source/time) so validators use captured
   evidence and the profile cannot pre-answer the test.
3. **Done (v1.0):** Add `varicoil_hum` test: muted-string steps at the split and
   humbucker ends, a validator using `hum_dbfs`, DemoBackend support, and unit
   tests for PASS / CHECK / FAIL and reversed end.
4. **Remaining:** Add negative-control unit tests for the remaining electrical
   faults: tied series links, open link, dead spot, wrong selector pickup.
5. **Remaining:** Add an evidence section to the report/CSV/HTML.
6. **Remaining:** Document the workflow in README: profile describes topology;
   measurements are evidence; criteria are frozen.

## Status of the temporary V100MU profile

For the temporary single-pot build the bridge `dc_resistance_split` is set to
`null` because the bridge is a fixed humbucker and is not connected to the
VariCoil pot. The measured 7.9 kΩ is recorded in the profile notes for the
future dual-gang build. `varicoil_targets` remains `["neck"]`.

## What this means for one run (no code change yet)

- Keep the app's criteria untouched.
- Clear or freshly re-measure any DCR values in Setup; do not type in expected
  values.
- Set the profile to the real temporary wiring: neck VariCoil, bridge fixed
  humbucker (bridge split value null).
- The VariCoil ladder, pickup, selector, volume and tone tests are audio-evidence
  based and are already usable.
- Hum rejection is not yet in the app's plan; until the new test is implemented,
  the external Audacity/analysis result is the evidence for it.
- Do not edit validator thresholds after seeing a result.
