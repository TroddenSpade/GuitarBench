# GuitarBench

GuitarBench is a native Python desktop application for guided, component-by-component validation of guitar electronics. It records a dry mono input, analyzes the signal locally, and turns each measurement into a **Pass**, **Check**, **Fail**, or **Skipped** finding.

It includes a deterministic **Demo Guitar** input, so the complete interface, test queue, validators, and report exports can be used without an audio interface.

> **Important:** a passive guitar cannot be identified as a USB device by itself. GuitarBench detects the audio interface or input to which the guitar is connected, then validates the guitar by its acoustic/electrical response. It does not claim to identify pickup models or replace a multimeter.

## The workbench interface

The desktop UI is styled like an analog guitar repair bench: dark lacquered panels, mahogany grain, aged brass rules, cream service-sheet readouts, a VU-style input meter, and an oscilloscope trace. Supersampled instrument illustrations update with the configured pickup layout, and the body preview can be set to Les Paul, Telecaster, SG, Jazzmaster, or Stratocaster. The plan, measurements, and reports remain the same data-driven views used by the validators. A separate **Live monitor** page streams the input continuously for real-time level, pitch, brightness, and resonance while you play.

The original pick/strings/waveform brand assets are in `assets/guitarbench-logo.png` (horizontal logo), `assets/guitarbench-mark.png` (sidebar mark), `assets/guitarbench.png` (application icon), and `assets/guitarbench.ico` (Windows icon).

## What it tests

- Output path, usable signal level, clipping, noise floor, and mains-hum band energy.
- One to four pickups, with individual output and spectral-reference captures.
- Humbucker, P90, single coil, mini humbucker, Filter'Tron, Wide Range, Jazzmaster, lipstick, gold foil, active pickups, piezo, and custom/other types.
- Selector maps with zero to six positions, including common 2-pickup/3-way and 3-pickup/5-way layouts and fully custom routing.
- Master volume and a volume control for each configured pickup.
- Master tone, tested separately on every pickup it drives, plus a tone control for each configured pickup.
- Coil split for each pickup whose configured family is dual-coil/splittable.
- VariCoil switch and a VariCoil knob ladder across its full travel, with a direction check that the declared 0 end is the full humbucker.
- Phase and series/parallel switches for instruments with at least two pickups, including a phase-cancellation check when two pickups are combined.
- Cross-checks that catch swapped pickups, a partial short, an unmodified split, a master tone wired as a volume, and dead spots on a control sweep when the relevant reference data is configured.

Only controls enabled in the guitar profile are added to the test plan. Every selector throw and every applicable control receives guided steps and a validator.

## Live readout

The **Live monitor** can estimate where the pickup, VariCoil, tone, and volume sit while you play. It learns a small per-profile model from a bench run instead of a separate calibration wizard:

1. Run the bench for the guitar (at minimum the pickup tests; the VariCoil, tone, and volume sweeps sharpen the estimate).
2. On the **Test bench**, press **Build live readout**. The model is saved for the active profile.
3. Open the **Live monitor**. The readout shows the pickup (with a confidence), VariCoil, tone, and volume positions, plus any caveats.

This is a descriptive layer only. It never changes a pass/check/fail verdict, and the guided bench plus your ears stay authoritative. Tone and VariCoil both reshape the spectrum, so their positions are reported with a confidence and can blur into one another; rebuild the model whenever the guitar changes.

## Audio compare

The **Audio compare** page analyses two to ten existing recordings inside one project. It is intended for pickup/electronics comparisons such as before/after wiring changes, coil-split versus humbucker, or two guitars captured with the same chain.

Supported inputs are WAV, FLAC, MP3, AIFF/AIF and OGG. Uploaded files are copied byte-for-byte into project storage and their SHA-256 is recorded; the originals are never modified. Each recording can be named, described, tagged with recording conditions, marked as the reference, trimmed to an analysis region, previewed as a waveform and played back.

Preprocessing decodes to floating point, records metadata, measures DC offset and clipping/silence, corrects DC on a separate analysis copy, handles mono/stereo, and resamples to the configurable common rate (48 kHz by default). Optional high-pass/low-pass filters create a separate filtered copy only. **Primary analysis never applies denoise, EQ, compression, noise gate or AGC.** The app saves both an original-level analysis copy and a loudness-matched copy so volume effects and tonal differences are shown separately.

All analysis is local and implemented in pure NumPy, with SoundFile used for non-WAV decoding and ReportLab for PDF export:

- **Timing/alignment:** cross-correlation lag, waveform correlation, and comparable-performance warnings when alignment, duration or correlation is poor.
- **Signal and noise:** level, crest factor, dynamic range, clipping, DC, noise floor, broadband noise (narrow mains bands excluded), SNR, and configurable 50/60 Hz mains hum + configurable harmonics.
- **Tone, distortion and time:** average spectrum/PSD, spectral centroid and shape descriptors, eight guitar bands (20–60, 60–150, 150–400, 400–1000, 1–3k, 3–6k, 6–12k, 12–20k Hz), harmonic amplitudes, THD, THD+N, exploratory two-tone IMD, MFCC/chroma, DTW, attack/decay/sustain/release envelope segments, largest-note decay curve, musical features, and stereo balance/width/mid-side energy where applicable.
- **Pairwise evidence:** original-level differences are reported separately from loudness-matched differences. The comparison lists measured differences and a composite similarity distance; it does not claim that a measurable difference is audible.
- **Interactive views:** overlaid spectra (shape view), average PSD, waveform, spectrogram, matched band-energy bars, harmonic bars, RMS over time, centroid over time, short-time RMS envelope, attack/decay note envelope with detected segments, noise-floor spectrum, similarity distance matrix and pairwise metric heatmap. Mouse wheel zooms, toolbar buttons pan/zoom/reset, and dragging on a time-based view selects a time region that can be applied as a trim for A or B (analysis must then be re-run).
- **Listening tests:** open A/B listening (unscored), loudness-matched A/B listening, blind randomized A/B preference, and ABX with repeated randomized trials, confidence rating (1–5), detection percentage and binomial p-value. Original-level and loudness-matched trials are stored separately and never pooled.
- **Reports:** HTML and PDF reports include recording metadata, preprocessing, warnings, alignment, original-level differences, loudness-matched tonal comparison, band/harmonic/distortion/attack-decay/noise-hum/musical comparisons, similarity measurements, listening results, plain-English interpretation, limitations and confidence, with embedded charts.
- **Workspace steps:** 1 Recordings (upload, conditions, reference, trim and preview), 2 Analyse (run analysis, quality checks and collapsible analysis settings for target rate, mains frequency, thresholds, frame/hop, FFT, onset rise/gap, F0 search, harmonic count, hum harmonics, alignment and DTW limits, optional filters and band edges), 3 Compare (pair picker, plain-English verdict and findings, with Summary/Charts/Explore views), 4 Listen (playback mode, selectable test-mode cards and trial controls), and 5 Report (generate, open and preview reports).

For consistent comparisons, keep the same guitar, strings, pickup height, interface gain, cable and capture chain; disable amp simulators, EQ, compression, gates and normalization; use short consistent takes and mark one recording as the reference. If performances genuinely differ, alignment and comparability checks will warn and the tonal numbers should be treated with caution.

The comparison modules live in `guitarbench/compare/` and the page in `guitarbench/compare_page.py`; a module map is in `docs/audio-compare.md`.

**Stack note:** this is integrated into the existing Tkinter desktop app with a pure-NumPy engine plus SoundFile, ReportLab and Pillow. It does not use Streamlit, SciPy, librosa, pyloudnorm, Pandas, Plotly or Matplotlib; those requested capabilities are implemented locally instead (see `docs/audio-compare.md`).

## Quick start

### Requirements

- Python 3.10 or newer.
- Tkinter for the desktop interface.
- NumPy for signal analysis.
- Pillow for the anti-aliased instrument artwork.
- `sounddevice` plus PortAudio for physical audio hardware. Demo mode does not require PortAudio.
- `soundfile` for FLAC/MP3/AIFF/OGG decoding in Audio compare, and `reportlab` for PDF reports. WAV still decodes with the standard library.

### Linux (Debian/Ubuntu)

```bash
sudo apt install python3-tk libportaudio2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

On Fedora, the corresponding system packages are normally `python3-tkinter` and `portaudio`.

### Windows

Install a recent 64-bit Python from [python.org](https://www.python.org/downloads/) and enable Tcl/Tk during installation. Then, in PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

Current `sounddevice` Windows wheels normally include PortAudio. Allow microphone/input access when Windows asks; audio interfaces are exposed through the same privacy setting on some systems.

### macOS

Install PortAudio with Homebrew and use a Python distribution that includes Tk:

```bash
brew install portaudio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Grant the application microphone/input permission in macOS Privacy & Security settings if inputs do not appear or remain silent.

You can also launch with:

```bash
python -m guitarbench
```

GuitarBench needs a graphical desktop session. It is not a web server and does not require a browser.

## Connect a real guitar

The recommended signal path is:

```text
Guitar -> 1/4-inch TS instrument cable -> Hi-Z instrument input
        -> USB/audio interface -> GuitarBench mono input
```

A USB guitar cable or compatible digital guitar input can also work. A direct line input may be usable with a suitable preamp or DI, but a passive guitar should not be connected to a low-impedance microphone input.

1. Select the interface input in the sidebar and click **Connect input**. Inputs are listed from PortAudio; the app captures channel 1 as mono. Windows lists the same interface once per host API, so each entry is named like `WASAPI: Maono MIC In 1/2`, `MME: Maono MIC In 1/2`, `DirectSound: ...`, `WDM-KS: ...` — these are the same hardware offered through different drivers, not separate devices.
2. Disable amp simulators, effects, noise gates, automatic gain control, and exclusive-mode applications. An amp simulator holding the interface can leave the app with only the input's noise. Direct monitoring may remain enabled.
3. Start with moderate interface gain. A firm chord should have useful level without clipping; roughly -18 to -6 dBFS peaks is a practical target.
4. Select **Demo Guitar - Virtual Input** instead when rehearsing the workflow without hardware.

Never connect an amplifier speaker output, mains voltage, or tube-amplifier circuitry to an audio interface.

## Run a validation session

1. Open **Guitar setup**.
2. Name the profile, choose pickup count/types, and enable only the controls actually fitted.
3. Review every selector position. Each throw lists its expected active pickups; an empty throw means silent/off. **Rebuild from layout** restores generated defaults.
4. Optionally save DC resistance as reference metadata in kohm. It is not measured by the app, but the bench uses the entered values to sanity-check each pickup and to compare a split coil against its full pickup.
5. For a VariCoil knob, set how far the knob travels and how many ladder points to sample; the declared 0 end should be the full humbucker.
6. Save the profile, then continue to **Test bench**.
7. Choose **Run full bench**, or select a single component and choose **Run this test**.
8. For each step, set only the requested control, press **Capture sample**, and play a similar open chord with a consistent attack. The scope draws the incoming waveform live while it captures. For silence/noise tests, mute the strings and do not play.
9. Read the finding and press **Continue** when ready. Results do not disappear after a short timer.
10. Use **Save WAV** to export the last capture, or **Save baseline** to store the current results as the known-good reference for this profile. **Build live readout** saves the per-profile model the Live monitor uses to estimate the controls.
11. Open the **Live monitor** page to stream the input while you play. It shows level, pitch, brightness, resonance, and clipping in real time, plus the calibrated pickup/VariCoil/tone/volume readout.
12. Open **Reports** to inspect measurements, compare against the saved baseline, or export HTML, JSON, or CSV.

Selector validation is most informative after all individual pickup reference tests have completed. Running only the selector test can verify audibility, but exact routing comparisons will be marked as needing a check when references are unavailable.

If playing variation makes borderline readings noisy, raise **Takes per step** in **Settings** to 2-5: each step is captured several times and averaged, and the bench warns when the takes disagree.

### Result meanings

| Status | Meaning |
| --- | --- |
| **Pass** | The measured response met this test's acceptance criteria. |
| **Check** | A response was found, but it was modest, uncertain, clipped, or lacked enough reference information. Repeat or inspect it. |
| **Fail** | The expected signal or response change was absent or outside the acceptance range. |
| **Skipped** | The component was not validated. Skipped is never counted as a pass. |

Use consistent playing and repeat borderline results before opening the instrument. Playing dynamics, pickup height, interface gain, cable quality, active battery condition, and circuit design can all affect measurements.

## What acoustic validation cannot prove

GuitarBench evaluates the complete signal path at the time of the test. It cannot reliably:

- identify a pickup manufacturer or exact model;
- measure pickup DC resistance, potentiometer resistance, inductance, or capacitor value;
- prove the internal contact arrangement of a selector switch;
- distinguish every wiring fault from differences in playing or circuit design;
- certify scratchy/intermittent controls from a finite set of captures (the sweeps catch dead spots, not every intermittent contact);
- replace continuity, resistance, voltage, or electrical-safety measurements.

Use a multimeter or a dedicated test fixture for those checks. Active electronics also need an appropriate battery/power check under load.

## Demo mode

The demo backend synthesizes guitar-like responses for each requested action. It exercises the same session state machine, analyzer, validators, UI, and report writers as hardware capture.

Each simulated pickup is voiced from its type and its physical position, so a bridge pickup renders brighter and slightly hotter than a neck pickup. This lets the neck/bridge swap check pass on a correctly configured all-same-type set. The effect is deliberately strong to stay clear of the thresholds. Two pickups of the same type and the same position (for example a middle and a neck single coil) will still read as only slightly different, which is a limitation of the synthesizer rather than a wiring finding.

Demo measurements are explicitly identified as simulated in the interface and report input field. A successful demo run says nothing about a physical guitar.

## Reports and local data

Reports include the guitar profile, connected input name, summary counts, per-test findings, measurements, timestamps, and limitations. Audio samples are analyzed in memory and are not included in reports or saved by the application unless you explicitly export a **Save WAV** file from the bench.

Default application-data locations:

- Windows: `%APPDATA%\GuitarBench`
- macOS: `~/Library/Application Support/GuitarBench`
- Linux: `${XDG_CONFIG_HOME:-~/.config}/GuitarBench`

The folder contains `settings.json`, `profiles.json`, and `baselines.json`. Use **Settings -> Open data folder** to locate them. For portable testing or an isolated data directory, set `GUITARBENCH_DATA_DIR` before launch.

Profiles can be imported/exported as JSON. Import also accepts a GuitarBench JSON report and recovers its embedded `guitar` profile.

## Build a standalone executable

PyInstaller creates a native executable for the **current operating system and architecture**. It does not cross-compile.

```bash
python -m pip install -r requirements-dev.txt
python build.py
```

The default output is a single file:

```text
dist/GuitarBench        # Linux/macOS
dist/GuitarBench.exe    # Windows
```

Useful options:

```bash
python build.py --onedir       # folder distribution; often starts faster
python build.py --console      # retain a console for troubleshooting
python build.py --skip-tests   # package without running the unit suite first
```

The build includes the application icon and any PortAudio binaries supplied by the `sounddevice` wheel. On Linux, install the PortAudio runtime on the target machine for hardware capture. Build on the oldest Linux distribution/glibc version you intend to support. Windows and macOS executables should be built on their respective platforms.

Run the executable directly after building; Python is not required on the target computer. An executable built in Demo mode is not a separate variant—the same binary supports demo and hardware inputs when their runtime audio dependencies are available.

## Development and verification

```bash
python -m compileall -q guitarbench tests run.py build.py
python -m unittest discover -s tests -v
python build.py --skip-tests
```

The tests cover signal analysis and take averaging, demo audio and streaming, configuration repair, selector generation, all configured feature validators and the correctness cross-checks, session completion/skipping, baselines, JSON/CSV/HTML reports, and settings/profile persistence. Audio compare has its own suite in `tests/test_compare.py`, covering file preservation, preprocessing/loudness, features, alignment, original vs matched comparisons, listening-test statistics, project round-trip, and HTML/PDF report output.

Main modules:

```text
guitarbench/
  app.py          Desktop shell and device lifecycle
  audio.py        PortAudio, demo capture, and live streaming backends
  analysis.py     FFT, signal measurements, and take averaging
  models.py       Guitar/profile data model
  catalog.py      Pickup families and selector generation
  validators.py   Guided plan, response criteria, and correctness cross-checks
  session.py      Test queue/state machine
  storage.py      Profiles, settings, and saved baselines
  reporting.py    JSON, CSV, printable HTML, and baseline comparison
  compare_page.py Audio compare workspace (2-10 recordings, analysis, listening, reports)
  compare/        Pure-NumPy multi-recording loader, preprocessing, alignment,
                  segmentation, features, comparison, listening and HTML/PDF reports
  *_page.py       Tkinter pages (dashboard, setup, bench, live monitor, audio compare, reports, guide, settings)
assets/            Branding and the optional Linux Xft/Tk runtime
build.py           PyInstaller build launcher
tests/             Automated unit/integration tests
```

## Troubleshooting

- **Only Demo Guitar appears:** install `sounddevice` and PortAudio, reconnect the interface, verify OS input permissions, and rescan. The Settings page shows discovery errors.
- **Input opens but there is no signal:** confirm the interface's physical input/channel, guitar volume, cable, active battery, and input gain. Test another cable/input before changing the guitar.
- **Level moves with gain but the spectrum looks flat/noise-like:** close any amp simulator or other app using the interface (it may be holding the input), confirm the cable is in the captured channel, and check the input is a Hi-Z instrument input. If the readout is still flat, the guitar is not reaching the app.
- **Clipping or very hot signal:** lower interface gain and repeat. Do not compensate by changing guitar controls between paired steps.
- **Selector reports Check:** run all individual pickup tests first, verify the configured selector map, and repeat with consistent strums. Similar-sounding pickups can produce inconclusive acoustic comparisons.
- **Coil split is missing for a pickup:** its configured family must be splittable and coil split must be enabled in the profile. Actual hardware still needs suitable coil wiring and a split control.
- **Linux starts without hardware support:** install `libportaudio2` (or your distribution's PortAudio runtime) and restart GuitarBench. Demo mode remains available without it.
- **No window appears in a headless session:** run on a graphical desktop. For automated Linux UI smoke tests only, `xvfb-run -a python run.py` can provide a virtual display.
- **Linux Tk/font compatibility:** the app prefers its bundled Xft runtime for anti-aliased text on Linux distributions whose Python Tk lacks Xft. Set `GUITARBENCH_USE_SYSTEM_TK=1` before launch to bypass it and use the Python interpreter's standard Tk instead.
