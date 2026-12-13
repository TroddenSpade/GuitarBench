# GuitarBench

GuitarBench is a native Python desktop application for guided, component-by-component validation of guitar electronics. It records a dry mono input, analyzes the signal locally, and turns each measurement into a **Pass**, **Check**, **Fail**, or **Skipped** finding.

It includes a deterministic **Demo Guitar** input, so the complete interface, test queue, validators, and report exports can be used without an audio interface.

> **Important:** a passive guitar cannot be identified as a USB device by itself. GuitarBench detects the audio interface or input to which the guitar is connected, then validates the guitar by its acoustic/electrical response. It does not claim to identify pickup models or replace a multimeter.

## The workbench interface

The desktop UI is styled like an analog guitar repair bench: dark lacquered panels, mahogany grain, aged brass rules, cream service-sheet readouts, a VU-style input meter, and an oscilloscope trace. Supersampled instrument illustrations update with the configured pickup layout, and the body preview can be set to Les Paul, Telecaster, SG, Jazzmaster, or Stratocaster. The plan, measurements, and reports remain the same data-driven views used by the validators.

The original pick/strings/waveform brand assets are in `assets/guitarbench-logo.png` (horizontal logo), `assets/guitarbench-mark.png` (sidebar mark), `assets/guitarbench.png` (application icon), and `assets/guitarbench.ico` (Windows icon).

## What it tests

- Output path, usable signal level, clipping, noise floor, and mains-hum band energy.
- One to four pickups, with individual output and spectral-reference captures.
- Humbucker, P90, single coil, mini humbucker, Filter'Tron, Wide Range, Jazzmaster, lipstick, gold foil, active pickups, piezo, and custom/other types.
- Selector maps with zero to six positions, including common 2-pickup/3-way and 3-pickup/5-way layouts and fully custom routing.
- Master volume and a volume control for each configured pickup.
- Master tone and a tone control for each configured pickup.
- Coil split for each pickup whose configured family is dual-coil/splittable.
- VariCoil switch and VariCoil knob range.
- Phase and series/parallel switches for instruments with at least two pickups.

Only controls enabled in the guitar profile are added to the test plan. Every selector throw and every applicable control receives guided steps and a validator.

## Quick start

### Requirements

- Python 3.10 or newer.
- Tkinter for the desktop interface.
- NumPy for signal analysis.
- Pillow for the anti-aliased instrument artwork.
- `sounddevice` plus PortAudio for physical audio hardware. Demo mode does not require PortAudio.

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

1. Select the interface input in the sidebar and click **Connect input**. Inputs are listed from PortAudio; the app captures channel 1 as mono.
2. Disable amp simulators, effects, noise gates, automatic gain control, and exclusive-mode applications. Direct monitoring may remain enabled.
3. Start with moderate interface gain. A firm chord should have useful level without clipping; roughly -18 to -6 dBFS peaks is a practical target.
4. Select **Demo Guitar - Virtual Input** instead when rehearsing the workflow without hardware.

Never connect an amplifier speaker output, mains voltage, or tube-amplifier circuitry to an audio interface.

## Run a validation session

1. Open **Guitar setup**.
2. Name the profile, choose pickup count/types, and enable only the controls actually fitted.
3. Review every selector position. Each throw lists its expected active pickups; an empty throw means silent/off. **Rebuild from layout** restores generated defaults.
4. Optionally save DC resistance as reference metadata in kohm. It is not measured by the app.
5. Save the profile, then continue to **Test bench**.
6. Choose **Run full bench**, or select a single component and choose **Run this test**.
7. For each step, set only the requested control, press **Capture sample**, and play a similar open chord with a consistent attack. For silence/noise tests, mute the strings and do not play.
8. Read the finding and press **Continue** when ready. Results do not disappear after a short timer.
9. Open **Reports** to inspect measurements or export HTML, JSON, or CSV.

Selector validation is most informative after all individual pickup reference tests have completed. Running only the selector test can verify audibility, but exact routing comparisons will be marked as needing a check when references are unavailable.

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
- certify scratchy/intermittent controls from only two endpoint captures;
- replace continuity, resistance, voltage, or electrical-safety measurements.

Use a multimeter or a dedicated test fixture for those checks. Active electronics also need an appropriate battery/power check under load.

## Demo mode

The demo backend synthesizes guitar-like responses for each requested action. It exercises the same session state machine, analyzer, validators, UI, and report writers as hardware capture.

Demo measurements are explicitly identified as simulated in the interface and report input field. A successful demo run says nothing about a physical guitar.

## Reports and local data

Reports include the guitar profile, connected input name, summary counts, per-test findings, measurements, timestamps, and limitations. Audio samples are analyzed in memory and are not included in reports or saved by the application.

Default application-data locations:

- Windows: `%APPDATA%\GuitarBench`
- macOS: `~/Library/Application Support/GuitarBench`
- Linux: `${XDG_CONFIG_HOME:-~/.config}/GuitarBench`

The folder contains `settings.json` and `profiles.json`. Use **Settings -> Open data folder** to locate them. For portable testing or an isolated data directory, set `GUITARBENCH_DATA_DIR` before launch.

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

The tests cover signal analysis, demo audio, configuration repair, selector generation, all configured feature validators, session completion/skipping, JSON/CSV/HTML reports, and settings/profile persistence.

Main modules:

```text
guitarbench/
  app.py          Desktop shell and device lifecycle
  audio.py        PortAudio and demo capture backends
  analysis.py     FFT and signal measurements
  models.py       Guitar/profile data model
  catalog.py      Pickup families and selector generation
  validators.py   Guided plan and response criteria
  session.py      Test queue/state machine
  reporting.py    JSON, CSV, and printable HTML reports
  *_page.py       Tkinter application pages
assets/            Branding and the optional Linux Xft/Tk runtime
build.py           PyInstaller build launcher
tests/             Automated unit/integration tests
```

## Troubleshooting

- **Only Demo Guitar appears:** install `sounddevice` and PortAudio, reconnect the interface, verify OS input permissions, and rescan. The Settings page shows discovery errors.
- **Input opens but there is no signal:** confirm the interface's physical input/channel, guitar volume, cable, active battery, and input gain. Test another cable/input before changing the guitar.
- **Clipping or very hot signal:** lower interface gain and repeat. Do not compensate by changing guitar controls between paired steps.
- **Selector reports Check:** run all individual pickup tests first, verify the configured selector map, and repeat with consistent strums. Similar-sounding pickups can produce inconclusive acoustic comparisons.
- **Coil split is missing for a pickup:** its configured family must be splittable and coil split must be enabled in the profile. Actual hardware still needs suitable coil wiring and a split control.
- **Linux starts without hardware support:** install `libportaudio2` (or your distribution's PortAudio runtime) and restart GuitarBench. Demo mode remains available without it.
- **No window appears in a headless session:** run on a graphical desktop. For automated Linux UI smoke tests only, `xvfb-run -a python run.py` can provide a virtual display.
- **Linux Tk/font compatibility:** the app prefers its bundled Xft runtime for anti-aliased text on Linux distributions whose Python Tk lacks Xft. Set `GUITARBENCH_USE_SYSTEM_TK=1` before launch to bypass it and use the Python interpreter's standard Tk instead.
