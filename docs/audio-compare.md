# Audio compare module map

The **Audio compare** page lives in the desktop app at `guitarbench/compare_page.py`
and uses the pure-NumPy analysis package at `guitarbench/compare/`:

Workspace steps: **1 Recordings → 2 Analyse → 3 Compare → 4 Listen → 5 Report**.

- **Recordings** combines upload, recording conditions/details, reference selection, trim and waveform preview.
- **Analyse** runs the single preprocessing/feature pass and shows per-recording quality checks; the analysis settings live in a collapsible panel.
- **Compare** keeps the pair picker, plain-English verdict and findings together, with **Summary**, **Charts** and **Explore** sub-views for metrics, key charts and the detailed interactive views.
- **Listen** presents the playback mode switch, selectable test-mode cards (open A/B, blind A/B preference, ABX) and the trial controls/results.
- **Report** generates and opens the HTML/PDF reports and previews the contents.

`audio_loader.py` → compatibility re-export of `loader.py` (decode WAV/FLAC/MP3/AIFF/OGG and store originals byte-for-byte).

`loader.py` → decode audio to float arrays and copy uploads into project storage without altering the source file.

`models.py` → `PreprocessSettings`, `RecordingMeta`, `ProjectState`, project storage.

`preprocessing.py` → trim, DC measurement/correction, mono/stereo and multichannel handling, resampling to a configurable common rate, loudness (LUFS), optional filtered copies, and the untouched primary analysis copy.

`alignment.py` → cross-correlation lag estimate, waveform correlation, and comparable-performance checks.

`segmentation.py` → silence/active detection, onsets (configurable rise/gap), attack/body/sustain/decay/release envelope segmentation, and the largest note's relative decay curve.

`spectral_analysis.py` → STFT/PSD, spectral centroid/bandwidth/rolloff/flatness, MFCC, chroma, and the custom guitar frequency bands.

`harmonic_analysis.py` → pitch (configurable F0 search), configurable harmonic amplitudes, HNR, odd/even balance, inharmonicity, THD, THD+N, exploratory two-tone IMD, vibrato, note events.

`noise_analysis.py` → quiet-frame noise floor, broadband noise with narrow mains bands excluded, SNR, configurable 50/60 Hz hum and configurable harmonics.

`features.py` → feature orchestration, gain scaling for loudness-matched copies, distortion summary, note-decay curve arrays, and stereo/musical features including absolute mid/side energy.

`comparison.py` → original-level and loudness-matched pairwise metrics, alignment, DTW/chroma similarity, composite distance and distance matrix.

`perceptual_analysis.py` → pair context, evidence findings, warnings, confidence, and plain-English interpretation.

`listening_tests.py` → open A/B, loudness-matched A/B, blind randomized A/B preference, ABX trials with confidence, playback wrapper, binomial summaries.

`reporting.py` → generic structured sections and shared HTML/PDF report renderers with Pillow charts.

## Scientific guardrails

- Original files are preserved unchanged; the stored copy is verified by SHA-256.
- Primary analysis never applies denoise, EQ, compression, noise gate, or AGC.
- Original-level results and loudness-matched results are stored and shown separately; loudness matching is only a gain change on a separate analysis copy.
- Optional high-pass/low-pass filters create a separate filtered copy only.
- Measurable differences are reported as cues for listening, not proof of audibility.
- Different performances, short captures, clipped inputs, silence, or poor alignment are warned about explicitly.
- Listening tests are not pooled across original and loudness-matched playback modes.

## Supported input and output

- Inputs: WAV, FLAC, MP3, AIFF/AIF, OGG (2-10 recordings per project).
- Outputs: HTML report, PDF report, saved project JSON, and user-chosen WAV exports.
- Dependencies: NumPy, Pillow, SoundFile (for non-WAV formats), and ReportLab (for PDF).

## Implementation note (stack deviation)

This workspace is integrated into GuitarBench's existing Tkinter desktop shell and
uses a pure-NumPy analysis engine rather than a separate Streamlit app with SciPy,
librosa, pyloudnorm, Pandas, Plotly and Matplotlib. Equivalent signal processing,
loudness (ITU-R BS.1770 K-weighting), feature extraction, interactive Tk canvas charts
and PDF/HTML report rendering are implemented in the local package using NumPy,
Pillow, SoundFile and ReportLab. If a literal Streamlit/SciPy/librosa/pyloudnorm/
Pandas/Plotly/Matplotlib stack is mandatory, that would be an additional front-end
port rather than a missing analysis capability.
