"""Tests for the multi-recording audio comparison engine."""

from __future__ import annotations

import math
from pathlib import Path
import random
import tempfile
import unittest
import wave

import numpy as np

from guitarbench.compare.alignment import align_pair
from guitarbench.compare.comparison import compare_all_pairs, compare_recordings, distance_matrix
from guitarbench.compare.features import extract_features, scaled_features
from guitarbench.compare.listening_tests import ListeningSession, binomial_two_sided_p, summarize_saved_trials
from guitarbench.compare.loader import AudioLoadError, file_sha256, load_audio, store_original
from guitarbench.compare.models import PreprocessSettings, ProjectState, ProjectStore, RecordingMeta
from guitarbench.compare.perceptual_analysis import attach_pair_context, interpret_pair
from guitarbench.compare.preprocessing import loudness_lufs, prepare_audio, resample_audio
from guitarbench.compare.reporting import generate_html, generate_pdf

SR = 48000


def make_pluck_recording(seconds: float = 2.0, frequency: float = 220.0, amplitude: float = 0.4, hum_amplitude: float = 0.004, noise_amplitude: float = 0.001, stereo: bool = False, seed: int = 0) -> np.ndarray:
    n = int(SR * seconds)
    t = np.arange(n) / SR
    x = hum_amplitude * np.sin(2 * np.pi * 50.0 * t) + noise_amplitude * np.random.default_rng(seed).standard_normal(n)
    for onset in (0.2, seconds * 0.5):
        mask = (t >= onset) & (t < min(seconds, onset + 0.65))
        tt = t[mask] - onset
        env = np.exp(-tt * 5.0) * np.minimum(1.0, tt / 0.03)
        tone = (
            np.sin(2 * np.pi * frequency * tt)
            + 0.35 * np.sin(2 * np.pi * 2 * frequency * tt)
            + 0.20 * np.sin(2 * np.pi * 3 * frequency * tt)
            + 0.10 * np.sin(2 * np.pi * 5 * frequency * tt)
        )
        x[mask] += amplitude * env * tone
    if stereo:
        right = x * 0.8
        return np.column_stack([x, right])
    return x


def write_wav(path: Path, samples: np.ndarray, sr: int = SR, width: int = 2) -> None:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(arr.shape[1])
        handle.setsampwidth(width)
        handle.setframerate(sr)
        if width == 2:
            raw = np.clip(arr, -1.0, 1.0) * 32767.0
            handle.writeframes(raw.astype("<i2").tobytes())
        else:
            raise ValueError("test helper supports 16-bit WAV only")


class LoaderAndStorageTests(unittest.TestCase):
    def test_loader_reads_wav_and_store_keeps_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "take.wav"
            samples = make_pluck_recording(1.0)
            write_wav(src, samples)
            digest = file_sha256(src)
            stored, stored_digest, size = store_original(src, Path(td) / "store")
            self.assertEqual(digest, stored_digest)
            self.assertEqual(file_sha256(stored), digest)
            self.assertEqual(size, src.stat().st_size)
            self.assertNotEqual(stored.resolve(), src.resolve())
            loaded = load_audio(stored)
            self.assertEqual(loaded.sample_rate, SR)
            self.assertEqual(loaded.samples.shape, (SR, 1))
            self.assertEqual(loaded.metadata["format"], "WAV")
            self.assertLess(float(np.max(np.abs(loaded.samples))), 1.0)

    def test_unsupported_and_missing_raise_actionable_error(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AudioLoadError):
                load_audio(Path(td) / "missing.wav")
            bad = Path(td) / "take.xyz"
            bad.write_bytes(b"not audio")
            with self.assertRaises(AudioLoadError):
                load_audio(bad)

    def test_flac_container_when_soundfile_available(self):
        try:
            import soundfile as sf  # type: ignore
        except Exception:
            self.skipTest("soundfile not installed")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "take.flac"
            sf.write(str(path), make_pluck_recording(0.6), SR, subtype="PCM_16")
            loaded = load_audio(path)
            self.assertEqual(loaded.sample_rate, SR)
            self.assertGreater(len(loaded.samples), SR // 2)
            self.assertEqual(loaded.metadata["format"], "FLAC")

    def test_additional_supported_containers(self):
        try:
            import soundfile as sf  # type: ignore
        except Exception:
            self.skipTest("soundfile not installed")
        with tempfile.TemporaryDirectory() as td:
            t = np.arange(SR // 2) / SR
            tone = 0.2 * np.sin(2 * np.pi * 440.0 * t)
            cases = (
                ("take.aiff", "AIFF", "PCM_16", "AIFF"),
                ("take.ogg", "OGG", "VORBIS", "OGG"),
                ("take.mp3", "MP3", "MPEG_LAYER_III", "MP3"),
            )
            for filename, fmt, subtype, expected in cases:
                path = Path(td) / filename
                try:
                    sf.write(str(path), tone, SR, format=fmt, subtype=subtype)
                except Exception as exc:
                    self.skipTest(f"libsndfile cannot write {fmt}: {exc}")
                loaded = load_audio(path)
                self.assertEqual(loaded.sample_rate, SR)
                self.assertEqual(loaded.metadata["format"], expected)
                self.assertGreater(len(loaded.samples), 1000)


class PreprocessingTests(unittest.TestCase):
    def test_trim_dc_and_resample(self):
        sr = 44100
        t = np.arange(sr) / sr
        x = 0.1 + 0.2 * np.sin(2 * np.pi * 100 * t)
        settings = PreprocessSettings(target_sample_rate=48000, trim_start_s=0.1, trim_end_s=0.6)
        meta = RecordingMeta(id="a", name="A", source_path="a.wav")
        prepared = prepare_audio(x, sr, meta, settings)
        self.assertEqual(prepared.sample_rate, 48000)
        self.assertAlmostEqual(prepared.duration_s, 0.5, places=2)
        self.assertLess(abs(float(np.mean(prepared.mono))), 1e-6)
        self.assertGreater(prepared.info["dc_offset_max"], 0.05)
        self.assertEqual(prepared.channels.shape[1], 1)
        self.assertIn("Resampled", " ".join(prepared.warnings))

    def test_stereo_features_and_mono_downmix(self):
        left = make_pluck_recording(1.0, stereo=False)
        right = np.roll(left, 10) * 0.5
        settings = PreprocessSettings(max_analysis_frames=60)
        meta = RecordingMeta(id="a", name="A", source_path="a.wav")
        prepared = prepare_audio(np.column_stack([left, right]), SR, meta, settings)
        self.assertIsNotNone(prepared.stereo)
        feats = extract_features(prepared, settings)
        self.assertTrue(feats["stereo"]["available"])
        self.assertGreater(feats["stereo"]["channel_balance_db"], 0.0)  # left louder than right
        mono_prepared = prepare_audio(left, SR, meta, settings)
        mono_feats = extract_features(mono_prepared, settings)
        self.assertFalse(mono_feats["stereo"]["available"])
        self.assertIn("Mono", mono_feats["stereo"]["reason"])
        self.assertGreater(feats["stereo"]["mid_energy_linear"], 0.0)
        self.assertGreater(feats["stereo"]["side_energy_linear"], 0.0)
        self.assertGreater(feats["stereo"]["mid_energy_dbfs"], feats["stereo"]["side_energy_dbfs"])

    def test_loudness_of_1khz_sine_matches_rms(self):
        t = np.arange(SR * 4) / SR
        sine = 0.1 * np.sin(2 * np.pi * 1000.0 * t)
        lufs = loudness_lufs(sine, SR)
        self.assertAlmostEqual(lufs, -23.0, delta=0.2)

    def test_resample_preserves_duration(self):
        t = np.arange(44100) / 44100
        x = np.sin(2 * np.pi * 440 * t)
        y = resample_audio(x, 44100, 48000)
        self.assertEqual(len(y), 48000)

    def test_optional_filter_copy_is_separate(self):
        settings = PreprocessSettings(highpass_hz=100.0, max_analysis_frames=40)
        meta = RecordingMeta(id="a", name="A", source_path="a.wav")
        prepared = prepare_audio(make_pluck_recording(1.0), SR, meta, settings)
        self.assertIsNotNone(prepared.filtered)
        self.assertFalse(np.allclose(prepared.filtered, prepared.channels))


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = PreprocessSettings(max_analysis_frames=120)
        cls.meta = RecordingMeta(id="a", name="A", source_path="a.wav")
        cls.prepared = prepare_audio(make_pluck_recording(2.0), SR, cls.meta, cls.settings)
        cls.features = extract_features(cls.prepared, cls.settings)

    def test_signal_and_level_features(self):
        sig = self.features["signal"]
        self.assertAlmostEqual(sig["duration_s"], 2.0, places=2)
        self.assertGreater(sig["peak_dbfs"], -20.0)
        self.assertLess(sig["peak_dbfs"], 0.0)
        self.assertGreater(sig["lufs"], -40.0)
        self.assertTrue(sig["crest_db"] > 5.0)
        self.assertEqual(sig["clipping_pct"], 0.0)
        self.assertGreater(sig["silence_pct"], 5.0)
        self.assertIsNotNone(sig["snr_db"])

    def test_spectral_features_and_bands(self):
        sp = self.features["spectral"]
        self.assertIsNotNone(sp["centroid_hz"])
        self.assertGreater(sp["centroid_hz"], 150.0)
        self.assertLess(sp["centroid_hz"], 1200.0)
        self.assertIsNotNone(sp["flatness"])
        self.assertLess(sp["flatness"], 0.2)
        self.assertEqual(len(sp["bands"]), 8)
        first = sp["bands"][0]
        self.assertEqual((first["lo_hz"], first["hi_hz"]), (20.0, 60.0))
        total_rel = sum(b["relative_pct"] for b in sp["bands"] if b["relative_pct"] is not None)
        self.assertGreater(total_rel, 0.0)
        self.assertLessEqual(total_rel, 100.5)

    def test_pitch_harmonic_envelope_noise(self):
        harm = self.features["harmonic"]
        self.assertAlmostEqual(harm["f0_hz"], 220.0, delta=8.0)
        self.assertIsNotNone(harm["hnr_db"])
        self.assertGreater(harm["hnr_db"], 0.0)
        self.assertEqual(len(harm["harmonics_dbfs"]), 10)
        self.assertIsNotNone(harm["odd_even_db"])
        env = self.features["envelope"]
        self.assertIsNotNone(env["attack_time_s"])
        self.assertGreater(env["notes_detected"], 0)
        self.assertIsNotNone(env["decay_time_s"])
        noise = self.features["noise"]
        self.assertLess(noise["noise_floor_dbfs"], self.features["signal"]["rms_dbfs"])
        self.assertIsNotNone(noise["hum_dbfs"])
        self.assertGreater(noise["hum_prominence_db"], 3.0)
        self.assertGreater(noise["snr_db"], 5.0)
        self.assertLessEqual(noise["broadband_noise_dbfs"], noise["noise_floor_dbfs"] + 1e-6)
        self.assertEqual(noise["hum_harmonics_count"], 4)

    def test_distortion_noise_floor_and_note_decay_curve(self):
        harm = self.features["harmonic"]
        dist = self.features["distortion"]
        self.assertIsNotNone(harm["thd_pct"])
        self.assertGreater(harm["thd_pct"], 0.0)
        self.assertAlmostEqual(harm["thd_pct"], harm["harmonic_distortion_pct"])
        self.assertIsNotNone(harm["thd_plus_n_pct"])
        self.assertGreater(harm["thd_plus_n_pct"], harm["thd_pct"])
        self.assertIsNotNone(harm["thd_db"])
        self.assertFalse(harm["imd_measurable"])
        self.assertIn("Not measurable", harm["imd_note"])
        self.assertEqual(dist["thd_pct"], harm["thd_pct"])
        self.assertEqual(dist["imd_measurable"], False)
        env = self.features["envelope"]
        self.assertTrue(env["note_decay_curve_available"])
        self.assertGreater(env["note_decay_curve_points"], 2)
        self.assertEqual(env["transient_strength_db"], env["transient_db"])
        times = self.features["arrays"]["note_decay_curve_times_s"]
        rel_db = self.features["arrays"]["note_decay_curve_rel_db"]
        self.assertEqual(len(times), env["note_decay_curve_points"])
        self.assertEqual(len(times), len(rel_db))
        self.assertGreaterEqual(float(times[0]), 0.0)
        self.assertLessEqual(float(rel_db[-1]), float(rel_db[0]) + 1.0)

    def test_two_tone_imd_and_configurable_harmonic_count(self):
        t = np.arange(SR * 2) / SR
        x = 0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.3 * np.sin(2 * np.pi * 660.0 * t)
        x += 0.01 * (
            np.sin(2 * np.pi * 220.0 * t) + np.sin(2 * np.pi * 880.0 * t) + np.sin(2 * np.pi * 1100.0 * t)
        )
        settings = PreprocessSettings(max_analysis_frames=120, harmonic_count=8)
        meta = RecordingMeta(id="t", name="Two tone", source_path="two.wav")
        prepared = prepare_audio(x, SR, meta, settings)
        feats = extract_features(prepared, settings)
        harm = feats["harmonic"]
        self.assertEqual(len(harm["harmonics_dbfs"]), 8)
        self.assertTrue(harm["imd_measurable"])
        self.assertIsNotNone(harm["imd_pct"])
        self.assertGreater(harm["imd_pct"], 0.5)
        self.assertIsNotNone(harm["imd_db"])
        tones = harm["imd_tones_hz"]
        self.assertEqual(len(tones), 2)
        self.assertAlmostEqual(tones[0], 440.0, delta=25.0)
        self.assertAlmostEqual(tones[1], 660.0, delta=25.0)
        self.assertTrue(feats["distortion"]["imd_measurable"])

    def test_scaled_features_shift_levels_only(self):
        gain = 6.0
        scaled = scaled_features(self.features, gain)
        self.assertAlmostEqual(scaled["signal"]["lufs"], self.features["signal"]["lufs"] + gain, places=6)
        self.assertAlmostEqual(scaled["signal"]["rms_dbfs"], self.features["signal"]["rms_dbfs"] + gain, places=6)
        self.assertEqual(scaled["spectral"]["centroid_hz"], self.features["spectral"]["centroid_hz"])
        self.assertAlmostEqual(scaled["noise"]["hum_dbfs"], self.features["noise"]["hum_dbfs"] + gain, places=6)
        self.assertAlmostEqual(scaled["noise"]["hum_prominence_db"], self.features["noise"]["hum_prominence_db"], places=6)
        self.assertAlmostEqual(scaled["noise"]["broadband_noise_dbfs"], self.features["noise"]["broadband_noise_dbfs"] + gain, places=6)
        self.assertEqual(scaled["distortion"]["thd_pct"], self.features["distortion"]["thd_pct"])
        self.assertEqual(scaled["signal"]["snr_db"], self.features["signal"]["snr_db"])


class AlignmentAndComparisonTests(unittest.TestCase):
    def test_alignment_sign_and_correlation(self):
        rng = np.random.default_rng(4)
        a = rng.standard_normal(SR * 2) * 0.1
        delay = int(0.25 * SR)
        b = np.concatenate([np.zeros(delay), a])[:len(a)]
        res = align_pair(a, b, SR, max_seconds=2.0)
        self.assertAlmostEqual(res.lag_s, 0.25, delta=0.002)
        self.assertGreater(res.correlation, 0.5)
        self.assertTrue(res.comparable_performance)
        rev = align_pair(b, a, SR, max_seconds=2.0)
        self.assertAlmostEqual(rev.lag_s, -0.25, delta=0.002)

    def test_different_performance_is_flagged(self):
        rng = np.random.default_rng(5)
        a = rng.standard_normal(SR * 2) * 0.1
        b = rng.standard_normal(SR * 2) * 0.1
        res = align_pair(a, b, SR, max_seconds=2.0)
        self.assertFalse(res.comparable_performance)
        self.assertIn("different performances", res.warning)

    def _analyses(self):
        settings = PreprocessSettings(max_analysis_frames=80)
        audio_a = make_pluck_recording(2.0, frequency=220.0, amplitude=0.4, seed=1)
        audio_b = make_pluck_recording(2.0, frequency=440.0, amplitude=0.2, seed=2)
        meta_a = RecordingMeta(id="a", name="A", source_path="a.wav", sample_rate=SR, channels=1, duration_s=2.0, is_reference=True)
        meta_b = RecordingMeta(id="b", name="B", source_path="b.wav", sample_rate=SR, channels=1, duration_s=2.0)
        prep_a = prepare_audio(audio_a, SR, meta_a, settings)
        prep_b = prepare_audio(audio_b, SR, meta_b, settings)
        feat_a = extract_features(prep_a, settings)
        feat_b = extract_features(prep_b, settings)
        analyses = {
            "a": {"meta": meta_a, "prepared": prep_a, "features": feat_a},
            "b": {"meta": meta_b, "prepared": prep_b, "features": feat_b},
        }
        return settings, analyses

    def test_comparison_separates_original_and_matched_levels(self):
        settings, analyses = self._analyses()
        pair = compare_recordings(
            analyses["a"]["meta"], analyses["b"]["meta"], analyses["a"]["prepared"], analyses["b"]["prepared"],
            analyses["a"]["features"], analyses["b"]["features"], reference_lufs=analyses["a"]["features"]["signal"]["lufs"], settings=settings,
        )
        self.assertAlmostEqual(pair["matched"]["gain_a_db"], 0.0, places=6)
        self.assertGreater(pair["matched"]["gain_b_db"], 3.0)
        self.assertGreater(pair["original"]["levels"]["rms_diff_db"], 3.0)
        self.assertAlmostEqual(pair["matched"]["levels"]["lufs_diff_db"], 0.0, delta=0.01)
        self.assertIsNotNone(pair["matched"]["tone"]["spectral_shape_diff_db"])
        self.assertIsNotNone(pair["matched"]["tone"]["centroid_diff_hz"])
        self.assertIsNotNone(pair["matched"]["mfcc_distance"])
        self.assertIsNotNone(pair["matched"]["dtw_distance"])
        self.assertIsNotNone(pair["matched"].get("chroma_similarity"))
        self.assertEqual(len(pair["matched"]["tone"]["bands"]), 8)
        self.assertIsNotNone(pair["original"]["waveform"]["correlation"])
        self.assertIsNotNone(pair["matched"]["harmonic"]["thd_pct_diff"])
        self.assertIsNotNone(pair["matched"]["harmonic"]["a_thd_plus_n_pct"])
        self.assertIsNotNone(pair["matched"]["noise"]["broadband_noise_diff_db"])
        self.assertIsNotNone(pair["matched"]["envelope"]["a_attack_slope_db_s"])
        self.assertIsNotNone(pair["matched"]["envelope"]["a_sustain_level_db"])
        self.assertIsNotNone(pair["matched"]["envelope"]["a_release_time_s"])

    def test_compare_all_pairs_and_distance_matrix(self):
        settings, analyses = self._analyses()
        pairs = compare_all_pairs(analyses, settings, "a")
        self.assertEqual(len(pairs), 1)
        matrix = distance_matrix(pairs, ["a", "b"])
        self.assertEqual(matrix[0][0], 0.0)
        self.assertEqual(matrix[0][1], pairs[0]["composite_distance"])
        self.assertEqual(matrix[1][0], matrix[0][1])

    def test_interpretation_has_required_finding_fields(self):
        settings, analyses = self._analyses()
        pair = compare_all_pairs(analyses, settings, "a")[0]
        context = attach_pair_context(pair, analyses)
        interp = interpret_pair(context)
        self.assertIn(interp["confidence"], ("High", "Medium", "Low"))
        self.assertTrue(interp["findings"])
        for finding in interp["findings"]:
            for key in ("category", "what", "amount", "which", "likely_audible", "evidence"):
                self.assertIn(key, finding)
                self.assertTrue(str(finding[key]))
        self.assertTrue(any("tonal" in f["category"].lower() or "level" in f["category"].lower() for f in interp["findings"]))
        self.assertTrue(interp["limitations"])


class ListeningTests(unittest.TestCase):
    def test_abx_trials_detection_and_p_value(self):
        session = ListeningSession("a", "b", test_type="ABX", mode="matched", rng=random.Random(7))
        correct_count = 0
        for _ in range(12):
            session.new_trial()
            actual = session.x_actual_key()
            trial = session.submit(actual, confidence=4)
            correct_count += int(bool(trial.correct))
        summary = session.summary()
        self.assertEqual(summary["trials"], 12)
        self.assertEqual(summary["correct"], 12)
        self.assertEqual(summary["detection_pct"], 100.0)
        self.assertEqual(summary["mode"], "matched")
        self.assertLess(summary["p_value_two_sided"], 0.01)
        self.assertAlmostEqual(summary["mean_confidence"], 4.0)

    def test_blind_preference_is_randomized_and_tracks_preference(self):
        session = ListeningSession("a", "b", test_type="preference", mode="original", rng=random.Random(2))
        orders = set()
        for _ in range(6):
            session.new_trial()
            orders.add(session.preference_order())
            session.submit("first", confidence=3)
        self.assertEqual(len(orders), 2)  # both orders occurred in 6 trials with this seed
        summary = session.summary()
        self.assertEqual(summary["trials"], 6)
        self.assertEqual(summary["preferred_a"] + summary["preferred_b"], 6)
        self.assertEqual(summary["mode"], "original")
        self.assertIn("p_value_two_sided", summary)

    def test_open_ab_listening_is_unscored_and_playback_is_known(self):
        session = ListeningSession("a", "b", test_type="open", mode="original")
        trial = session.new_trial()
        self.assertEqual(trial["test_type"], "open")
        self.assertEqual(session.preference_order(), ("A", "B"))
        with self.assertRaises(RuntimeError):
            session.submit("A", confidence=3)
        summary = session.summary()
        self.assertTrue(summary.get("unscored"))
        self.assertEqual(summary["trials"], 0)

    def test_binomial_p_value_and_saved_summary(self):
        self.assertIsNone(binomial_two_sided_p(0, 0))
        self.assertAlmostEqual(binomial_two_sided_p(5, 10), 1.0, places=6)
        self.assertLess(binomial_two_sided_p(10, 10), 0.01)
        saved = [
            {"a_id": "a", "b_id": "b", "mode": "original", "test_type": "ABX", "correct": True, "confidence": 4},
            {"a_id": "a", "b_id": "b", "mode": "original", "test_type": "ABX", "correct": False, "confidence": 2},
            {"a_id": "a", "b_id": "b", "mode": "matched", "test_type": "ABX", "correct": True, "confidence": 5},
        ]
        summaries = summarize_saved_trials(saved)
        self.assertEqual(len(summaries), 2)
        modes = {item["mode"]: item for item in summaries}
        self.assertEqual(modes["original"]["trials"], 2)
        self.assertEqual(modes["original"]["correct"], 1)
        self.assertEqual(modes["matched"]["trials"], 1)
        self.assertEqual(modes["matched"]["detection_pct"], 100.0)


class ProjectAndReportTests(unittest.TestCase):
    def _project_and_analysis(self):
        settings = PreprocessSettings(max_analysis_frames=60)
        audio_a = make_pluck_recording(1.2, frequency=220.0, amplitude=0.4, seed=1)
        audio_b = make_pluck_recording(1.2, frequency=330.0, amplitude=0.25, seed=2)
        meta_a = RecordingMeta(id="a", name="Alpha", source_path="a.wav", sample_rate=SR, channels=1, duration_s=1.2, is_reference=True, description="ref take", conditions="same setup")
        meta_b = RecordingMeta(id="b", name="Beta", source_path="b.wav", sample_rate=SR, channels=1, duration_s=1.2, description="alt take", conditions="same setup")
        project = ProjectState(name="Test project", recordings=[meta_a, meta_b], settings=settings)
        prep_a = prepare_audio(audio_a, SR, meta_a, settings)
        prep_b = prepare_audio(audio_b, SR, meta_b, settings)
        feat_a = extract_features(prep_a, settings)
        feat_b = extract_features(prep_b, settings)
        analyses = {
            "a": {"meta": meta_a, "prepared": prep_a, "features": feat_a},
            "b": {"meta": meta_b, "prepared": prep_b, "features": feat_b},
        }
        pairs = compare_all_pairs(analyses, settings, "a")
        return project, analyses, pairs

    def test_project_roundtrip(self):
        project, _, _ = self._project_and_analysis()
        project.listening_results = [{"a_id": "a", "b_id": "b", "mode": "matched", "test_type": "ABX", "correct": True, "confidence": 4}]
        with tempfile.TemporaryDirectory() as td:
            store = ProjectStore(Path(td) / "projects")
            path = store.save(project)
            loaded = store.load(path)
            self.assertEqual(loaded.name, "Test project")
            self.assertEqual(len(loaded.recordings), 2)
            self.assertEqual(loaded.reference().name, "Alpha")
            self.assertEqual(loaded.settings.max_analysis_frames, 60)
            self.assertEqual(len(loaded.listening_results), 1)
            self.assertIn(path, store.list_projects())

    def test_settings_roundtrip_for_configurable_feature_parameters(self):
        settings = PreprocessSettings(
            onset_rise_db=8.0,
            onset_min_gap_s=0.12,
            f0_min_hz=70.0,
            f0_max_hz=1000.0,
            harmonic_count=8,
            hum_harmonics_count=3,
            dtw_max_frames=75,
        )
        restored = PreprocessSettings.from_dict(settings.to_dict())
        self.assertEqual(restored.onset_rise_db, 8.0)
        self.assertEqual(restored.onset_min_gap_s, 0.12)
        self.assertEqual(restored.f0_min_hz, 70.0)
        self.assertEqual(restored.f0_max_hz, 1000.0)
        self.assertEqual(restored.harmonic_count, 8)
        self.assertEqual(restored.hum_harmonics_count, 3)
        self.assertEqual(restored.dtw_max_frames, 75)

    def test_html_and_pdf_reports_include_required_sections(self):
        project, analyses, pairs = self._project_and_analysis()
        listening = [{"a_id": "a", "b_id": "b", "mode": "matched", "test_type": "ABX", "correct": True, "confidence": 4},
                     {"a_id": "a", "b_id": "b", "mode": "matched", "test_type": "ABX", "correct": False, "confidence": 3}]
        with tempfile.TemporaryDirectory() as td:
            html_path = Path(td) / "report.html"
            pdf_path = Path(td) / "report.pdf"
            document = generate_html(project, analyses, pairs, listening, str(html_path))
            self.assertTrue(html_path.exists())
            self.assertGreater(len(document), 3000)
            for heading in (
                "1. Recording metadata", "2. Preprocessing performed", "3. Recording quality warnings", "4. Alignment accuracy",
                "5. Original output-level differences", "6. Loudness-matched tonal comparison", "7. Frequency-band differences",
                "8. Harmonic differences", "9. Attack and decay differences", "10. Noise and hum comparison", "11. Musical feature comparison",
                "12. Similarity measurements", "13. Listening-test results", "14. Plain-English interpretation", "15. Limitations and confidence level",
            ):
                self.assertIn(heading, document)
            self.assertIn("data:image/png;base64,", document)
            self.assertIn("not a", document.lower())  # uncertainty language
            for token in (
                "Distortion estimates", "THD+N", "Broadband noise", "Additional envelope metrics",
                "Waveform error metrics", "M/S energy", "Harmonic relative-amplitude differences",
            ):
                self.assertIn(token, document)
            additional = generate_pdf(project, analyses, pairs, listening, str(pdf_path))
            self.assertTrue(Path(additional).exists())
            data = Path(additional).read_bytes()
            self.assertGreater(len(data), 5000)
            self.assertTrue(data.startswith(b"%PDF"))

    def test_report_without_listening_tests_says_so(self):
        project, analyses, pairs = self._project_and_analysis()
        document = generate_html(project, analyses, pairs, [], None)
        self.assertIn("No listening tests were performed", document)


if __name__ == "__main__":
    unittest.main()
