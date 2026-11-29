#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import (
    AMPLITUDE_DB_MAX,
    AMPLITUDE_DB_MIN,
    HF_CUTOFF_HZ_DEFAULT,
    HF_CUTOFF_HZ_MAX,
    HF_CUTOFF_HZ_MIN,
    HF_ORDER_DEFAULT,
    PreviewConfig,
    analyse,
    apply_amplitude_db,
    apply_causal_tighten_lowpass,
    apply_hf_lowpass,
    apply_idx_overlay,
    apply_lpi_hysteresis,
    apply_lpi_lowpass,
    apply_open_lookahead_hold,
    collapse_events,
    forward_max,
    gain_from_db,
    idx_event_index_at,
    list_numbered_tracks,
    load_wav,
    map_combined_to_lpi,
    mid_from_channels,
    read_idx,
    remove_idx_event_at,
    set_idx_event_lpi,
    lpi_dense_from_events,
    write_idx,
    write_wav,
)
from lpi_preview import build_parser, config_from_args, main as lpi_main, resolve_gui_sources


def _write_tone_wav(path: Path, sample_rate: int, segments: list[tuple[float, float, float]]) -> None:
    """segments: list of (duration_s, freq_hz, amplitude)."""
    chunks = []
    for duration_s, freq_hz, amplitude in segments:
        n = int(round(duration_s * sample_rate))
        t = np.arange(n, dtype=np.float64) / sample_rate
        chunks.append((amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32))
    mono = np.concatenate(chunks)
    stereo = np.stack([mono, mono], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(path, sample_rate, pcm)


class ForwardMaxTests(unittest.TestCase):
    def test_window_includes_future_peak_not_past(self):
        values = np.array([0.1, 0.2, 0.9, 0.1], dtype=np.float32)
        got = forward_max(values, window=2, offset=0)
        np.testing.assert_allclose(got, [0.2, 0.9, 0.9, 0.1], atol=1e-6)

    def test_offset_window_skips_current(self):
        values = np.array([0.1, 0.2, 0.9, 0.3], dtype=np.float32)
        got = forward_max(values, window=2, offset=2)
        np.testing.assert_allclose(got, [0.9, 0.3, 0.0, 0.0], atol=1e-6)


class MapCombinedToLpiTests(unittest.TestCase):
    def _config(self, **overrides) -> PreviewConfig:
        values = dict(
            lpi_tight=24500,
            lpi_open=19500,
            reference_peak=0.40,
            quantize=1,
        )
        values.update(overrides)
        return PreviewConfig(**values)

    def test_track_peak_below_ref_stretches_floor_to_open_not_dc_shift(self):
        # combined.max() = 0.6 < 2*ref = 0.8, so the old linear map never
        # reached Open LPI (floor sat at 20750). Stretch the bottom to Open
        # while leaving Tight alone — not a DC offset of every sample.
        combined = np.array([0.0, 0.3, 0.6], dtype=np.float32)
        lpi = map_combined_to_lpi(combined, self._config())

        np.testing.assert_array_equal(lpi, [24500, 22000, 19500])

        old_denom = 2.0 * 0.40
        old_lpi = 24500 - (combined / old_denom) * (24500 - 19500)
        dc_shifted = old_lpi - (old_lpi.min() - 19500)
        self.assertGreater(int(lpi[1]), int(round(dc_shifted[1])))
        self.assertEqual(int(lpi[0]), 24500)

    def test_peak_above_ref_still_clips_to_open(self):
        combined = np.array([0.0, 0.4, 1.2], dtype=np.float32)
        lpi = map_combined_to_lpi(combined, self._config())
        self.assertEqual(int(lpi[0]), 24500)
        self.assertEqual(int(lpi[-1]), 19500)
        mid = 24500 - (0.4 / 0.8) * 5000
        self.assertEqual(int(lpi[1]), int(round(mid)))


class QuantizeTwoRevTests(unittest.TestCase):
    def test_larger_quantize_reduces_idx_events_in_two_rev_mode(self):
        sample_rate = 22050
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / 'kicks.wav'
            segments = []
            for amp in (0.08, 0.55, 0.12, 0.7, 0.09, 0.4, 0.15, 0.85, 0.1, 0.5):
                segments.append((0.35, 100.0, amp))
            _write_tone_wav(wav_path, sample_rate, segments)
            wav = load_wav(wav_path)

        def events_for(quantize: int) -> int:
            result = analyse(wav, PreviewConfig(
                rpm=33.333,
                hop_ms=20.0,
                lpf_hz=100.0,
                lpi_tight=24000,
                lpi_open=19250,
                reference_peak=0.40,
                quantize=quantize,
                min_hold_ms=100.0,
                slew_ms=250.0,
                lookahead_revs=1.0,
                two_rev=True,
                lpi_lpf_hz=0.0,
            ))
            return len(result.idx_events)

        fine = events_for(16)
        coarse = events_for(256)
        self.assertLess(coarse, fine)
        self.assertGreater(fine, 4)

    def test_hysteresis_ignores_mid_bin_chatter(self):
        # 23720 is the rounding midpoint between 23712 and 23728 at quantize 16.
        raw = np.array([23712.0, 23720.0, 23722.0, 23718.0, 23712.0])
        got = apply_lpi_hysteresis(raw, quantize=16, lo=19250, hi=24000)
        np.testing.assert_array_equal(got, [23712, 23712, 23712, 23712, 23712])

    def test_hysteresis_moves_on_a_full_quantize_step(self):
        raw = np.array([23712.0, 23728.0, 23728.0])
        got = apply_lpi_hysteresis(raw, quantize=16, lo=19250, hi=24000)
        np.testing.assert_array_equal(got, [23712, 23728, 23728])

    def test_hysteresis_holds_clipped_open_without_off_grid_chatter(self):
        raw = np.array([19250.0, 19258.0, 19264.0, 19252.0, 19250.0])
        got = apply_lpi_hysteresis(raw, quantize=16, lo=19250, hi=24000)
        np.testing.assert_array_equal(got, [19250, 19250, 19250, 19250, 19250])

    def test_hysteresis_preserves_off_grid_open_lpi(self):
        raw = np.array([19000.0, 19000.0, 19000.0])
        got = apply_lpi_hysteresis(raw, quantize=1024, lo=19000, hi=24500)
        np.testing.assert_array_equal(got, [19000, 19000, 19000])

    def test_hysteresis_preserves_off_grid_open_lpi_18750(self):
        raw = np.array([18750.0, 18750.0])
        got = apply_lpi_hysteresis(raw, quantize=1024, lo=18750, hi=24500)
        np.testing.assert_array_equal(got, [18750, 18750])


class LpiLowpassTests(unittest.TestCase):
    def test_zero_cutoff_is_passthrough(self):
        lpi = np.array([24000.0, 23800.0, 20000.0, 19250.0])
        got = apply_lpi_lowpass(lpi, hop_s=0.02, cutoff_hz=0.0)
        np.testing.assert_allclose(got, lpi)

    def test_attenuates_hop_rate_chatter_more_than_phrase_moves(self):
        hop_s = 0.02
        t = np.arange(800) * hop_s
        slow = 22000.0 + 1500.0 * np.sin(2 * np.pi * 0.2 * t)
        chatter = 400.0 * np.sin(2 * np.pi * 8.0 * t)
        raw = slow + chatter
        filtered = apply_lpi_lowpass(raw, hop_s=hop_s, cutoff_hz=1.0)
        raw_fast = raw - slow
        filt_fast = filtered - slow
        self.assertLess(float(np.std(filt_fast)), 0.4 * float(np.std(raw_fast)))
        self.assertGreater(float(np.std(filtered)), 0.6 * float(np.std(slow)))

    def test_analyse_lpi_lpf_reduces_idx_events(self):
        sample_rate = 22050
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / 'kicks.wav'
            segments = []
            for amp in (0.08, 0.55, 0.12, 0.7, 0.09, 0.4, 0.15, 0.85, 0.1, 0.5):
                segments.append((0.35, 100.0, amp))
            _write_tone_wav(wav_path, sample_rate, segments)
            wav = load_wav(wav_path)

        def events_for(lpi_lpf_hz: float) -> int:
            result = analyse(wav, PreviewConfig(
                rpm=33.333,
                hop_ms=20.0,
                lpf_hz=100.0,
                lpi_tight=24000,
                lpi_open=19250,
                reference_peak=0.40,
                quantize=16,
                min_hold_ms=100.0,
                slew_ms=0.0,
                lookahead_revs=1.0,
                two_rev=True,
                lpi_lpf_hz=lpi_lpf_hz,
            ))
            return len(result.idx_events)

        self.assertLess(events_for(1.0), events_for(0.0))


class LookaheadTests(unittest.TestCase):
    def test_lpi_opens_one_revolution_before_loud_passage(self):
        sample_rate = 44100
        rpm = 33.333
        revolution_s = 60.0 / rpm
        loud_at = 6.0
        config = PreviewConfig(
            rpm=rpm,
            hop_ms=20.0,
            lpf_hz=500.0,
            lpi_tight=6114,
            lpi_open=2048,
            reference_peak=0.40,
            quantize=64,
            min_hold_ms=80.0,
            slew_ms=0.0,
            lookahead_revs=1.0,
            two_rev=False,
            lpi_lpf_hz=0.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / 'fixture.wav'
            _write_tone_wav(
                wav_path,
                sample_rate,
                [
                    (loud_at, 100.0, 0.03),
                    (4.0, 100.0, 0.85),
                ],
            )
            result = analyse(load_wav(wav_path), config)

        def lpi_at(time_s: float) -> int:
            idx = int(np.searchsorted(result.envelope_times, time_s, side='right') - 1)
            idx = int(np.clip(idx, 0, result.n_hops - 1))
            return int(result.lpi_dense[idx])

        quiet = lpi_at(1.0)
        at_loud = lpi_at(loud_at)
        just_before_preview = lpi_at(loud_at - revolution_s - 0.4)
        into_preview = lpi_at(loud_at - revolution_s + 0.15)

        self.assertGreater(quiet, 5000)
        self.assertLess(at_loud, quiet - 500)
        self.assertGreater(just_before_preview, 5000)
        self.assertLess(into_preview, quiet - 500)
        self.assertLess(into_preview, just_before_preview)

        first_open_t = next(
            t for t, lpi in result.idx_events if lpi <= quiet - 500
        )
        self.assertLess(first_open_t, loud_at - 0.5)
        self.assertGreater(first_open_t, loud_at - revolution_s - 0.5)

    def test_idx_is_sparse_seconds_and_int_lpi(self):
        times = np.array([0.0, 0.02, 0.04, 0.06])
        lpi = np.array([6114, 6114, 2048, 2048], dtype=np.int32)
        events = collapse_events(times, lpi)
        self.assertEqual(events, [(0.0, 6114), (0.04, 2048)])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'track.idx'
            write_idx(path, events)
            with path.open() as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows, [['0.000', '6114'], ['0.040', '2048']])
        self.assertEqual(float(rows[0][0]), 0.0)
        self.assertEqual(int(rows[1][1]), 2048)


class AsymmetricLookaheadTests(unittest.TestCase):
    """Open early for upcoming loud audio; do not tighten until that audio has finished."""

    def test_hold_keeps_current_open_when_preview_starts_closing(self):
        preview = np.array([24000, 20000, 19250, 21000, 24000])
        current = np.array([24000, 24000, 19250, 19250, 24000])
        got = apply_open_lookahead_hold(preview, current)
        np.testing.assert_array_equal(got, [24000, 20000, 19250, 19250, 24000])

    def test_causal_tighten_lags_rise_but_opens_immediately(self):
        hop_s = 0.02
        up = np.array([19250.0] * 10 + [24000.0] * 50)
        got_up = apply_causal_tighten_lowpass(up, hop_s, 0.2)
        self.assertAlmostEqual(got_up[9], 19250.0)
        self.assertGreater(got_up[20], 19250.0)
        self.assertLess(got_up[20], 24000.0)
        down = np.array([24000.0] * 5 + [19250.0] * 5)
        got_down = apply_causal_tighten_lowpass(down, hop_s, 0.2)
        self.assertEqual(got_down[5], 19250.0)

    def _quiet_loud_quiet(self, **config_overrides):
        sample_rate = 22050
        rpm = 33.333
        revolution_s = 60.0 / rpm
        quiet_before = 5.0
        loud_s = 8.0
        values = dict(
            rpm=rpm,
            hop_ms=20.0,
            lpf_hz=500.0,
            lpi_tight=24000,
            lpi_open=19250,
            reference_peak=0.40,
            quantize=64,
            min_hold_ms=80.0,
            slew_ms=0.0,
            lookahead_revs=1.0,
            two_rev=True,
            lpi_lpf_hz=0.0,
        )
        values.update(config_overrides)
        config = PreviewConfig(**values)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / 'block.wav'
            _write_tone_wav(
                wav_path,
                sample_rate,
                [
                    (quiet_before, 100.0, 0.03),
                    (loud_s, 100.0, 0.85),
                    (5.0, 100.0, 0.03),
                ],
            )
            result = analyse(load_wav(wav_path), config)
        loud_at = quiet_before
        loud_end = quiet_before + loud_s
        return result, revolution_s, loud_at, loud_end

    def _lpi_at(self, result, time_s: float) -> int:
        idx = int(np.searchsorted(result.envelope_times, time_s, side='right') - 1)
        idx = int(np.clip(idx, 0, result.n_hops - 1))
        return int(result.lpi_dense[idx])

    def test_still_opens_one_revolution_before_loud_in_two_rev_mode(self):
        result, revolution_s, loud_at, _loud_end = self._quiet_loud_quiet()
        quiet = self._lpi_at(result, 1.0)
        into_preview = self._lpi_at(result, loud_at - revolution_s + 0.2)
        self.assertGreater(quiet, 22000)
        self.assertLess(into_preview, quiet - 1500)

    def test_does_not_tighten_while_loud_audio_still_playing(self):
        result, revolution_s, _loud_at, loud_end = self._quiet_loud_quiet()
        mid_loud = self._lpi_at(result, loud_end - 4.0)
        still_loud = self._lpi_at(result, loud_end - 0.4)
        # Following-rev lookahead is already quiet this close to the end;
        # current audio still needs the open groove.
        self.assertLess(mid_loud, 20500)
        self.assertLess(still_loud, mid_loud + 400)
        self.assertLess(still_loud, 20500)

    def test_tightens_only_after_loud_audio_finishes(self):
        result, revolution_s, _loud_at, loud_end = self._quiet_loud_quiet()
        still_loud = self._lpi_at(result, loud_end - 0.25)
        after = self._lpi_at(result, loud_end + revolution_s + 0.3)
        self.assertLess(still_loud, 20500)
        self.assertGreater(after, still_loud + 1500)

    def test_lpi_lpf_does_not_start_tightening_during_loud(self):
        result, _revolution_s, _loud_at, loud_end = self._quiet_loud_quiet(lpi_lpf_hz=0.2)
        mid_loud = self._lpi_at(result, loud_end - 4.0)
        still_loud = self._lpi_at(result, loud_end - 0.4)
        self.assertLess(mid_loud, 20500)
        self.assertLess(still_loud, 20500)
        self.assertLess(still_loud, mid_loud + 600)


class IdxEventMutationTests(unittest.TestCase):
    def test_set_idx_event_lpi_replaces_value_at_index(self):
        events = [(0.0, 24000), (0.5, 19250)]
        updated = set_idx_event_lpi(events, 1, 20000)
        self.assertEqual(updated, [(0.0, 24000), (0.5, 20000)])

    def test_remove_idx_event_at_requires_more_than_one(self):
        with self.assertRaises(ValueError):
            remove_idx_event_at([(0.0, 24000)], 0)

    def test_remove_idx_event_at_drops_row(self):
        events = [(0.0, 24000), (0.5, 19250), (1.0, 24000)]
        self.assertEqual(remove_idx_event_at(events, 1), [(0.0, 24000), (1.0, 24000)])


class IdxEventIndexTests(unittest.TestCase):
    def test_idx_event_index_at_holds_until_next_event(self):
        events = [(0.0, 24000), (0.2, 19250), (0.8, 24000)]
        self.assertEqual(idx_event_index_at(events, 0.0), 0)
        self.assertEqual(idx_event_index_at(events, 0.15), 0)
        self.assertEqual(idx_event_index_at(events, 0.2), 1)
        self.assertEqual(idx_event_index_at(events, 0.5), 1)
        self.assertEqual(idx_event_index_at(events, 0.8), 2)

    def test_idx_event_index_at_empty_returns_minus_one(self):
        self.assertEqual(idx_event_index_at([], 1.0), -1)


class PreviewConfigDefaultTests(unittest.TestCase):
    def test_preview_config_defaults(self):
        from preview_config import load_preview_config_defaults

        expected = load_preview_config_defaults()
        cfg = PreviewConfig()
        self.assertEqual(cfg.lpi_tight, expected['lpi_tight'])
        self.assertEqual(cfg.lpi_open, expected['lpi_open'])
        self.assertEqual(cfg.lpf_hz, expected['lpf_hz'])
        self.assertEqual(cfg.hop_ms, expected['hop_ms'])
        self.assertEqual(cfg.quantize, expected['quantize'])
        self.assertEqual(cfg.min_hold_ms, expected['min_hold_ms'])
        self.assertEqual(cfg.slew_ms, expected['slew_ms'])

    def test_cli_defaults_match_preview_config(self):
        defaults = PreviewConfig()
        args = build_parser().parse_args([])
        self.assertEqual(args.lpi_tight, defaults.lpi_tight)
        self.assertEqual(args.lpi_open, defaults.lpi_open)
        self.assertEqual(args.lpf_hz, defaults.lpf_hz)
        self.assertEqual(args.hop_ms, defaults.hop_ms)
        self.assertEqual(args.quantize, defaults.quantize)
        self.assertEqual(args.min_hold_ms, defaults.min_hold_ms)
        self.assertEqual(args.slew_ms, defaults.slew_ms)
        config = config_from_args(args)
        self.assertEqual(config.lpi_tight, defaults.lpi_tight)
        self.assertEqual(config.lpi_open, defaults.lpi_open)


class CliTests(unittest.TestCase):
    def test_cli_writes_idx_next_to_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / '1.wav'
            _write_tone_wav(wav_path, 22050, [(2.0, 120.0, 0.2), (2.0, 120.0, 0.7)])
            idx_path = wav_path.with_suffix('.idx')
            rc = lpi_main([str(wav_path), '--quiet', '--slew-ms', '0'])
            self.assertEqual(rc, 0)
            self.assertTrue(idx_path.is_file())
            with idx_path.open() as handle:
                rows = list(csv.reader(handle))
            self.assertGreaterEqual(len(rows), 1)
            self.assertEqual(len(rows[0]), 2)
            float(rows[0][0])
            int(rows[0][1])


class NumberedTrackFolderTests(unittest.TestCase):
    def test_lists_digit_stems_numerically_and_detects_idx(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / '2.wav').write_bytes(b'')
            (folder / '10.wav').write_bytes(b'')
            (folder / '1.wav').write_bytes(b'')
            (folder / '1.idx').write_text('0.000,24000\n')
            (folder / 'notes.wav').write_bytes(b'')
            (folder / '1.env.csv').write_text('x')
            tracks = list_numbered_tracks(folder)

            self.assertEqual([t.number for t in tracks], [1, 2, 10])
            self.assertTrue(tracks[0].has_idx)
            self.assertFalse(tracks[1].has_idx)
            self.assertEqual(tracks[0].wav_path.name, '1.wav')
            self.assertEqual(tracks[0].idx_path.name, '1.idx')

    def test_read_idx_roundtrip(self):
        events = [(0.0, 24000), (1.5, 19250)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '1.idx'
            write_idx(path, events)
            self.assertEqual(read_idx(path), events)

    def test_lpi_dense_follows_loaded_events(self):
        times = np.array([0.0, 0.02, 0.04, 0.06])
        events = [(0.0, 100), (0.04, 200)]
        got = lpi_dense_from_events(times, events)
        np.testing.assert_array_equal(got, [100, 100, 200, 200])

    def test_overlay_replaces_generated_idx(self):
        from engine import PreviewResult
        times = np.array([0.0, 0.02, 0.04])
        result = PreviewResult(
            config=PreviewConfig(),
            duration_s=1.0,
            revolution_s=1.8,
            hop_s=0.02,
            envelope_times=times,
            envelope=np.zeros(3),
            lookahead=np.zeros(3),
            combined=np.zeros(3),
            lpi_dense=np.array([1, 2, 3], dtype=np.int32),
            idx_events=[(0.0, 1)],
        )
        apply_idx_overlay(result, [(0.0, 24000), (0.04, 19250)])
        self.assertEqual(result.idx_events, [(0.0, 24000), (0.04, 19250)])
        np.testing.assert_array_equal(result.lpi_dense, [24000, 24000, 19250])

    def test_resolve_gui_sources_treats_directory_as_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            wav = folder / '1.wav'
            wav.write_bytes(b'')
            self.assertEqual(resolve_gui_sources(str(folder)), (None, str(folder)))
            self.assertEqual(resolve_gui_sources(str(wav)), (str(wav), None))
        self.assertEqual(resolve_gui_sources(None), (None, None))
        missing_dir = '/home/lathe/Desktop/records/PL-missing/Disc/A/Side/A'
        self.assertEqual(resolve_gui_sources(missing_dir), (None, missing_dir))

    def test_main_launches_gui_for_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('lpi_preview.launch_gui', return_value=0) as launch:
                rc = lpi_main([tmp])
            launch.assert_called_once()
            self.assertEqual(rc, 0)

    def test_main_gui_flag_with_folder_launches_gui(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('lpi_preview.launch_gui', return_value=0) as launch:
                rc = lpi_main(['--gui', tmp])
            launch.assert_called_once()
            self.assertEqual(rc, 0)


class AmplitudeTests(unittest.TestCase):
    def test_gain_from_db_is_standard_voltage_ratio(self):
        self.assertAlmostEqual(gain_from_db(0.0), 1.0)
        self.assertAlmostEqual(gain_from_db(6.0), 10 ** (6.0 / 20.0), places=7)
        self.assertAlmostEqual(gain_from_db(-6.0), 10 ** (-6.0 / 20.0), places=7)
        self.assertAlmostEqual(gain_from_db(4.0), 10 ** (4.0 / 20.0), places=7)

    def test_slider_range_constants(self):
        self.assertEqual(AMPLITUDE_DB_MIN, -4.0)
        self.assertEqual(AMPLITUDE_DB_MAX, 4.0)

    def test_apply_amplitude_db_scales_float_channels(self):
        left = np.array([0.2, -0.4, 0.1], dtype=np.float32)
        right = np.array([0.1, 0.05, -0.2], dtype=np.float32)
        channels = np.stack([left, right], axis=1)
        out = apply_amplitude_db(channels, 4.0)
        gain = np.float32(10 ** (4.0 / 20.0))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out[:, 0], left * gain, atol=1e-6)
        np.testing.assert_allclose(out[:, 1], right * gain, atol=1e-6)

    def test_apply_amplitude_db_keeps_sub_8bit_detail(self):
        # 8-bit PCM quantum is ~1/128. A quiet sample below that would vanish
        # if gain were applied in integer/volume-byte space.
        quiet = np.array([[0.003], [-0.002]], dtype=np.float32)
        out = apply_amplitude_db(quiet, 4.0)
        expected = quiet * np.float32(10 ** (4.0 / 20.0))
        np.testing.assert_allclose(out, expected, atol=1e-7)
        self.assertEqual(out.dtype, np.float32)
        self.assertGreater(abs(float(out[0, 0])), 0.003)

    def test_apply_amplitude_db_promotes_integer_pcm_before_gain(self):
        pcm = np.array([[1000, -2000], [500, 250]], dtype=np.int16)
        out = apply_amplitude_db(pcm, -6.0)
        self.assertEqual(out.dtype, np.float32)
        peak = float(max(abs(np.iinfo(np.int16).min), np.iinfo(np.int16).max))
        expected = pcm.astype(np.float32) / peak * np.float32(10 ** (-6.0 / 20.0))
        np.testing.assert_allclose(out, expected, atol=1e-6)
        # Integer multiply-then-shift would have truncated these quiet values.
        self.assertFalse(np.all(out == np.round(out)))

    def test_write_wav_persists_float_gain_as_int16(self):
        sample_rate = 8000
        n = sample_rate // 10
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '1.wav'
            _write_tone_wav(path, sample_rate, [(n / sample_rate, 440.0, 0.25)])
            wav = load_wav(path)
            self.assertEqual(wav.dtype_name, 'int16')
            boosted = apply_amplitude_db(wav.channels, 4.0)
            write_wav(path, wav, boosted)
            sample_rate_out, data = wavfile.read(path)
            self.assertEqual(sample_rate_out, sample_rate)
            self.assertEqual(data.dtype, np.int16)
            reloaded = load_wav(path)
            gain = 10 ** (4.0 / 20.0)
            self.assertAlmostEqual(
                float(np.max(np.abs(reloaded.channels))),
                float(np.max(np.abs(wav.channels))) * gain,
                places=3,
            )

    def test_mid_from_channels_is_stereo_mean(self):
        channels = np.array([[0.2, 0.4], [-0.1, 0.1]], dtype=np.float32)
        mid = mid_from_channels(channels)
        np.testing.assert_allclose(mid, [0.3, 0.0], atol=1e-6)


def _tone(sample_rate: int, duration_s: float, freq_hz: float, amplitude: float = 0.4) -> np.ndarray:
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    return (amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


def _rms(samples: np.ndarray) -> float:
    data = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(np.mean(data * data)))


class HfLowpassTests(unittest.TestCase):
    def test_cutoff_and_order_defaults(self):
        self.assertEqual(HF_CUTOFF_HZ_MIN, 10000.0)
        self.assertEqual(HF_CUTOFF_HZ_MAX, 20000.0)
        self.assertEqual(HF_CUTOFF_HZ_DEFAULT, 15000.0)
        self.assertEqual(HF_ORDER_DEFAULT, 2)

    def test_apply_hf_lowpass_is_noop_when_cutoff_at_or_above_nyquist(self):
        tone = _tone(8000, 0.2, 440.0).reshape(-1, 1)
        out = apply_hf_lowpass(tone, 8000, 15000.0, order=2)
        np.testing.assert_allclose(out, tone, atol=1e-7)
        self.assertEqual(out.dtype, np.float32)

    def test_apply_hf_lowpass_attenuates_above_cutoff_more_than_below(self):
        sample_rate = 44100
        low = _tone(sample_rate, 0.4, 1000.0)
        high = _tone(sample_rate, 0.4, 18000.0)
        mixed = (low + high).reshape(-1, 1)
        out = apply_hf_lowpass(mixed, sample_rate, 15000.0, order=2)
        low_out = apply_hf_lowpass(low.reshape(-1, 1), sample_rate, 15000.0, order=2)
        high_out = apply_hf_lowpass(high.reshape(-1, 1), sample_rate, 15000.0, order=2)
        self.assertGreater(_rms(low_out) / _rms(low), 0.9)
        self.assertLess(_rms(high_out) / _rms(high), 0.5)
        self.assertEqual(out.dtype, np.float32)

    def test_higher_order_cuts_highs_more(self):
        sample_rate = 44100
        high = _tone(sample_rate, 0.4, 18000.0).reshape(-1, 1)
        first = apply_hf_lowpass(high, sample_rate, 15000.0, order=1)
        second = apply_hf_lowpass(high, sample_rate, 15000.0, order=2)
        third = apply_hf_lowpass(high, sample_rate, 15000.0, order=3)
        self.assertGreater(_rms(first), _rms(second))
        self.assertGreater(_rms(second), _rms(third))

    def test_apply_hf_lowpass_promotes_integer_pcm_and_filters_each_channel(self):
        sample_rate = 44100
        left = _tone(sample_rate, 0.2, 18000.0, 0.5)
        right = _tone(sample_rate, 0.2, 1000.0, 0.5)
        peak = float(np.iinfo(np.int16).max)
        pcm = np.stack([
            np.round(left * peak).astype(np.int16),
            np.round(right * peak).astype(np.int16),
        ], axis=1)
        out = apply_hf_lowpass(pcm, sample_rate, 15000.0, order=2)
        self.assertEqual(out.shape, pcm.shape)
        self.assertEqual(out.dtype, np.float32)
        self.assertLess(_rms(out[:, 0]), _rms(out[:, 1]) * 0.7)

    def test_write_wav_persists_hf_lowpass_as_int16(self):
        sample_rate = 44100
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '1.wav'
            _write_tone_wav(path, sample_rate, [(0.2, 18000.0, 0.4)])
            wav = load_wav(path)
            filtered = apply_hf_lowpass(wav.channels, sample_rate, 15000.0, order=2)
            write_wav(path, wav, filtered)
            sample_rate_out, data = wavfile.read(path)
            self.assertEqual(sample_rate_out, sample_rate)
            self.assertEqual(data.dtype, np.int16)
            reloaded = load_wav(path)
            self.assertLess(
                _rms(reloaded.channels),
                _rms(wav.channels) * 0.7,
            )


if __name__ == '__main__':
    unittest.main()
