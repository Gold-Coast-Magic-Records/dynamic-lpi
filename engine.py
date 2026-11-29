"""
WAV → variable-LPI preview.

Groove width is dominated by low-frequency lateral displacement. Adjacent grooves
share a wall, so pitch must open one revolution *before* a loud passage arrives.
Tightening is the opposite: stay at the more-open LPI until the current audio
no longer needs it, then ramp closed. Lookahead never pulls LPI tighter.

At 33⅓ RPM one revolution is 1.800 s. That duration is the lookahead window, not
the analysis bin size: the envelope is computed at ~20 ms hops, then a sliding
max over the next revolution decides LPI. The resulting .idx is sparse
(time, lpi) change events, matching python-controller/lpi_manager.py.

G2 L values: higher L = slower carriage = tighter pitch.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from preview_config import BUILTIN_DEFAULTS, load_preview_config_defaults

IdxEvent = Tuple[float, int]

_PREVIEW_DEFAULTS = load_preview_config_defaults()
_NUMBERED_WAV = re.compile(r'^(\d+)\.wav$', re.IGNORECASE)
AMPLITUDE_DB_MIN = -4.0
AMPLITUDE_DB_MAX = 4.0
HF_CUTOFF_HZ_MIN = 10000.0
HF_CUTOFF_HZ_MAX = 20000.0
HF_CUTOFF_HZ_DEFAULT = 15000.0
HF_ORDER_MIN = 1
HF_ORDER_MAX = 3
HF_ORDER_DEFAULT = 2


@dataclass(frozen=True)
class NumberedTrack:
    number: int
    wav_path: Path
    idx_path: Path

    @property
    def has_idx(self) -> bool:
        return self.idx_path.is_file()


@dataclass
class PreviewConfig:
    rpm: float = _PREVIEW_DEFAULTS['rpm']
    hop_ms: float = _PREVIEW_DEFAULTS['hop_ms']
    lpf_hz: float = _PREVIEW_DEFAULTS['lpf_hz']
    lpi_tight: int = _PREVIEW_DEFAULTS['lpi_tight']
    lpi_open: int = _PREVIEW_DEFAULTS['lpi_open']
    reference_peak: float = _PREVIEW_DEFAULTS['reference_peak']
    quantize: int = _PREVIEW_DEFAULTS['quantize']
    min_hold_ms: float = _PREVIEW_DEFAULTS['min_hold_ms']
    slew_ms: float = _PREVIEW_DEFAULTS['slew_ms']
    lookahead_revs: float = _PREVIEW_DEFAULTS['lookahead_revs']
    two_rev: bool = _PREVIEW_DEFAULTS['two_rev']
    lpi_lpf_hz: float = _PREVIEW_DEFAULTS['lpi_lpf_hz']


@dataclass
class WavData:
    path: str
    sample_rate: int
    channels: np.ndarray  # float32, shape (n_samples, n_channels)
    mid: np.ndarray  # float32 mono mid / (L+R)/2
    dtype_name: str = 'int16'


@dataclass
class PreviewResult:
    config: PreviewConfig
    duration_s: float
    revolution_s: float
    hop_s: float
    envelope_times: np.ndarray
    envelope: np.ndarray
    lookahead: np.ndarray
    combined: np.ndarray
    lpi_dense: np.ndarray
    idx_events: List[IdxEvent] = field(default_factory=list)

    @property
    def n_hops(self) -> int:
        return int(self.envelope_times.shape[0])


def revolution_period_s(rpm: float) -> float:
    if rpm <= 0:
        raise ValueError(f'rpm must be positive, got {rpm}')
    return 60.0 / rpm


def load_wav(path: str | Path) -> WavData:
    path = str(path)
    sample_rate, data = wavfile.read(path)
    if data.size == 0:
        raise ValueError(f'WAV file is empty: {path}')

    dtype_name = str(data.dtype)
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    data = _to_float32(data)
    return WavData(
        path=path,
        sample_rate=int(sample_rate),
        channels=data,
        mid=mid_from_channels(data),
        dtype_name=dtype_name,
    )


def _to_float32(data: np.ndarray) -> np.ndarray:
    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float32, copy=False)
    info = np.iinfo(data.dtype)
    peak = float(max(abs(info.min), info.max))
    return (data.astype(np.float32) / peak)


def mid_from_channels(channels: np.ndarray) -> np.ndarray:
    data = np.asarray(channels)
    if data.ndim == 1:
        return data.astype(np.float32, copy=True)
    if data.shape[1] == 1:
        return data[:, 0].astype(np.float32, copy=True)
    return data[:, :2].mean(axis=1).astype(np.float32)


def gain_from_db(db: float) -> float:
    """Voltage ratio for a dB change: 10 ** (dB / 20)."""
    return float(10.0 ** (float(db) / 20.0))


def apply_amplitude_db(channels: np.ndarray, db: float) -> np.ndarray:
    """Scale audio by a constant dB gain in float32. Never multiplies integer PCM."""
    data = np.asarray(channels)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    data = _to_float32(data)
    gain = np.float32(gain_from_db(db))
    return (data * gain).astype(np.float32, copy=False)


def clamp_hf_cutoff_hz(cutoff_hz: float) -> float:
    return float(min(max(float(cutoff_hz), HF_CUTOFF_HZ_MIN), HF_CUTOFF_HZ_MAX))


def clamp_hf_order(order: int) -> int:
    return int(min(max(int(order), HF_ORDER_MIN), HF_ORDER_MAX))


def apply_hf_lowpass(
    channels: np.ndarray,
    sample_rate: int,
    cutoff_hz: float,
    order: int = HF_ORDER_DEFAULT,
) -> np.ndarray:
    """Zero-phase Butterworth low-pass on each channel (HF shave for cutting)."""
    data = np.asarray(channels)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    data = _to_float32(data)
    order = clamp_hf_order(order)
    nyquist = float(sample_rate) / 2.0
    cutoff = float(cutoff_hz)
    if cutoff <= 0 or cutoff >= nyquist or data.size == 0:
        return data
    sos = butter(order, cutoff / nyquist, btype='low', output='sos')
    try:
        filtered = sosfiltfilt(sos, data, axis=0)
    except ValueError:
        return data
    return np.asarray(filtered, dtype=np.float32)


def lowpass_mid(mid: np.ndarray, sample_rate: int, lpf_hz: float) -> np.ndarray:
    nyquist = sample_rate / 2.0
    if lpf_hz <= 0 or lpf_hz >= nyquist:
        return mid
    sos = butter(4, lpf_hz / nyquist, btype='low', output='sos')
    return sosfiltfilt(sos, mid).astype(np.float32)


def peak_envelope(samples: np.ndarray, sample_rate: int, hop_ms: float) -> Tuple[np.ndarray, np.ndarray, float]:
    if hop_ms <= 0:
        raise ValueError(f'hop_ms must be positive, got {hop_ms}')
    hop_samples = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    hop_s = hop_samples / float(sample_rate)
    n = int(samples.shape[0])
    n_hops = int(np.ceil(n / hop_samples))
    padded_len = n_hops * hop_samples
    if padded_len != n:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[:n] = samples
    else:
        padded = samples
    frames = np.abs(padded).reshape(n_hops, hop_samples)
    envelope = frames.max(axis=1).astype(np.float32)
    times = np.arange(n_hops, dtype=np.float64) * hop_s
    return times, envelope, hop_s


def forward_max(values: np.ndarray, window: int, offset: int = 0) -> np.ndarray:
    """Max of values[i+offset : i+offset+window) for each i (lookahead)."""
    n = int(values.shape[0])
    window = max(1, int(window))
    offset = max(0, int(offset))
    padded = np.concatenate([
        values[offset:] if offset else values,
        np.zeros(window + offset, dtype=values.dtype),
    ])
    return sliding_window_view(padded, window)[:n].max(axis=1).astype(values.dtype, copy=False)


def mapping_denom(combined: np.ndarray, config: PreviewConfig) -> float:
    """Scale for envelope+lookahead (~0..2 * peak). Shared so 'now' uses the same map."""
    ref_scale = 2.0 * max(config.reference_peak, 1e-6)
    peak = float(np.max(combined)) if combined.size else 0.0
    return min(max(peak, 1e-6), ref_scale)


def map_combined_to_lpi(
    combined: np.ndarray,
    config: PreviewConfig,
    denom: float | None = None,
) -> np.ndarray:
    tight = float(config.lpi_tight)
    open_l = float(config.lpi_open)
    lo = min(tight, open_l)
    hi = max(tight, open_l)
    # combined is envelope + lookahead, so ~0..2 * peak. reference_peak on
    # both sides saturates to fully open. If this track never reaches that,
    # stretch so the actual peak becomes Open LPI and Tight stays put —
    # a range fit, not a DC offset of the whole curve.
    if denom is None:
        denom = mapping_denom(combined, config)
    norm = np.clip(combined / denom, 0.0, 1.0)
    lpi = tight - norm * (tight - open_l)
    return np.clip(lpi, lo, hi)


def apply_open_lookahead_hold(preview: np.ndarray, current: np.ndarray) -> np.ndarray:
    """More-open (lower LPI) of lookahead preview vs what current audio still needs."""
    return np.minimum(
        np.asarray(preview, dtype=np.float64),
        np.asarray(current, dtype=np.float64),
    )


def apply_causal_tighten_lowpass(
    lpi: np.ndarray,
    hop_s: float,
    cutoff_hz: float,
) -> np.ndarray:
    """Follow openings immediately; one-pole-smooth only while LPI is rising (tightening)."""
    if lpi.size < 2 or hop_s <= 0 or cutoff_hz <= 0:
        return lpi
    alpha = float(1.0 - np.exp(-2.0 * np.pi * cutoff_hz * hop_s))
    alpha = float(np.clip(alpha, 0.0, 1.0))
    target = np.asarray(lpi, dtype=np.float64)
    out = target.copy()
    for i in range(1, out.shape[0]):
        if target[i] <= out[i - 1]:
            out[i] = target[i]
        else:
            out[i] = out[i - 1] + alpha * (target[i] - out[i - 1])
    return out


def apply_lpi_lowpass(
    lpi: np.ndarray,
    hop_s: float,
    cutoff_hz: float,
    order: int = 2,
) -> np.ndarray:
    """Zero-phase low-pass on the hop-rate LPI curve. cutoff_hz <= 0 disables."""
    if lpi.size < 8 or hop_s <= 0 or cutoff_hz <= 0:
        return lpi
    nyquist = 0.5 / hop_s
    if cutoff_hz >= nyquist:
        return lpi
    order = int(np.clip(order, 1, 4))
    sos = butter(order, cutoff_hz / nyquist, btype='low', output='sos')
    try:
        return sosfiltfilt(sos, np.asarray(lpi, dtype=np.float64))
    except ValueError:
        return lpi


def lpi_quantize_levels(lo: int, hi: int, quantize: int) -> np.ndarray:
    """Valid LPI steps between open (lo) and tight (hi), including off-grid endpoints."""
    q = max(1, int(quantize))
    lo_i = int(min(lo, hi))
    hi_i = int(max(lo, hi))
    levels = {lo_i, hi_i}
    g = int(np.ceil(lo_i / q) * q)
    while g <= hi_i:
        levels.add(g)
        g += q
    g = lo_i
    while g <= hi_i:
        levels.add(int(g))
        g += q
    return np.array(sorted(levels), dtype=np.int64)


def apply_lpi_hysteresis(lpi: np.ndarray, quantize: int, lo: int, hi: int) -> np.ndarray:
    """Snap to the quantize grid, but only move after a full step of travel.

    Plain rounding chatters when the curve sits on a bin boundary — common in
    two-revolution mode, where sliding-max plateaus hover near Open LPI.
    """
    if lpi.size == 0:
        return lpi.astype(np.int32, copy=False)
    q = max(1, int(quantize))
    lo_i = int(min(lo, hi))
    hi_i = int(max(lo, hi))
    levels = lpi_quantize_levels(lo_i, hi_i, q)

    def snap(value: float) -> int:
        idx = int(np.argmin(np.abs(levels - float(value))))
        return int(levels[idx])

    out = np.empty(int(lpi.shape[0]), dtype=np.int32)
    held = snap(float(lpi[0]))
    out[0] = held
    for i in range(1, out.shape[0]):
        raw = float(lpi[i])
        if raw >= held + q or raw <= held - q:
            held = snap(raw)
        out[i] = held
    return out


def apply_slew(lpi: np.ndarray, hop_s: float, slew_ms: float, lpi_span: float) -> np.ndarray:
    if slew_ms <= 0 or lpi.shape[0] < 2:
        return lpi
    max_step = max(1.0, abs(lpi_span) * (hop_s * 1000.0) / slew_ms)
    out = lpi.astype(np.float64).copy()
    for i in range(1, out.shape[0]):
        delta = out[i] - out[i - 1]
        if abs(delta) > max_step:
            out[i] = out[i - 1] + np.sign(delta) * max_step
    return np.round(out).astype(np.int32)


def apply_min_hold(lpi: np.ndarray, min_hops: int) -> np.ndarray:
    if min_hops <= 1 or lpi.shape[0] < 2:
        return lpi
    out = np.empty_like(lpi)
    held = int(lpi[0])
    pending = None
    pending_count = 0
    for i, value in enumerate(lpi.tolist()):
        value = int(value)
        if value == held:
            pending = None
            pending_count = 0
        else:
            if pending == value:
                pending_count += 1
            else:
                pending = value
                pending_count = 1
            if pending_count >= min_hops:
                held = pending
                pending = None
                pending_count = 0
        out[i] = held
    return out


def collapse_events(times: np.ndarray, lpi: np.ndarray) -> List[IdxEvent]:
    events: List[IdxEvent] = []
    prev: int | None = None
    for t, value in zip(times.tolist(), lpi.tolist()):
        value = int(value)
        if prev is None or value != prev:
            events.append((float(t), value))
            prev = value
    if events and events[0][0] > 0.0:
        events.insert(0, (0.0, events[0][1]))
    elif not events:
        events.append((0.0, int(lpi[0]) if lpi.size else 0))
    return events


def analyse(wav: WavData, config: PreviewConfig | None = None) -> PreviewResult:
    config = config or PreviewConfig()
    revolution_s = revolution_period_s(config.rpm)
    filtered = lowpass_mid(wav.mid, wav.sample_rate, config.lpf_hz)
    times, envelope, hop_s = peak_envelope(filtered, wav.sample_rate, config.hop_ms)
    win = max(1, int(round(config.lookahead_revs * revolution_s / hop_s)))

    if config.two_rev:
        lookahead = forward_max(envelope, win, offset=0)
        following = forward_max(envelope, win, offset=win)
        combined = lookahead + following
    else:
        lookahead = forward_max(envelope, win, offset=0)
        combined = envelope + lookahead

    denom = mapping_denom(combined, config)
    lpi_preview = map_combined_to_lpi(combined, config, denom=denom)
    # Same 0..2*peak scale as combined: current level in both sum slots.
    lpi_now = map_combined_to_lpi(np.asarray(envelope, dtype=np.float64) * 2.0, config, denom=denom)
    lpi = apply_open_lookahead_hold(lpi_preview, lpi_now)
    lpi = apply_lpi_lowpass(lpi, hop_s, config.lpi_lpf_hz)
    lpi = apply_open_lookahead_hold(lpi, lpi_now)
    lpi = apply_causal_tighten_lowpass(lpi, hop_s, config.lpi_lpf_hz)
    lpi = apply_slew(lpi, hop_s, config.slew_ms, float(config.lpi_tight - config.lpi_open))
    lpi = apply_open_lookahead_hold(lpi, lpi_now)
    lo = min(config.lpi_tight, config.lpi_open)
    hi = max(config.lpi_tight, config.lpi_open)
    lpi = np.clip(lpi, lo, hi)
    lpi = apply_lpi_hysteresis(lpi, config.quantize, lo, hi)
    min_hops = max(1, int(round(config.min_hold_ms / (hop_s * 1000.0))))
    lpi = apply_min_hold(lpi, min_hops)

    duration_s = wav.mid.shape[0] / float(wav.sample_rate)
    return PreviewResult(
        config=config,
        duration_s=duration_s,
        revolution_s=revolution_s,
        hop_s=hop_s,
        envelope_times=times,
        envelope=envelope,
        lookahead=lookahead,
        combined=combined,
        lpi_dense=lpi,
        idx_events=collapse_events(times, lpi),
    )


def write_wav(path: str | Path, wav: WavData, channels: np.ndarray | None = None) -> None:
    """Write float channels back in the source WAV's original integer/float format."""
    path = Path(path)
    data = wav.channels if channels is None else np.asarray(channels)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    clipped = np.clip(data, -1.0, 1.0)
    dtype = np.dtype(getattr(wav, 'dtype_name', None) or 'int16')
    if np.issubdtype(dtype, np.floating):
        pcm = clipped.astype(dtype)
    else:
        info = np.iinfo(dtype)
        peak = float(max(abs(info.min), info.max))
        pcm = np.clip(np.round(clipped * peak), info.min, info.max).astype(dtype)
    if pcm.ndim == 2 and pcm.shape[1] == 1:
        pcm = pcm[:, 0]
    tmp = path.with_name(path.name + '.tmp')
    wavfile.write(tmp, int(wav.sample_rate), pcm)
    tmp.replace(path)


def write_idx(path: str | Path, events: Sequence[IdxEvent]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        for time_s, lpi in events:
            writer.writerow([f'{time_s:.3f}', int(lpi)])


def read_idx(path: str | Path) -> List[IdxEvent]:
    events: List[IdxEvent] = []
    with Path(path).open('r', newline='') as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                events.append((float(row[0]), int(float(row[1]))))
            except (TypeError, ValueError):
                continue
    events.sort(key=lambda item: item[0])
    return events


def set_idx_event_lpi(events: Sequence[IdxEvent], index: int, lpi: int) -> List[IdxEvent]:
    items = list(events)
    if index < 0 or index >= len(items):
        raise IndexError(index)
    time_s, _ = items[index]
    items[index] = (float(time_s), int(lpi))
    return items


def remove_idx_event_at(events: Sequence[IdxEvent], index: int) -> List[IdxEvent]:
    items = list(events)
    if index < 0 or index >= len(items):
        raise IndexError(index)
    if len(items) <= 1:
        raise ValueError('Cannot remove the last .idx event')
    del items[index]
    return items


def idx_event_index_at(events: Sequence[IdxEvent], time_s: float) -> int:
    """Index of the .idx row active at time_s (last event with time <= time_s)."""
    if not events:
        return -1
    event_t = np.array([event[0] for event in events], dtype=np.float64)
    index = int(np.searchsorted(event_t, float(time_s), side='right')) - 1
    return int(np.clip(index, 0, len(events) - 1))


def lpi_dense_from_events(times: np.ndarray, events: Sequence[IdxEvent]) -> np.ndarray:
    if times.size == 0:
        return np.zeros(0, dtype=np.int32)
    if not events:
        return np.zeros(int(times.shape[0]), dtype=np.int32)
    event_t = np.array([e[0] for e in events], dtype=np.float64)
    event_l = np.array([e[1] for e in events], dtype=np.int32)
    indexes = np.searchsorted(event_t, times, side='right') - 1
    indexes = np.clip(indexes, 0, event_l.shape[0] - 1)
    return event_l[indexes]


def apply_idx_overlay(result: PreviewResult, events: Sequence[IdxEvent]) -> PreviewResult:
    result.idx_events = list(events)
    result.lpi_dense = lpi_dense_from_events(result.envelope_times, result.idx_events)
    return result


def list_numbered_tracks(folder: str | Path) -> List[NumberedTrack]:
    folder = Path(folder)
    tracks: List[NumberedTrack] = []
    if not folder.is_dir():
        return tracks
    for path in folder.iterdir():
        match = _NUMBERED_WAV.match(path.name)
        if not match or not path.is_file():
            continue
        number = int(match.group(1))
        tracks.append(NumberedTrack(
            number=number,
            wav_path=path,
            idx_path=path.with_suffix('.idx'),
        ))
    tracks.sort(key=lambda item: item.number)
    return tracks


def write_env(path: str | Path, result: PreviewResult) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['time', 'peak', 'lookahead', 'combined', 'lpi'])
        for row in zip(
            result.envelope_times,
            result.envelope,
            result.lookahead,
            result.combined,
            result.lpi_dense,
        ):
            writer.writerow([
                f'{row[0]:.3f}',
                f'{row[1]:.6f}',
                f'{row[2]:.6f}',
                f'{row[3]:.6f}',
                int(row[4]),
            ])


def default_idx_path(wav_path: str | Path) -> Path:
    wav_path = Path(wav_path)
    return wav_path.with_suffix('.idx')


def default_env_path(wav_path: str | Path) -> Path:
    wav_path = Path(wav_path)
    return wav_path.with_suffix('.env.csv')


def downsample_minmax(samples: np.ndarray, sample_rate: int, max_pairs: int = 6000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cool Edit-style peak reduction for drawing a long waveform."""
    n = int(samples.shape[0])
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty
    duration = n / float(sample_rate)
    if n <= max_pairs * 2:
        times = np.arange(n, dtype=np.float64) / float(sample_rate)
        return times, samples.astype(np.float64), samples.astype(np.float64)
    bin_size = int(np.ceil(n / max_pairs))
    n_bins = int(np.ceil(n / bin_size))
    padded = np.zeros(n_bins * bin_size, dtype=np.float32)
    padded[:n] = samples
    frames = padded.reshape(n_bins, bin_size)
    mins = frames.min(axis=1)
    maxs = frames.max(axis=1)
    times = (np.arange(n_bins, dtype=np.float64) + 0.5) * bin_size / float(sample_rate)
    times = np.clip(times, 0.0, duration)
    return times, mins.astype(np.float64), maxs.astype(np.float64)
