import numpy as np
import pytest
from scipy.signal import periodogram

from core.filters import (
    remove_powerline_noise,
    remove_baseline_wander,
    process_ecg_pipeline,
)


FS = 360
DURATION = 10


def _synthetic_ecg(fs=FS, duration=DURATION):
    """Simple repeatable P-QRS-T-like waveform for signal-processing tests."""
    t = np.arange(int(fs * duration)) / fs
    ecg = np.zeros_like(t)
    beat_times = np.arange(0.8, duration - 0.3, 1.0)
    for beat in beat_times:
        ecg += 0.12 * np.exp(-0.5 * ((t - (beat - 0.20)) / 0.045) ** 2)  # P
        ecg -= 0.15 * np.exp(-0.5 * ((t - (beat - 0.025)) / 0.012) ** 2) # Q
        ecg += 1.00 * np.exp(-0.5 * ((t - beat) / 0.010) ** 2)           # R
        ecg -= 0.25 * np.exp(-0.5 * ((t - (beat + 0.025)) / 0.014) ** 2) # S
        ecg += 0.30 * np.exp(-0.5 * ((t - (beat + 0.25)) / 0.075) ** 2) # T
    return t, ecg, beat_times


def _tone_amplitude(signal, fs, frequency):
    t = np.arange(len(signal)) / fs
    # Least-squares sinusoid amplitude; insensitive to unrelated frequencies.
    design = np.column_stack((np.sin(2 * np.pi * frequency * t),
                              np.cos(2 * np.pi * frequency * t),
                              np.ones(len(t))))
    coeff, *_ = np.linalg.lstsq(design, signal, rcond=None)
    return float(np.hypot(coeff[0], coeff[1]))


def _interior(signal, fs, margin=1.0):
    n = int(margin * fs)
    return signal[n:-n]


def test_notch_filter_suppresses_50hz_interference():
    t, clean, _ = _synthetic_ecg()
    noisy = clean + 0.25 * np.sin(2 * np.pi * 50 * t)
    filtered = remove_powerline_noise(noisy, FS, frequency=50, quality_factor=30)
    before = _tone_amplitude(_interior(noisy, FS), FS, 50)
    after = _tone_amplitude(_interior(filtered, FS), FS, 50)
    assert after < before * 0.15


def test_notch_filter_preserves_qrs_peak_amplitude_reasonably():
    t, clean, beat_times = _synthetic_ecg()
    noisy = clean + 0.20 * np.sin(2 * np.pi * 50 * t)
    filtered = remove_powerline_noise(noisy, FS)
    shifts = []
    amplitude_ratios = []
    for beat in beat_times:
        lo, hi = int((beat - 0.06) * FS), int((beat + 0.06) * FS)
        clean_peak = lo + np.argmax(clean[lo:hi])
        filt_peak = lo + np.argmax(filtered[lo:hi])
        shifts.append(abs(filt_peak - clean_peak) / FS * 1000)
        amplitude_ratios.append(filtered[filt_peak] / clean[clean_peak])
    assert max(shifts) <= 5.0
    assert np.mean(amplitude_ratios) > 0.90
    assert np.mean(amplitude_ratios) < 1.10


def test_highpass_filter_reduces_baseline_wander():
    t, clean, _ = _synthetic_ecg()
    wander = 0.5 * np.sin(2 * np.pi * 0.2 * t)
    noisy = clean + wander
    filtered = remove_baseline_wander(noisy, FS, cutoff=0.5, order=4)
    before = _tone_amplitude(_interior(noisy, FS), FS, 0.2)
    after = _tone_amplitude(_interior(filtered, FS), FS, 0.2)
    assert after < before * 0.20


def test_highpass_preserves_qrs_timing_and_shape():
    _, clean, beat_times = _synthetic_ecg()
    filtered = remove_baseline_wander(clean, FS, cutoff=0.5, order=4)
    shifts = []
    ratios = []
    for beat in beat_times:
        lo, hi = int((beat - 0.06) * FS), int((beat + 0.06) * FS)
        clean_peak = lo + np.argmax(clean[lo:hi])
        filt_peak = lo + np.argmax(filtered[lo:hi])
        shifts.append(abs(filt_peak - clean_peak) / FS * 1000)
        ratios.append(filtered[filt_peak] / clean[clean_peak])
    assert max(shifts) <= 5.0
    assert 0.85 < np.mean(ratios) < 1.15


def test_pipeline_returns_expected_stages_and_lengths():
    t, clean, _ = _synthetic_ecg()
    noisy = clean + 0.2 * np.sin(2 * np.pi * 0.2 * t) + 0.1 * np.sin(2 * np.pi * 50 * t)
    result = process_ecg_pipeline(noisy, FS)
    assert set(result) == {"original", "baseline_filtered", "final_filtered"}
    assert all(len(value) == len(noisy) for value in result.values())
    assert np.all(np.isfinite(result["final_filtered"]))


@pytest.mark.parametrize("bad_signal", [[], [1.0, np.nan], [1.0, np.inf]])
def test_invalid_signal_is_rejected(bad_signal):
    with pytest.raises(ValueError):
        remove_powerline_noise(bad_signal, FS)


def test_multidimensional_signal_is_rejected():
    with pytest.raises(ValueError, match="one-dimensional"):
        remove_baseline_wander(np.ones((2, 10)), FS)


def test_invalid_sampling_rate_is_rejected():
    with pytest.raises(ValueError):
        remove_powerline_noise(np.ones(100), 0)


def test_invalid_filter_parameters_are_rejected():
    x = np.ones(FS * 2)
    with pytest.raises(ValueError):
        remove_powerline_noise(x, FS, frequency=FS / 2)
    with pytest.raises(ValueError):
        remove_powerline_noise(x, FS, quality_factor=0)
    with pytest.raises(ValueError):
        remove_baseline_wander(x, FS, cutoff=0)
    with pytest.raises(ValueError):
        remove_baseline_wander(x, FS, order=0)
