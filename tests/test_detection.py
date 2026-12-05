import numpy as np
import pytest

from core.detection import (
    detect_r_peaks,
    detect_r_peaks_adaptive,
    evaluate_detection,
)


def create_synthetic_ecg():
    """Create a clean ECG-like signal with regularly spaced QRS pulses."""
    fs = 360
    duration = 10
    time = np.arange(0, duration, 1 / fs)

    signal = np.zeros_like(time)
    peak_times = np.arange(1, duration - 0.5, 1)

    for peak_time in peak_times:
        signal += np.exp(
            -0.5 * ((time - peak_time) / 0.025) ** 2
        )

    return signal, fs


def create_variable_amplitude_noisy_ecg(seed=42):
    """
    Create a synthetic ECG with changing QRS amplitudes and additive noise.

    This dataset is intended for a controlled unit test, not as a substitute
    for validation on annotated clinical ECG databases.
    """
    fs = 360
    duration = 12
    time = np.arange(0, duration, 1 / fs)

    signal = np.zeros_like(time)
    peak_times = np.arange(1, 11, 1)
    amplitudes = np.array([
        1.0, 0.65, 0.35, 0.90, 0.28,
        0.75, 0.40, 1.0, 0.30, 0.80,
    ])

    for peak_time, amplitude in zip(peak_times, amplitudes):
        signal += amplitude * np.exp(
            -0.5 * ((time - peak_time) / 0.025) ** 2
        )

    rng = np.random.default_rng(seed)
    signal += 0.025 * rng.normal(size=time.size)

    reference_peaks = np.round(peak_times * fs).astype(int)
    return signal, fs, reference_peaks


# ============================================================
# BASELINE DETECTOR TESTS
# ============================================================

def test_detection_returns_valid_peaks():
    signal, fs = create_synthetic_ecg()

    peaks = np.asarray(detect_r_peaks(signal, fs))

    assert peaks.ndim == 1
    assert np.all(np.isfinite(peaks))
    assert np.all(peaks >= 0)
    assert np.all(peaks < len(signal))


def test_detected_peaks_are_chronological():
    signal, fs = create_synthetic_ecg()

    peaks = np.asarray(detect_r_peaks(signal, fs))

    assert np.all(np.diff(peaks) > 0)


def test_detected_peaks_respect_minimum_distance():
    signal, fs = create_synthetic_ecg()

    peaks = np.asarray(detect_r_peaks(signal, fs))

    if len(peaks) > 1:
        assert np.all(np.diff(peaks) >= int(0.25 * fs))


def test_detected_peaks_match_reference_locations():
    signal, fs = create_synthetic_ecg()

    detected_peaks = np.asarray(
        detect_r_peaks(signal, fs),
        dtype=int,
    )

    expected_times = np.arange(1, 9.5, 1)
    reference_peaks = np.round(expected_times * fs).astype(int)

    tolerance_samples = int(0.05 * fs)

    assert len(detected_peaks) == len(reference_peaks)

    for reference_peak in reference_peaks:
        errors = np.abs(detected_peaks - reference_peak)
        assert np.min(errors) <= tolerance_samples, (
            f"Missed reference peak at sample {reference_peak}"
        )


# ============================================================
# ADAPTIVE DETECTOR TESTS
# ============================================================

def test_adaptive_detection_returns_valid_chronological_peaks():
    signal, fs, _ = create_variable_amplitude_noisy_ecg()

    peaks = np.asarray(
        detect_r_peaks_adaptive(signal, fs),
        dtype=int,
    )

    assert peaks.ndim == 1
    assert np.all(np.isfinite(peaks))
    assert np.all(peaks >= 0)
    assert np.all(peaks < len(signal))
    assert np.all(np.diff(peaks) > 0)


def test_adaptive_detection_respects_minimum_r_distance():
    signal, fs, _ = create_variable_amplitude_noisy_ecg()

    peaks = np.asarray(
        detect_r_peaks_adaptive(signal, fs),
        dtype=int,
    )

    if len(peaks) > 1:
        assert np.all(np.diff(peaks) >= int(0.25 * fs))


def test_adaptive_detection_handles_variable_qrs_amplitudes_and_noise():
    signal, fs, reference_peaks = create_variable_amplitude_noisy_ecg()

    detected_peaks = detect_r_peaks_adaptive(signal, fs)

    metrics = evaluate_detection(
        detected_peaks,
        reference_peaks,
        fs,
        tolerance_seconds=0.08,
    )

    # Require reliable recovery of the known synthetic beats.
    # Do not require adaptive detection to outperform the baseline:
    # that must be established by broader benchmark experiments.
    assert metrics["sensitivity"] >= 0.90
    assert metrics["false_positives"] <= 3
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["f1_score"] <= 1.0


def test_adaptive_detection_rejects_invalid_polarity():
    signal, fs, _ = create_variable_amplitude_noisy_ecg()

    with pytest.raises(ValueError, match="Polarity"):
        detect_r_peaks_adaptive(signal, fs, polarity="invalid")


def test_adaptive_detection_rejects_invalid_threshold_parameters():
    signal, fs, _ = create_variable_amplitude_noisy_ecg()

    with pytest.raises(ValueError, match="threshold_scale"):
        detect_r_peaks_adaptive(
            signal,
            fs,
            threshold_scale=0,
        )


def test_adaptive_detection_rejects_invalid_refinement_source():
    signal, fs, _ = create_variable_amplitude_noisy_ecg()

    with pytest.raises(ValueError, match="refinement_source"):
        detect_r_peaks_adaptive(
            signal,
            fs,
            refinement_source="unknown",
        )
