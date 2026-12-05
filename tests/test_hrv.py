import numpy as np
import pytest

from core.hrv import calculate_hrv, _remove_outlier_intervals


def make_peaks(intervals_seconds, fs=1000):
    samples = np.concatenate(([0.0], np.cumsum(intervals_seconds) * fs))
    return samples.astype(int)


def test_constant_rr_metrics_match_known_values():
    peaks = make_peaks([1.0, 1.0, 1.0, 1.0])
    result = calculate_hrv(peaks, 1000)

    assert result["mean_rr_ms"] == pytest.approx(1000.0)
    assert result["mean_nn_ms"] == pytest.approx(1000.0)
    assert result["sdnn_ms"] == pytest.approx(0.0)
    assert result["rmssd_ms"] == pytest.approx(0.0)
    assert result["pnn50_percent"] == pytest.approx(0.0)
    assert result["average_heart_rate"] == pytest.approx(60.0)
    assert result["valid_nn_count"] == 4


def test_known_variable_rr_metrics_match_manual_calculation():
    intervals = np.array([0.8, 1.0, 0.9, 1.1, 1.0])
    result = calculate_hrv(make_peaks(intervals), 1000)

    expected_ms = intervals * 1000
    expected_diffs = np.diff(expected_ms)

    assert result["mean_nn_ms"] == pytest.approx(np.mean(expected_ms))
    assert result["sdnn_ms"] == pytest.approx(np.std(expected_ms, ddof=1))
    assert result["rmssd_ms"] == pytest.approx(
        np.sqrt(np.mean(expected_diffs ** 2))
    )
    assert result["pnn50_percent"] == pytest.approx(
        100 * np.mean(np.abs(expected_diffs) > 50)
    )
    assert result["average_heart_rate"] == pytest.approx(
        60 / np.mean(intervals)
    )


def test_default_normal_symbol_filter_requires_both_endpoint_beats_normal():
    intervals = [0.8, 1.0, 0.9, 1.1, 1.0]
    peaks = make_peaks(intervals)
    symbols = ["N", "N", "V", "N", "N", "N"]

    result = calculate_hrv(peaks, 1000, beat_symbols=symbols)

    # Only intervals 0, 3 and 4 have two normal endpoint beats.
    assert result["candidate_nn_intervals"] == pytest.approx([0.8, 1.1, 1.0])
    assert result["normal_beat_count"] == 5
    assert result["symbol_filter_used"] is True


def test_custom_normal_symbols_are_respected():
    peaks = make_peaks([0.9, 1.0, 1.1, 1.0])
    symbols = ["N", "A", "A", "N", "N"]

    result = calculate_hrv(
        peaks,
        1000,
        beat_symbols=symbols,
        normal_symbols={"N", "A"},
    )

    assert result["candidate_nn_count"] == 4
    assert result["normal_beat_count"] == 5


def test_rmssd_does_not_bridge_excluded_beat_intervals():
    peaks = make_peaks([0.8, 1.0, 0.9, 1.1, 1.0])
    symbols = ["N", "N", "V", "N", "N", "N"]

    result = calculate_hrv(peaks, 1000, beat_symbols=symbols)

    # Original RR indices 0, 3, 4: only indices 3->4 are successive.
    assert result["nn_interval_indices"].tolist() == [0, 3, 4]
    assert result["successive_differences_ms"] == pytest.approx([-100.0])
    assert result["successive_pair_count"] == 1
    assert result["rmssd_ms"] == pytest.approx(100.0)


def test_physiological_limits_remove_implausible_intervals():
    peaks = make_peaks([0.8, 0.2, 1.0, 2.2, 0.9])
    result = calculate_hrv(
        peaks,
        1000,
        median_deviation_fraction=1.0,
    )

    assert result["removed_interval_count"] == 2
    assert np.all(result["nn_intervals"] >= 0.30)
    assert np.all(result["nn_intervals"] <= 2.00)


def test_local_median_screen_removes_an_isolated_outlier():
    intervals = np.array([1.0, 1.02, 1.8, 0.98, 1.01])
    indices = np.arange(intervals.size)

    cleaned, cleaned_indices, removed = _remove_outlier_intervals(
        intervals,
        indices,
        median_deviation_fraction=0.20,
    )

    assert removed == 1
    assert cleaned_indices.tolist() == [0, 1, 3, 4]
    assert cleaned == pytest.approx([1.0, 1.02, 0.98, 1.01])


def test_removed_interval_breaks_successive_difference_sequence():
    peaks = make_peaks([1.0, 1.0, 1.8, 1.0, 1.0])
    result = calculate_hrv(peaks, 1000)

    assert 2 not in result["nn_interval_indices"]
    assert result["successive_pair_count"] == 2
    assert result["successive_differences_ms"] == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize(
    "peaks, fs, message",
    [
        ([1, 2], 1000, "At least 3"),
        ([[1, 2, 3]], 1000, "one-dimensional"),
        ([1, 2, 3], 0, "positive finite"),
        ([1, 2, 3], float("nan"), "positive finite"),
        ([1, 2.5, 3], 1000, "integer sample"),
        ([1, 1, 3], 1000, "strictly increasing"),
        ([1, 3, 2], 1000, "strictly increasing"),
        ([1, np.inf, 3], 1000, "non-finite"),
    ],
)
def test_invalid_peak_inputs_are_rejected(peaks, fs, message):
    with pytest.raises(ValueError, match=message):
        calculate_hrv(peaks, fs)


def test_invalid_beat_symbol_length_is_rejected():
    peaks = make_peaks([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="exactly one symbol"):
        calculate_hrv(peaks, 1000, beat_symbols=["N", "N"])


def test_empty_normal_symbol_set_is_rejected():
    peaks = make_peaks([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_hrv(
            peaks,
            1000,
            beat_symbols=["N"] * 4,
            normal_symbols=set(),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_interval_seconds": 0},
        {"max_interval_seconds": 0.2},
        {"min_interval_seconds": 1.0, "max_interval_seconds": 1.0},
        {"median_deviation_fraction": -0.1},
        {"median_deviation_fraction": 1.1},
    ],
)
def test_invalid_screening_parameters_are_rejected(kwargs):
    peaks = make_peaks([1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        calculate_hrv(peaks, 1000, **kwargs)


def test_insufficient_valid_nn_intervals_raise_clear_error():
    peaks = make_peaks([0.2, 0.2, 0.2])
    with pytest.raises(ValueError, match="Not enough valid NN intervals"):
        calculate_hrv(peaks, 1000)
