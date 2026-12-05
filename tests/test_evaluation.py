
import numpy as np

from core.evaluation import (
    calculate_snr,
    calculate_rmse,
    evaluate_filtering,
)


def test_rmse_is_zero_for_identical_signals():
    signal = np.array([1.0, 2.0, 3.0, 4.0])

    result = calculate_rmse(signal, signal)

    assert np.isclose(result, 0.0)


def test_rmse_calculates_expected_value():
    reference = np.array([1.0, 2.0, 3.0])
    test_signal = np.array([2.0, 2.0, 4.0])

    result = calculate_rmse(reference, test_signal)

    assert np.isclose(result, np.sqrt(2 / 3))


def test_snr_is_infinite_for_identical_signals():
    signal = np.array([1.0, 2.0, 3.0, 4.0])

    result = calculate_snr(signal, signal)

    assert np.isinf(result)


def test_snr_is_finite_for_noisy_signal():
    reference = np.sin(np.linspace(0, 10, 1000))
    noisy = reference + 0.1 * np.random.default_rng(42).normal(size=1000)

    result = calculate_snr(reference, noisy)

    assert np.isfinite(result)



def test_evaluate_filtering_returns_metrics():
    reference = np.sin(np.linspace(0, 10, 1000))
    noisy = reference + 0.1 * np.random.default_rng(42).normal(size=1000)

    result = evaluate_filtering(
        reference,
        noisy,
        {"Filtered Signal": noisy},
    )

    assert isinstance(result, dict)
    assert "Noisy Signal" in result
    assert "Filtered Signal" in result

    assert "snr_db" in result["Noisy Signal"]
    assert "rmse" in result["Noisy Signal"]

    assert "snr_db" in result["Filtered Signal"]
    assert "rmse" in result["Filtered Signal"]

