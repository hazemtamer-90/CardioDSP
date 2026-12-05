
import numpy as np


def _validate_signals(reference, test_signal):
    """Validate two signals before calculating evaluation metrics."""

    reference = np.asarray(reference, dtype=float)
    test_signal = np.asarray(test_signal, dtype=float)

    if reference.ndim != 1 or test_signal.ndim != 1:
        raise ValueError("Both signals must be one-dimensional.")

    if reference.size == 0 or test_signal.size == 0:
        raise ValueError("Signals cannot be empty.")

    if reference.size != test_signal.size:
        raise ValueError(
            "Signals must have the same number of samples."
        )

    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference signal contains invalid values.")

    if not np.all(np.isfinite(test_signal)):
        raise ValueError("Test signal contains invalid values.")

    return reference, test_signal


def calculate_snr(reference, test_signal, remove_dc=False):
    """
    Calculate SNR in dB using a known clean reference.

    Residual error = Test signal - Clean reference.

    If remove_dc is True, the mean is removed from both signals
    before calculating signal and error power.
    """

    reference, test_signal = _validate_signals(
        reference, test_signal
    )

    if remove_dc:
        reference = reference - np.mean(reference)
        test_signal = test_signal - np.mean(test_signal)

    error = test_signal - reference

    signal_power = float(np.mean(reference ** 2))
    noise_power = float(np.mean(error ** 2))

    if signal_power <= 0:
        raise ValueError("Reference signal has zero power.")

    if noise_power == 0:
        return float("inf")

    snr_db = 10.0 * np.log10(signal_power / noise_power)

    return float(snr_db)


def calculate_rmse(reference, test_signal):
    """Calculate Root Mean Square Error between two signals."""

    reference, test_signal = _validate_signals(
        reference, test_signal
    )

    error = reference - test_signal

    rmse = np.sqrt(np.mean(error ** 2))

    return float(rmse)


def calculate_rms(signal):
    """Calculate Root Mean Square amplitude."""

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Signal must be a non-empty 1D array.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains invalid values.")

    return float(np.sqrt(np.mean(signal ** 2)))


def evaluate_filtering(reference, noisy_signal, filtered_signals):
    """
    Evaluate noisy and filtered ECG signals against a clean reference.

    Parameters
    ----------
    reference : array-like
        Clean reference ECG signal.
    noisy_signal : array-like
        ECG signal containing simulated noise.
    filtered_signals : dict
        Dictionary of filtered ECG signals.

    Returns
    -------
    dict
        SNR, RMSE, signal RMS, and residual RMS for each stage.
    """

    reference, noisy_signal = _validate_signals(
        reference, noisy_signal
    )

    if not isinstance(filtered_signals, dict):
        raise TypeError("filtered_signals must be a dictionary.")

    signals_to_evaluate = {
        "Noisy Signal": noisy_signal
    }

    for filter_name, filtered_signal in filtered_signals.items():

        if not isinstance(filter_name, str) or not filter_name.strip():
            raise ValueError("Every filter must have a valid name.")

        signals_to_evaluate[filter_name] = filtered_signal

    results = {}

    for name, processed_signal in signals_to_evaluate.items():

        processed_signal = np.asarray(
            processed_signal, dtype=float
        )

        reference_checked, processed_checked = _validate_signals(
            reference, processed_signal
        )

        residual = processed_checked - reference_checked

        results[name] = {
            "snr_db": calculate_snr(
                reference_checked, processed_checked
            ),
            "rmse": calculate_rmse(
                reference_checked, processed_checked
            ),
            "signal_rms": calculate_rms(reference_checked),
            "residual_rms": calculate_rms(residual),
        }

    return results
