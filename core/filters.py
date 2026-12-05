import numpy as np

from scipy.signal import iirnotch, filtfilt, butter, sosfiltfilt


def _validate_signal(signal, fs):
    """Validate a one-dimensional finite ECG signal and sampling rate."""
    try:
        signal = np.asarray(signal, dtype=float)
        fs = float(fs)
    except (TypeError, ValueError) as error:
        raise ValueError("Signal and sampling frequency must be numeric.") from error

    if signal.ndim != 1:
        raise ValueError("ECG signal must be one-dimensional.")
    if signal.size == 0:
        raise ValueError("ECG signal cannot be empty.")
    if not np.all(np.isfinite(signal)):
        raise ValueError("ECG signal contains invalid values.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    return signal, fs


def remove_powerline_noise(signal, fs, frequency=50, quality_factor=30):
    """Remove power-line interference using a zero-phase IIR notch filter."""
    signal, fs = _validate_signal(signal, fs)

    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Notch frequency must be positive.")
    if frequency >= fs / 2:
        raise ValueError("Notch frequency must be below the Nyquist frequency.")
    if not np.isfinite(quality_factor) or quality_factor <= 0:
        raise ValueError("Quality factor must be positive.")

    b, a = iirnotch(w0=frequency, Q=quality_factor, fs=fs)
    try:
        return filtfilt(b, a, signal)
    except ValueError as error:
        raise ValueError("Signal is too short for Notch filtering.") from error


def remove_baseline_wander(signal, sampling_rate, cutoff=0.5, order=4):
    """Remove low-frequency baseline wander using a Butterworth high-pass filter."""
    signal, sampling_rate = _validate_signal(signal, sampling_rate)

    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Cutoff frequency must be positive.")
    if cutoff >= sampling_rate / 2:
        raise ValueError("Cutoff must be below the Nyquist frequency.")
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Filter order must be a positive integer.")

    sos = butter(
        int(order), cutoff, btype="highpass", fs=sampling_rate, output="sos"
    )
    try:
        return sosfiltfilt(sos, signal)
    except ValueError as error:
        raise ValueError("Signal is too short for High-Pass filtering.") from error


def process_ecg_pipeline(
    signal,
    fs,
    baseline_cutoff=0.5,
    notch_frequency=50,
    quality_factor=30,
    filter_order=4,
):
    """Apply baseline-wander removal followed by power-line notch filtering.

    Returns a dictionary containing the input, baseline-corrected signal, and
    final filtered signal. Existing public keys and parameter defaults are kept.
    """
    signal, fs = _validate_signal(signal, fs)
    baseline_filtered = remove_baseline_wander(
        signal, fs, cutoff=baseline_cutoff, order=filter_order
    )
    final_filtered = remove_powerline_noise(
        baseline_filtered, fs, frequency=notch_frequency,
        quality_factor=quality_factor
    )

    return {
        "original": signal,
        "baseline_filtered": baseline_filtered,
        "final_filtered": final_filtered,
    }
