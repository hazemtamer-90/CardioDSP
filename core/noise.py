
import numpy as np


def _validate_signal(signal, fs):
    """Validate an input signal and its sampling frequency."""

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1:
        raise ValueError("Signal must be one-dimensional.")

    if signal.size == 0:
        raise ValueError("Signal cannot be empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains invalid values.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    return signal


def add_powerline_noise(
    signal,
    fs,
    frequency=50,
    target_snr_db=10
):
    """
    Add sinusoidal powerline interference to an ECG signal.

    The interference amplitude is adjusted to achieve the
    requested SNR relative to the centered ECG signal.

    Parameters
    ----------
    signal : array-like
        Clean ECG signal.
    fs : float
        Sampling frequency in Hz.
    frequency : float
        Powerline interference frequency in Hz.
    target_snr_db : float
        Desired signal-to-noise ratio in dB.

    Returns
    -------
    numpy.ndarray
        ECG signal containing simulated powerline noise.
    """

    signal = _validate_signal(signal, fs)

    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Noise frequency must be positive.")

    if frequency >= fs / 2:
        raise ValueError(
            "Noise frequency must be below the Nyquist frequency."
        )

    if not np.isfinite(target_snr_db):
        raise ValueError("Target SNR must be finite.")

    # Generate the time axis.
    time = np.arange(signal.size, dtype=float) / fs

    # Generate sinusoidal powerline interference.
    noise = np.sin(2 * np.pi * frequency * time)

    # Remove DC components for accurate power calculations.
    signal_centered = signal - np.mean(signal)
    noise = noise - np.mean(noise)

    # Calculate signal and noise power.
    signal_power = float(np.mean(signal_centered ** 2))
    noise_power = float(np.mean(noise ** 2))

    if signal_power <= 0:
        raise ValueError("ECG signal has zero AC power.")

    if noise_power <= 0:
        raise ValueError("Generated noise has zero power.")

    # Calculate the required noise power.
    target_noise_power = (
        signal_power / (10 ** (target_snr_db / 10))
    )

    # Scale the interference to achieve the target SNR.
    noise = noise * np.sqrt(
        target_noise_power / noise_power
    )

    # Add the interference to the original ECG.
    noisy_signal = signal + noise

    return noisy_signal


def add_baseline_wander(
    signal,
    fs,
    frequency=0.3,
    amplitude=0.2
):
    """
    Add low-frequency baseline wander to an ECG signal.

    Parameters
    ----------
    signal : array-like
        Clean ECG signal.
    fs : float
        Sampling frequency in Hz.
    frequency : float
        Baseline drift frequency in Hz.
    amplitude : float
        Peak amplitude of the baseline drift.

    Returns
    -------
    numpy.ndarray
        ECG signal containing baseline wander.
    """

    signal = _validate_signal(signal, fs)

    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Baseline frequency must be positive.")

    if frequency >= fs / 2:
        raise ValueError(
            "Baseline frequency must be below the Nyquist frequency."
        )

    if not np.isfinite(amplitude) or amplitude < 0:
        raise ValueError(
            "Baseline amplitude must be finite and non-negative."
        )

    # Generate the time axis.
    time = np.arange(signal.size, dtype=float) / fs

    # Generate low-frequency baseline drift.
    baseline_noise = amplitude * np.sin(
        2 * np.pi * frequency * time
    )

    # Add baseline drift to the ECG signal.
    noisy_signal = signal + baseline_noise

    return noisy_signal
