
import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# 1. ECG TIME DOMAIN PLOT
# ==========================================

def plot_ecg(
    signal,
    sampling_rate,
    title="ECG Signal"
):
    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("ECG signal must be a non-empty 1D array.")

    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be greater than zero.")

    # Generate time axis
    time = np.arange(len(signal)) / sampling_rate

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 4))

    ax.plot(
        time,
        signal,
        linewidth=0.8,
        label="ECG Signal"
    )

    ax.set_title(title)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig


# ==========================================
# 2. FREQUENCY DOMAIN ANALYSIS (FFT)
# ==========================================

def plot_frequency_spectrum(
    signal,
    sampling_rate,
    title="Frequency Spectrum"
):
    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("ECG signal must be a non-empty 1D array.")

    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be greater than zero.")

    # Remove DC component
    signal = signal - np.mean(signal)

    # Number of samples
    n = len(signal)

    # Calculate FFT
    fft_values = np.fft.rfft(signal)

    # Calculate single-sided amplitude spectrum
    amplitude = np.abs(fft_values) / n

    # Correct amplitude for single-sided spectrum
    if n % 2 == 0:
        amplitude[1:-1] *= 2
    else:
        amplitude[1:] *= 2

    # Generate frequency axis
    frequencies = np.fft.rfftfreq(
        n,
        d=1 / sampling_rate
    )

    # Create frequency plot
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        frequencies,
        amplitude,
        linewidth=0.8
    )

    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")

    ax.set_xlim(0, min(100, sampling_rate / 2))

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    return fig


# ==========================================
# 3. R-PEAK DETECTION VISUALIZATION
# ==========================================

def plot_r_peaks(
    signal,
    sampling_rate,
    detected_peaks,
    reference_peaks=None,
    duration=5
):
    signal = np.asarray(signal, dtype=float)

    detected_peaks = np.asarray(
        detected_peaks,
        dtype=int
    )

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("ECG signal must be a non-empty 1D array.")

    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be greater than zero.")

    if duration <= 0:
        raise ValueError("Duration must be greater than zero.")

    # Determine number of samples to display
    number_of_samples = min(
        len(signal),
        int(duration * sampling_rate)
    )

    # Generate time axis
    time = (
        np.arange(number_of_samples)
        / sampling_rate
    )

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 5))

    # Plot ECG signal
    ax.plot(
        time,
        signal[:number_of_samples],
        linewidth=0.8,
        label="ECG Signal"
    )

    # Keep detected peaks inside displayed signal
    valid_detected = detected_peaks[
        (detected_peaks >= 0)
        & (detected_peaks < number_of_samples)
    ]

    # Plot detected R-peaks
    if len(valid_detected) > 0:

        ax.scatter(
            valid_detected / sampling_rate,
            signal[valid_detected],
            color="red",
            marker="o",
            s=35,
            label="Detected R-Peaks",
            zorder=3
        )

    # Plot reference annotations if provided
    if reference_peaks is not None:

        reference_peaks = np.asarray(
            reference_peaks,
            dtype=int
        )

        valid_reference = reference_peaks[
            (reference_peaks >= 0)
            & (reference_peaks < number_of_samples)
        ]

        if len(valid_reference) > 0:

            ax.scatter(
                valid_reference / sampling_rate,
                signal[valid_reference],
                color="green",
                marker="x",
                s=45,
                label="Reference Annotations",
                zorder=4
            )

    ax.set_title("ECG R-Peak Detection")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig
