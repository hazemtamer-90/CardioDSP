import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import median_filter


# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def _validate_sampling_rate(sampling_rate):
    """Validate and return the sampling frequency in Hz."""
    if (
        not np.isscalar(sampling_rate)
        or not np.isfinite(sampling_rate)
        or sampling_rate <= 0
    ):
        raise ValueError("Sampling rate must be a positive finite number.")

    return float(sampling_rate)


def _validate_peak_indices(peaks, name="R-peaks"):
    """Validate, convert, and sort one-dimensional sample indices."""
    raw_peaks = np.asarray(peaks)

    if raw_peaks.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")

    if not np.issubdtype(raw_peaks.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values.")

    peaks = np.asarray(raw_peaks, dtype=float)

    if not np.all(np.isfinite(peaks)):
        raise ValueError(f"{name} contain NaN or infinite values.")

    if np.any(peaks != np.floor(peaks)):
        raise ValueError(f"{name} must contain integer sample indices.")

    peaks = peaks.astype(int)

    if np.any(peaks < 0):
        raise ValueError(f"{name} cannot contain negative indices.")

    if np.unique(peaks).size != peaks.size:
        raise ValueError(f"{name} must not contain duplicate indices.")

    return np.sort(peaks)


def _validate_ecg_signal(signal):
    """Validate and return a finite, non-empty 1-D ECG array."""
    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("ECG signal must be a non-empty 1D array.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("ECG signal contains NaN or infinite values.")

    return signal


# ============================================================
# 2. R-PEAK DETECTION
# ============================================================

def detect_r_peaks(
    signal,
    sampling_rate,
    polarity="both",
    prominence_factor=0.5,
    integration_window_seconds=0.12,
    candidate_distance_seconds=0.20,
    refinement_window_seconds=0.08,
    minimum_r_distance_seconds=0.25,
    refinement_source="raw",
):
    """
    Detect ECG R-peaks using a simplified Pan-Tompkins-inspired method.

    Processing stages:
        1. Band-pass filtering (5-15 Hz)
        2. First difference (derivative approximation)
        3. Squaring
        4. Moving-window integration
        5. Candidate detection using signal prominence
        6. Local R-peak refinement
        7. Removal of duplicate detections

    Parameters
    ----------
    signal : array-like
        One-dimensional ECG signal.
    sampling_rate : float
        Sampling frequency in Hz.
    polarity : {"positive", "negative", "both"}, default="both"
        Select the positive peak, negative peak, or largest absolute
        deflection during local refinement. "both" is the default because
        ECG QRS morphology can have either polarity.
    prominence_factor : float, default=0.5
        Multiplier applied to the standard deviation of the integrated
        signal to set the candidate prominence threshold.
    integration_window_seconds : float, default=0.12
        Moving integration window duration.
    candidate_distance_seconds : float, default=0.20
        Minimum distance between candidate peaks.
    refinement_window_seconds : float, default=0.08
        Half-width of the local window used to refine each candidate.
    minimum_r_distance_seconds : float, default=0.25
        Minimum separation between final R-peak detections.
    refinement_source : {"raw", "filtered"}, default="raw"
        Signal used to locate the final peak after candidate detection.
        Candidate detection still uses the band-pass filtered signal.
        "raw" can preserve sharp paced-QRS peaks that may be attenuated
        or reshaped by the 5-15 Hz filter. "filtered" reproduces the
        previous refinement behavior.

    Returns
    -------
    numpy.ndarray
        Sorted detected R-peak sample indices.

    Notes
    -----
    This is a simplified Pan-Tompkins-inspired detector, not a complete
    implementation of the original adaptive-threshold Pan-Tompkins method.
    The default global prominence threshold may need further development
    and validation on multiple records and morphologies.
    """
    signal = _validate_ecg_signal(signal)
    sampling_rate = _validate_sampling_rate(sampling_rate)

    if sampling_rate <= 30:
        raise ValueError("Sampling rate must be greater than 30 Hz.")

    if signal.size < int(sampling_rate):
        raise ValueError("ECG signal is too short for reliable detection.")

    if polarity not in ("positive", "negative", "both"):
        raise ValueError("Polarity must be 'positive', 'negative', or 'both'.")

    if refinement_source not in ("raw", "filtered"):
        raise ValueError("refinement_source must be 'raw' or 'filtered'.")

    numeric_parameters = {
        "prominence_factor": prominence_factor,
        "integration_window_seconds": integration_window_seconds,
        "candidate_distance_seconds": candidate_distance_seconds,
        "refinement_window_seconds": refinement_window_seconds,
        "minimum_r_distance_seconds": minimum_r_distance_seconds,
    }
    for name, value in numeric_parameters.items():
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number.")

    # --------------------------------------------------------
    # Step 1: Band-pass filtering
    # --------------------------------------------------------
    low_cutoff = 5.0
    high_cutoff = 15.0

    if high_cutoff >= sampling_rate / 2:
        raise ValueError(
            "Sampling rate is too low for the selected 5-15 Hz band-pass filter."
        )

    sos = butter(
        2,
        [low_cutoff, high_cutoff],
        btype="bandpass",
        fs=sampling_rate,
        output="sos",
    )

    try:
        filtered_signal = sosfiltfilt(sos, signal)
    except ValueError as error:
        raise ValueError(
            "ECG signal is too short for band-pass filtering."
        ) from error

    # --------------------------------------------------------
    # Step 2: Derivative
    # --------------------------------------------------------
    derivative = np.diff(filtered_signal, prepend=filtered_signal[0])

    # --------------------------------------------------------
    # Step 3: Squaring
    # --------------------------------------------------------
    squared_signal = derivative ** 2

    # --------------------------------------------------------
    # Step 4: Moving-window integration
    # --------------------------------------------------------
    window_size = max(
        1, int(round(integration_window_seconds * sampling_rate))
    )
    integration_window = np.ones(window_size, dtype=float) / window_size

    integrated_signal = np.convolve(
        squared_signal,
        integration_window,
        mode="same",
    )

    # --------------------------------------------------------
    # Step 5: Candidate detection
    # --------------------------------------------------------
    minimum_distance = max(
        1, int(round(candidate_distance_seconds * sampling_rate))
    )
    prominence_threshold = prominence_factor * np.std(integrated_signal)

    if not np.isfinite(prominence_threshold) or prominence_threshold <= 0:
        return np.array([], dtype=int)

    candidates, _ = find_peaks(
        integrated_signal,
        distance=minimum_distance,
        prominence=prominence_threshold,
    )

    # --------------------------------------------------------
    # Step 6: Refine candidate locations
    # --------------------------------------------------------
    search_radius = max(
        1, int(round(refinement_window_seconds * sampling_rate))
    )
    detected_peaks = []

    # Use the filtered signal to find QRS candidates, but optionally use
    # the raw signal to locate the sharp local ECG deflection.
    refinement_signal = (
        signal if refinement_source == "raw" else filtered_signal
    )

    for candidate in candidates:
        start = max(0, int(candidate) - search_radius)
        end = min(signal.size, int(candidate) + search_radius + 1)

        local_segment = refinement_signal[start:end]
        if local_segment.size == 0:
            continue

        if polarity == "positive":
            local_peak = int(np.argmax(local_segment))
        elif polarity == "negative":
            local_peak = int(np.argmin(local_segment))
        else:
            local_peak = int(np.argmax(np.abs(local_segment)))

        detected_peaks.append(start + local_peak)

    if not detected_peaks:
        return np.array([], dtype=int)

    detected_peaks = np.unique(np.asarray(detected_peaks, dtype=int))

    # --------------------------------------------------------
    # Step 7: Remove duplicate detections
    # --------------------------------------------------------
    minimum_r_distance = max(
        1, int(round(minimum_r_distance_seconds * sampling_rate))
    )
    final_peaks = []

    for peak in detected_peaks:
        if not final_peaks:
            final_peaks.append(int(peak))
            continue

        previous = final_peaks[-1]

        if peak - previous >= minimum_r_distance:
            final_peaks.append(int(peak))
            continue

        # If two candidates are too close, retain the stronger local
        # deflection according to the selected polarity.
        if polarity == "positive":
            replace_peak = refinement_signal[peak] > refinement_signal[previous]
        elif polarity == "negative":
            replace_peak = refinement_signal[peak] < refinement_signal[previous]
        else:
            replace_peak = (
                abs(refinement_signal[peak]) > abs(refinement_signal[previous])
            )

        if replace_peak:
            final_peaks[-1] = int(peak)

    return np.asarray(final_peaks, dtype=int)



# ============================================================
# 2B. ADAPTIVE R-PEAK DETECTION
# ============================================================

def detect_r_peaks_adaptive(
    signal,
    sampling_rate,
    polarity="both",
    integration_window_seconds=0.12,
    candidate_distance_seconds=0.20,
    refinement_window_seconds=0.08,
    minimum_r_distance_seconds=0.25,
    threshold_window_seconds=2.0,
    threshold_scale=3.0,
    refinement_source="raw",
):
    """
    Detect ECG R-peaks using a local robust adaptive threshold.

    The detector shares the same preprocessing and refinement strategy
    as detect_r_peaks(), but replaces the recording-wide prominence
    threshold with a local median + scaled MAD threshold.

    This is an experimental adaptive detector, not a complete
    Pan-Tompkins implementation. Its parameters require validation
    on annotated ECG recordings.
    """
    signal = _validate_ecg_signal(signal)
    sampling_rate = _validate_sampling_rate(sampling_rate)

    if sampling_rate <= 30:
        raise ValueError("Sampling rate must be greater than 30 Hz.")

    if signal.size < int(sampling_rate):
        raise ValueError("ECG signal is too short for reliable detection.")

    if polarity not in ("positive", "negative", "both"):
        raise ValueError("Polarity must be 'positive', 'negative', or 'both'.")

    if refinement_source not in ("raw", "filtered"):
        raise ValueError("refinement_source must be 'raw' or 'filtered'.")

    numeric_parameters = {
        "integration_window_seconds": integration_window_seconds,
        "candidate_distance_seconds": candidate_distance_seconds,
        "refinement_window_seconds": refinement_window_seconds,
        "minimum_r_distance_seconds": minimum_r_distance_seconds,
        "threshold_window_seconds": threshold_window_seconds,
        "threshold_scale": threshold_scale,
    }
    for name, value in numeric_parameters.items():
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number.")

    # 1. Band-pass filtering
    low_cutoff = 5.0
    high_cutoff = 15.0

    if high_cutoff >= sampling_rate / 2:
        raise ValueError(
            "Sampling rate is too low for the selected 5-15 Hz band-pass filter."
        )

    sos = butter(
        2,
        [low_cutoff, high_cutoff],
        btype="bandpass",
        fs=sampling_rate,
        output="sos",
    )

    try:
        filtered_signal = sosfiltfilt(sos, signal)
    except ValueError as error:
        raise ValueError(
            "ECG signal is too short for band-pass filtering."
        ) from error

    # 2. Derivative, squaring, and moving-window integration
    derivative = np.diff(filtered_signal, prepend=filtered_signal[0])
    squared_signal = derivative ** 2

    integration_size = max(
        1, int(round(integration_window_seconds * sampling_rate))
    )
    integration_window = np.ones(integration_size, dtype=float) / integration_size

    integrated_signal = np.convolve(
        squared_signal,
        integration_window,
        mode="same",
    )

    # 3. Local robust threshold: median + scale * (1.4826 * MAD)
    threshold_window = max(
        3, int(round(threshold_window_seconds * sampling_rate))
    )
    if threshold_window % 2 == 0:
        threshold_window += 1

    local_median = median_filter(
        integrated_signal,
        size=threshold_window,
        mode="nearest",
    )
    local_mad = median_filter(
        np.abs(integrated_signal - local_median),
        size=threshold_window,
        mode="nearest",
    )

    robust_sigma = 1.4826 * local_mad
    adaptive_threshold = local_median + threshold_scale * robust_sigma

    # 4. Candidate detection followed by local threshold acceptance
    candidate_distance = max(
        1, int(round(candidate_distance_seconds * sampling_rate))
    )
    candidates, _ = find_peaks(
        integrated_signal,
        distance=candidate_distance,
    )

    if candidates.size == 0:
        return np.array([], dtype=int)

    candidates = candidates[
        integrated_signal[candidates] > adaptive_threshold[candidates]
    ]

    if candidates.size == 0:
        return np.array([], dtype=int)

    # 5. Refine each candidate on the selected signal
    refinement_signal = (
        signal if refinement_source == "raw" else filtered_signal
    )
    search_radius = max(
        1, int(round(refinement_window_seconds * sampling_rate))
    )

    detected_peaks = []
    for candidate in candidates:
        start = max(0, int(candidate) - search_radius)
        end = min(signal.size, int(candidate) + search_radius + 1)
        local_segment = refinement_signal[start:end]

        if local_segment.size == 0:
            continue

        if polarity == "positive":
            local_peak = int(np.argmax(local_segment))
        elif polarity == "negative":
            local_peak = int(np.argmin(local_segment))
        else:
            local_peak = int(np.argmax(np.abs(local_segment)))

        detected_peaks.append(start + local_peak)

    if not detected_peaks:
        return np.array([], dtype=int)

    detected_peaks = np.unique(np.asarray(detected_peaks, dtype=int))

    # 6. Resolve detections that violate the minimum R-R separation
    minimum_r_distance = max(
        1, int(round(minimum_r_distance_seconds * sampling_rate))
    )
    final_peaks = []

    for peak in detected_peaks:
        if not final_peaks:
            final_peaks.append(int(peak))
            continue

        previous = final_peaks[-1]
        if peak - previous >= minimum_r_distance:
            final_peaks.append(int(peak))
            continue

        if polarity == "positive":
            replace_peak = (
                refinement_signal[peak] > refinement_signal[previous]
            )
        elif polarity == "negative":
            replace_peak = (
                refinement_signal[peak] < refinement_signal[previous]
            )
        else:
            replace_peak = (
                abs(refinement_signal[peak])
                > abs(refinement_signal[previous])
            )

        if replace_peak:
            final_peaks[-1] = int(peak)

    return np.asarray(final_peaks, dtype=int)



# ============================================================
# 3. HEART RATE CALCULATION
# ============================================================

def calculate_heart_rate(r_peaks, sampling_rate):
    """
    Calculate average heart rate in BPM from detected R-R intervals.
    """
    sampling_rate = _validate_sampling_rate(sampling_rate)
    r_peaks = _validate_peak_indices(r_peaks)

    if len(r_peaks) < 2:
        return 0.0

    rr_intervals_seconds = np.diff(r_peaks) / sampling_rate
    average_rr = float(np.mean(rr_intervals_seconds))

    if average_rr <= 0:
        return 0.0

    return float(60.0 / average_rr)


# ============================================================
# 4. DETECTION PERFORMANCE EVALUATION
# ============================================================

def evaluate_detection(
    detected_peaks,
    reference_peaks,
    sampling_rate,
    tolerance_seconds=0.15,
):
    """
    Evaluate detected peaks against reference annotations using
    chronological one-to-one matching.

    Each detected peak and each reference peak can be matched at most once.

    Returns
    -------
    dict
        true_positives, false_positives, false_negatives,
        precision, sensitivity, and f1_score.
    """
    sampling_rate = _validate_sampling_rate(sampling_rate)

    detected_peaks = _validate_peak_indices(
        detected_peaks, name="Detected peaks"
    )
    reference_peaks = _validate_peak_indices(
        reference_peaks, name="Reference peaks"
    )

    if (
        not np.isscalar(tolerance_seconds)
        or not np.isfinite(tolerance_seconds)
        or tolerance_seconds < 0
    ):
        raise ValueError(
            "Tolerance must be a non-negative finite number."
        )

    tolerance_samples = int(round(tolerance_seconds * sampling_rate))

    detected_index = 0
    reference_index = 0

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    # Two-pointer chronological matching.
    while (
        detected_index < len(detected_peaks)
        and reference_index < len(reference_peaks)
    ):
        difference = (
            detected_peaks[detected_index]
            - reference_peaks[reference_index]
        )

        if abs(difference) <= tolerance_samples:
            true_positives += 1
            detected_index += 1
            reference_index += 1

        elif difference < -tolerance_samples:
            false_positives += 1
            detected_index += 1

        else:
            false_negatives += 1
            reference_index += 1

    # Count all remaining unmatched peaks.
    false_positives += len(detected_peaks) - detected_index
    false_negatives += len(reference_peaks) - reference_index

    precision_denominator = true_positives + false_positives
    sensitivity_denominator = true_positives + false_negatives

    precision = (
        true_positives / precision_denominator
        if precision_denominator
        else 0.0
    )
    sensitivity = (
        true_positives / sensitivity_denominator
        if sensitivity_denominator
        else 0.0
    )

    f1_denominator = precision + sensitivity
    f1_score = (
        2.0 * precision * sensitivity / f1_denominator
        if f1_denominator
        else 0.0
    )

    return {
        "true_positives": int(true_positives),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "f1_score": float(f1_score),
    }
