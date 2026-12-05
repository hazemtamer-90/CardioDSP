import numpy as np


# MIT-BIH annotation symbols treated as normal for this HRV analysis.
DEFAULT_NORMAL_SYMBOLS = {"N"}


def _validate_inputs(r_peaks, sampling_rate):
    """Validate R-peak sample positions without changing their order."""
    peaks = np.asarray(r_peaks, dtype=float)

    if peaks.ndim != 1:
        raise ValueError("R-peaks must be a one-dimensional array.")
    if peaks.size < 3:
        raise ValueError("At least 3 R-peaks are required to calculate HRV.")
    if not np.all(np.isfinite(peaks)):
        raise ValueError("R-peaks contain non-finite values.")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be a positive finite number.")
    if np.any(peaks != np.floor(peaks)):
        raise ValueError("R-peak positions must be integer sample indices.")
    if np.any(np.diff(peaks) <= 0):
        raise ValueError(
            "R-peak positions must be unique and strictly increasing."
        )

    return peaks.astype(int)


def _remove_outlier_intervals(
    intervals,
    interval_indices,
    min_interval_seconds=0.30,
    max_interval_seconds=2.00,
    median_deviation_fraction=0.20,
):
    """
    Screen implausible intervals and intervals far from a local median.

    The returned indices refer to the original RR interval sequence. Keeping
    these indices allows RMSSD/pNN50 to avoid comparing intervals separated
    by a rejected interval or an excluded beat.
    """
    intervals = np.asarray(intervals, dtype=float)
    interval_indices = np.asarray(interval_indices, dtype=int)

    if intervals.ndim != 1 or interval_indices.ndim != 1:
        raise ValueError("Intervals and their indices must be one-dimensional.")
    if intervals.size != interval_indices.size:
        raise ValueError("Intervals and their indices must have equal lengths.")
    if not np.all(np.isfinite(intervals)):
        raise ValueError("Intervals must contain only finite values.")
    if np.any(interval_indices < 0):
        raise ValueError("Interval indices must be non-negative.")
    if interval_indices.size > 1 and np.any(np.diff(interval_indices) <= 0):
        raise ValueError("Interval indices must be strictly increasing.")
    if (
        not np.isfinite(min_interval_seconds)
        or not np.isfinite(max_interval_seconds)
        or min_interval_seconds <= 0
        or max_interval_seconds <= min_interval_seconds
    ):
        raise ValueError("Invalid physiological interval limits.")
    if (
        not np.isfinite(median_deviation_fraction)
        or not 0 <= median_deviation_fraction <= 1
    ):
        raise ValueError("Median deviation fraction must be between 0 and 1.")

    physiological_mask = (
        (intervals >= min_interval_seconds)
        & (intervals <= max_interval_seconds)
    )
    candidates = intervals[physiological_mask]
    candidate_indices = interval_indices[physiological_mask]

    if candidates.size == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=int),
            int(intervals.size),
        )

    # With fewer than three candidates, a local-median decision is unstable.
    if candidates.size < 3:
        return (
            candidates,
            candidate_indices,
            int(intervals.size - candidates.size),
        )

    keep_mask = np.zeros(candidates.size, dtype=bool)
    radius = 2

    for index, value in enumerate(candidates):
        start = max(0, index - radius)
        end = min(candidates.size, index + radius + 1)
        local_median = float(np.median(candidates[start:end]))

        if local_median <= 0:
            continue

        relative_deviation = abs(value - local_median) / local_median
        keep_mask[index] = relative_deviation <= median_deviation_fraction

    cleaned = candidates[keep_mask]
    cleaned_indices = candidate_indices[keep_mask]
    removed_count = int(intervals.size - cleaned.size)

    return cleaned, cleaned_indices, removed_count


def calculate_hrv(
    r_peaks,
    sampling_rate,
    beat_symbols=None,
    normal_symbols=None,
    min_interval_seconds=0.30,
    max_interval_seconds=2.00,
    median_deviation_fraction=0.20,
):
    """
    Calculate time-domain HRV metrics from ECG R-peak sample positions.

    If beat_symbols are supplied, an RR interval is considered NN only when
    both endpoint beats belong to normal_symbols (default: {"N"}).

    RMSSD and pNN50 compare only retained NN intervals that were adjacent in
    the original RR sequence. This prevents differences across omitted beats
    or rejected intervals from being treated as successive NN differences.
    """
    peaks = _validate_inputs(r_peaks, sampling_rate)

    if not np.isfinite(min_interval_seconds) or min_interval_seconds <= 0:
        raise ValueError("Minimum interval must be positive and finite.")
    if (
        not np.isfinite(max_interval_seconds)
        or max_interval_seconds <= min_interval_seconds
    ):
        raise ValueError(
            "Maximum interval must be finite and exceed minimum interval."
        )
    if (
        not np.isfinite(median_deviation_fraction)
        or not 0 <= median_deviation_fraction <= 1
    ):
        raise ValueError(
            "Median deviation fraction must be between 0 and 1."
        )

    raw_rr_seconds = np.diff(peaks) / float(sampling_rate)
    rr_indices = np.arange(raw_rr_seconds.size)

    if beat_symbols is None:
        candidate_nn_seconds = raw_rr_seconds.copy()
        candidate_indices = rr_indices.copy()
        normal_beat_count = int(peaks.size)
        symbol_filter_used = False
    else:
        symbols = np.asarray(beat_symbols, dtype=str)
        if symbols.ndim != 1 or symbols.size != peaks.size:
            raise ValueError(
                "beat_symbols must contain exactly one symbol per R-peak."
            )

        accepted_symbols = (
            set(normal_symbols)
            if normal_symbols is not None
            else DEFAULT_NORMAL_SYMBOLS
        )
        if not accepted_symbols:
            raise ValueError("normal_symbols cannot be empty.")

        adjacent_normal = np.array(
            [
                symbols[index] in accepted_symbols
                and symbols[index + 1] in accepted_symbols
                for index in range(symbols.size - 1)
            ],
            dtype=bool,
        )
        candidate_nn_seconds = raw_rr_seconds[adjacent_normal]
        candidate_indices = rr_indices[adjacent_normal]
        normal_beat_count = int(
            np.count_nonzero(np.isin(symbols, list(accepted_symbols)))
        )
        symbol_filter_used = True

    nn_seconds, nn_indices, removed_count = _remove_outlier_intervals(
        candidate_nn_seconds,
        candidate_indices,
        min_interval_seconds=min_interval_seconds,
        max_interval_seconds=max_interval_seconds,
        median_deviation_fraction=median_deviation_fraction,
    )

    if nn_seconds.size < 2:
        raise ValueError(
            "Not enough valid NN intervals remain. Check the annotations "
            "and artifact-screening settings."
        )

    nn_ms = nn_seconds * 1000.0
    mean_nn_ms = float(np.mean(nn_ms))
    sdnn_ms = float(np.std(nn_ms, ddof=1))

    consecutive_mask = np.diff(nn_indices) == 1
    successive_differences_ms = np.diff(nn_ms)[consecutive_mask]

    if successive_differences_ms.size > 0:
        rmssd_ms = float(
            np.sqrt(np.mean(successive_differences_ms ** 2))
        )
        pnn50_percent = float(
            100.0
            * np.count_nonzero(np.abs(successive_differences_ms) > 50.0)
            / successive_differences_ms.size
        )
    else:
        rmssd_ms = float("nan")
        pnn50_percent = float("nan")

    average_heart_rate = float(60.0 / np.mean(nn_seconds))

    return {
        "rr_intervals": raw_rr_seconds,
        "candidate_nn_intervals": candidate_nn_seconds,
        "nn_intervals": nn_seconds,
        "nn_intervals_ms": nn_ms,
        "nn_interval_indices": nn_indices,
        "successive_differences_ms": successive_differences_ms,
        "mean_rr_ms": mean_nn_ms,
        "mean_nn_ms": mean_nn_ms,
        "sdnn_ms": sdnn_ms,
        "rmssd_ms": rmssd_ms,
        "pnn50_percent": pnn50_percent,
        "average_heart_rate": average_heart_rate,
        "normal_beat_count": normal_beat_count,
        "candidate_nn_count": int(candidate_nn_seconds.size),
        "valid_nn_count": int(nn_seconds.size),
        "removed_interval_count": removed_count,
        "successive_pair_count": int(successive_differences_ms.size),
        "symbol_filter_used": symbol_filter_used,
    }
