import numpy as np

from core.analysis import load_ecg
from core.detection import detect_r_peaks
from core.hrv import calculate_hrv, _remove_outlier_intervals


VALID_BEAT_SYMBOLS = {"N", "A", "V", "/", "f"}
NORMAL_SYMBOLS = {"N"}
RECORDS = ("100", "101", "102")
MATCH_TOLERANCE_SECONDS = 0.050


def one_to_one_match(detected, reference, tolerance_samples):
    """
    Greedy chronological one-to-one matching.
    Returns a dict: reference sample index -> matched detected sample index.
    """
    detected = np.asarray(detected, dtype=int)
    reference = np.asarray(reference, dtype=int)

    matches = {}
    i = 0
    j = 0

    while i < detected.size and j < reference.size:
        difference = int(detected[i]) - int(reference[j])

        if abs(difference) <= tolerance_samples:
            matches[int(reference[j])] = int(detected[i])
            i += 1
            j += 1
        elif detected[i] < reference[j] - tolerance_samples:
            i += 1
        else:
            j += 1

    return matches


def metrics_from_nn_intervals(intervals_seconds, original_indices):
    """
    Apply the same physiological/local-median screening and time-domain
    calculations used by core.hrv, while retaining original RR indices.
    """
    intervals_seconds = np.asarray(intervals_seconds, dtype=float)
    original_indices = np.asarray(original_indices, dtype=int)

    nn, nn_indices, removed = _remove_outlier_intervals(
        intervals_seconds,
        original_indices,
        min_interval_seconds=0.30,
        max_interval_seconds=2.00,
        median_deviation_fraction=0.20,
    )

    if nn.size < 2:
        raise ValueError(
            "Fewer than two valid matched NN intervals remain after screening."
        )

    nn_ms = nn * 1000.0
    consecutive = np.diff(nn_indices) == 1
    successive = np.diff(nn_ms)[consecutive]

    if successive.size:
        rmssd = float(np.sqrt(np.mean(successive ** 2)))
        pnn50 = float(100.0 * np.mean(np.abs(successive) > 50.0))
    else:
        rmssd = float("nan")
        pnn50 = float("nan")

    return {
        "mean_nn_ms": float(np.mean(nn_ms)),
        "sdnn_ms": float(np.std(nn_ms, ddof=1)),
        "rmssd_ms": rmssd,
        "pnn50_percent": pnn50,
        "average_heart_rate": float(60.0 / np.mean(nn)),
        "candidate_nn_count": int(intervals_seconds.size),
        "valid_nn_count": int(nn.size),
        "removed_interval_count": int(removed),
        "successive_pair_count": int(successive.size),
    }


def matched_detected_normal_nn(
    detected_peaks,
    beat_annotations,
    beat_symbols,
    sampling_rate,
    tolerance_seconds=MATCH_TOLERANCE_SECONDS,
):
    """
    Construct detected NN intervals corresponding only to adjacent N-N
    reference annotation pairs, and only when both reference beats have
    matched detected peaks within the tolerance.

    This isolates detector timing/omission errors from non-normal beat
    classification. The output interval indices retain their positions in
    the original filtered beat-annotation RR sequence.
    """
    matches = one_to_one_match(
        detected_peaks,
        beat_annotations,
        tolerance_samples=int(round(tolerance_seconds * sampling_rate)),
    )

    intervals = []
    interval_indices = []
    eligible_pairs = 0
    matched_pairs = 0

    for index in range(len(beat_annotations) - 1):
        if (
            beat_symbols[index] not in NORMAL_SYMBOLS
            or beat_symbols[index + 1] not in NORMAL_SYMBOLS
        ):
            continue

        eligible_pairs += 1
        left_ref = int(beat_annotations[index])
        right_ref = int(beat_annotations[index + 1])

        if left_ref not in matches or right_ref not in matches:
            continue

        left_detected = matches[left_ref]
        right_detected = matches[right_ref]
        interval = (right_detected - left_detected) / float(sampling_rate)

        intervals.append(interval)
        interval_indices.append(index)
        matched_pairs += 1

    if not intervals:
        raise ValueError("No adjacent normal reference pairs were detected.")

    metrics = metrics_from_nn_intervals(intervals, interval_indices)
    metrics["eligible_reference_nn_pairs"] = int(eligible_pairs)
    metrics["matched_detected_nn_pairs"] = int(matched_pairs)
    metrics["matched_reference_beats"] = int(len(matches))
    metrics["unmatched_reference_beats"] = int(
        len(beat_annotations) - len(matches)
    )
    return metrics


def print_metrics(title, result):
    print(f"\n{title}")
    print(f"  Mean NN:             {result['mean_nn_ms']:.2f} ms")
    print(f"  SDNN:                {result['sdnn_ms']:.2f} ms")
    print(f"  RMSSD:               {result['rmssd_ms']:.2f} ms")
    print(f"  pNN50:               {result['pnn50_percent']:.2f}%")
    print(f"  Average HR:          {result['average_heart_rate']:.2f} BPM")
    print(f"  Candidate NN:        {result.get('candidate_nn_count', 'N/A')}")
    print(f"  Valid NN:            {result.get('valid_nn_count', 'N/A')}")
    print(f"  Removed intervals:   {result.get('removed_interval_count', 'N/A')}")
    print(f"  Successive pairs:    {result.get('successive_pair_count', 'N/A')}")


def print_metric_differences(reference, detected, title):
    print(f"\n{title} (Detected - Reference)")
    for key, label, unit in (
        ("mean_nn_ms", "Mean NN", "ms"),
        ("sdnn_ms", "SDNN", "ms"),
        ("rmssd_ms", "RMSSD", "ms"),
        ("pnn50_percent", "pNN50", "percentage points"),
        ("average_heart_rate", "Average HR", "BPM"),
    ):
        ref_value = reference[key]
        det_value = detected[key]
        difference = det_value - ref_value
        relative = (
            100.0 * difference / abs(ref_value)
            if ref_value != 0 and np.isfinite(ref_value)
            else float("nan")
        )
        print(
            f"  {label:16s}: {difference:+.2f} {unit} "
            f"({relative:+.2f}% relative)"
        )


def main():
    print("CardioDSP | HRV: Detected R-peaks vs MIT-BIH reference")
    print(f"Matching tolerance: {MATCH_TOLERANCE_SECONDS * 1000:.0f} ms")
    print("Reference HRV: adjacent N-N annotation intervals.")
    print("Detected comparison: matched detected peaks for those same N-N pairs.")
    print("Raw detector RR is also reported, but is not a like-for-like NN comparison.")
    print("=" * 88)

    for record_name in RECORDS:
        print(f"\n\nRECORD {record_name}")
        print("-" * 88)

        try:
            record = load_ecg(record_name)
            signal = np.asarray(record["signal"], dtype=float)
            fs = float(record["sampling_rate"])
            annotations = np.asarray(record["annotations"], dtype=int)
            symbols = np.asarray(record.get("symbols", []), dtype=str)

            if symbols.ndim != 1 or symbols.size != annotations.size:
                raise ValueError(
                    "Annotation symbols are missing or do not match annotation positions."
                )

            beat_mask = np.isin(symbols, list(VALID_BEAT_SYMBOLS))
            beat_annotations = annotations[beat_mask]
            beat_symbols = symbols[beat_mask]

            reference_hrv = calculate_hrv(
                beat_annotations,
                fs,
                beat_symbols=beat_symbols,
            )

            detected_peaks = np.asarray(
                detect_r_peaks(signal, fs),
                dtype=int,
            )

            # Operational result: all detected RR intervals are treated as
            # intervals because the detector does not classify beat types.
            raw_detected_hrv = calculate_hrv(detected_peaks, fs)

            # Fairer comparison: only detected peaks matched to the same
            # adjacent normal annotation pairs used by reference HRV.
            matched_hrv = matched_detected_normal_nn(
                detected_peaks,
                beat_annotations,
                beat_symbols,
                fs,
            )

            print(f"Sampling rate: {fs:g} Hz")
            print(f"Reference beat annotations: {len(beat_annotations):,}")
            print(f"Detected R-peaks:           {len(detected_peaks):,}")
            print(
                f"Reference normal beats:     "
                f"{reference_hrv['normal_beat_count']:,}"
            )
            print(
                f"Matched reference beats:    "
                f"{matched_hrv['matched_reference_beats']:,}"
            )
            print(
                f"Unmatched reference beats:  "
                f"{matched_hrv['unmatched_reference_beats']:,}"
            )
            print(
                f"Eligible adjacent N-N pairs:"
                f" {matched_hrv['eligible_reference_nn_pairs']:,}"
            )
            print(
                f"Matched detected N-N pairs:"
                f" {matched_hrv['matched_detected_nn_pairs']:,}"
            )

            print_metrics("REFERENCE ANNOTATION HRV", reference_hrv)
            print_metrics("MATCHED DETECTED N-N HRV", matched_hrv)
            print_metric_differences(
                reference_hrv,
                matched_hrv,
                "MATCHED N-N HRV DIFFERENCE",
            )

            print_metrics("RAW DETECTOR RR (NOT LIKE-FOR-LIKE)", raw_detected_hrv)

        except Exception as error:
            print(f"FAILED: {type(error).__name__}: {error}")

    print("\n" + "=" * 88)
    print("Interpretation notes:")
    print(
        "- The matched N-N comparison uses only adjacent normal annotation "
        "pairs for which both beats were detected within 50 ms."
    )
    print(
        "- It therefore evaluates timing error on successfully detected normal "
        "beats, but does not fully penalize missed pairs in the HRV values; "
        "inspect the matched/unmatched counts alongside the metrics."
    )
    print(
        "- Raw detector RR includes unclassified detections and may include "
        "false positives/ectopic beats, so it is not directly comparable to "
        "reference NN metrics."
    )
    print(
        "- Results are record-level research measurements, not clinical "
        "validation or diagnosis."
    )


if __name__ == "__main__":
    main()
