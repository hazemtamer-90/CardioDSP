import numpy as np

from core.analysis import load_ecg
from core.detection import detect_r_peaks
from core.hrv import calculate_hrv, _remove_outlier_intervals


VALID_BEAT_SYMBOLS = {"N", "A", "V", "/", "f"}
NORMAL_SYMBOLS = {"N"}
RECORDS = ("100", "101", "102")
TOLERANCE_SECONDS = 0.050


def one_to_one_match(detected, reference, tolerance_samples):
    """Chronological one-to-one matching; returns reference->detected map."""
    detected = np.asarray(detected, dtype=int)
    reference = np.asarray(reference, dtype=int)
    matches = {}
    i = j = 0

    while i < detected.size and j < reference.size:
        delta = int(detected[i]) - int(reference[j])
        if abs(delta) <= tolerance_samples:
            matches[int(reference[j])] = int(detected[i])
            i += 1
            j += 1
        elif detected[i] < reference[j] - tolerance_samples:
            i += 1
        else:
            j += 1

    return matches


def calculate_metrics(intervals_seconds, original_indices):
    """Calculate HRV with the same artifact-screening settings as core.hrv."""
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
        raise ValueError("Fewer than two valid NN intervals remain.")

    nn_ms = nn * 1000.0
    successive = np.diff(nn_ms)[np.diff(nn_indices) == 1]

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


def build_same_pair_comparison(
    detected, beat_annotations, beat_symbols, fs
):
    """
    Build reference and detected interval series from exactly the same
    adjacent N-N annotation pairs for which both beats were detected.
    """
    tolerance_samples = int(round(TOLERANCE_SECONDS * fs))
    matches = one_to_one_match(
        detected, beat_annotations, tolerance_samples
    )

    reference_intervals = []
    detected_intervals = []
    original_pair_indices = []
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

        left_det = matches[left_ref]
        right_det = matches[right_ref]

        reference_intervals.append(
            (right_ref - left_ref) / float(fs)
        )
        detected_intervals.append(
            (right_det - left_det) / float(fs)
        )
        original_pair_indices.append(index)
        matched_pairs += 1

    if len(reference_intervals) < 2:
        raise ValueError("Too few matched adjacent N-N pairs for comparison.")

    ref_metrics = calculate_metrics(
        reference_intervals, original_pair_indices
    )
    det_metrics = calculate_metrics(
        detected_intervals, original_pair_indices
    )

    normal_mask = beat_symbols == "N"
    normal_annotations = beat_annotations[normal_mask]
    matched_normal_count = sum(
        int(position) in matches for position in normal_annotations
    )

    return {
        "matches": matches,
        "eligible_pairs": eligible_pairs,
        "matched_pairs": matched_pairs,
        "normal_beat_count": int(normal_annotations.size),
        "matched_normal_beats": int(matched_normal_count),
        "normal_beat_recall_percent": (
            100.0 * matched_normal_count / normal_annotations.size
            if normal_annotations.size else float("nan")
        ),
        "reference_same_subset": ref_metrics,
        "detected_same_subset": det_metrics,
    }


def print_metrics(title, metrics):
    print(f"\n{title}")
    print(f"  Mean NN:            {metrics['mean_nn_ms']:.2f} ms")
    print(f"  SDNN:               {metrics['sdnn_ms']:.2f} ms")
    print(f"  RMSSD:              {metrics['rmssd_ms']:.2f} ms")
    print(f"  pNN50:              {metrics['pnn50_percent']:.2f}%")
    print(f"  Average HR:         {metrics['average_heart_rate']:.2f} BPM")
    print(f"  Candidate NN:       {metrics['candidate_nn_count']}")
    print(f"  Valid NN:           {metrics['valid_nn_count']}")
    print(f"  Removed intervals:  {metrics['removed_interval_count']}")
    print(f"  Successive pairs:   {metrics['successive_pair_count']}")


def main():
    print("CardioDSP | Fair HRV comparison on identical matched N-N pairs")
    print(f"R-peak matching tolerance: {TOLERANCE_SECONDS * 1000:.0f} ms")
    print("=" * 82)

    for record_name in RECORDS:
        print(f"\nRECORD {record_name}")
        print("-" * 82)

        try:
            record = load_ecg(record_name)
            signal = np.asarray(record["signal"], dtype=float)
            fs = float(record["sampling_rate"])
            annotations = np.asarray(record["annotations"], dtype=int)
            symbols = np.asarray(record.get("symbols", []), dtype=str)

            if symbols.ndim != 1 or symbols.size != annotations.size:
                raise ValueError("Annotation symbols do not match annotations.")

            beat_mask = np.isin(symbols, list(VALID_BEAT_SYMBOLS))
            beat_annotations = annotations[beat_mask]
            beat_symbols = symbols[beat_mask]

            detected = np.asarray(detect_r_peaks(signal, fs), dtype=int)

            reference_full = calculate_hrv(
                beat_annotations, fs, beat_symbols=beat_symbols
            )
            comparison = build_same_pair_comparison(
                detected, beat_annotations, beat_symbols, fs
            )

            print(f"Reference beat annotations: {len(beat_annotations):,}")
            print(f"Detected R-peaks:           {len(detected):,}")
            print(
                f"Normal reference beats matched: "
                f"{comparison['matched_normal_beats']}/"
                f"{comparison['normal_beat_count']} "
                f"({comparison['normal_beat_recall_percent']:.2f}%)"
            )
            print(
                f"Adjacent N-N pairs retained: "
                f"{comparison['matched_pairs']}/"
                f"{comparison['eligible_pairs']} "
                f"({100.0 * comparison['matched_pairs'] / comparison['eligible_pairs']:.2f}%)"
            )

            print_metrics("FULL REFERENCE-ANNOTATION HRV", reference_full)
            print_metrics(
                "REFERENCE HRV ON MATCHED SUBSET",
                comparison["reference_same_subset"],
            )
            print_metrics(
                "DETECTED HRV ON THE EXACT SAME SUBSET",
                comparison["detected_same_subset"],
            )

            print("\nDIFFERENCE ON IDENTICAL PAIRS (Detected - Reference)")
            ref = comparison["reference_same_subset"]
            det = comparison["detected_same_subset"]
            for key, label, unit in (
                ("mean_nn_ms", "Mean NN", "ms"),
                ("sdnn_ms", "SDNN", "ms"),
                ("rmssd_ms", "RMSSD", "ms"),
                ("pnn50_percent", "pNN50", "percentage points"),
                ("average_heart_rate", "Average HR", "BPM"),
            ):
                print(f"  {label:14s}: {det[key] - ref[key]:+.3f} {unit}")

        except Exception as error:
            print(f"FAILED: {type(error).__name__}: {error}")

    print("\n" + "=" * 82)
    print(
        "This comparison isolates timing differences on the exact same "
        "successfully matched adjacent N-N pairs. Missed normal beats and "
        "unmatched N-N pairs are reported separately as coverage limitations. "
        "It is not clinical validation."
    )


if __name__ == "__main__":
    main()
