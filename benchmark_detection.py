"""
Compare baseline and adaptive R-peak detectors on MIT-BIH records.

Run from the Cardio-DSP project root:
    python benchmark_detection.py

The benchmark uses the same valid beat symbols and 50 ms matching
tolerance as the CardioDSP dashboard.
"""

import numpy as np

from core.analysis import load_ecg
from core.detection import (
    detect_r_peaks,
    detect_r_peaks_adaptive,
    evaluate_detection,
)

RECORDS = ("100", "101", "102")
VALID_BEAT_SYMBOLS = {"N", "A", "V", "/", "f"}
TOLERANCE_SECONDS = 0.05


def get_reference_beats(ecg):
    annotations = np.asarray(ecg["annotations"], dtype=int)
    symbols = np.asarray(ecg.get("symbols", []), dtype=str)

    if symbols.size != annotations.size:
        raise ValueError(
            "Annotation symbols are missing or do not match annotation count; "
            "cannot safely identify reference beats."
        )

    beat_mask = np.isin(symbols, list(VALID_BEAT_SYMBOLS))
    reference_beats = annotations[beat_mask]

    if reference_beats.size == 0:
        raise ValueError("No valid reference beats found in this record.")

    return reference_beats


def print_metrics(record_name, detector_name, metrics, detected_count):
    print(
        f"{record_name:<8}"
        f"{detector_name:<12}"
        f"{detected_count:>10}"
        f"{metrics['true_positives']:>10}"
        f"{metrics['false_positives']:>10}"
        f"{metrics['false_negatives']:>10}"
        f"{metrics['precision'] * 100:>11.2f}%"
        f"{metrics['sensitivity'] * 100:>11.2f}%"
        f"{metrics['f1_score'] * 100:>9.2f}%"
    )


def main():
    header = (
        f"{'Record':<8}"
        f"{'Detector':<12}"
        f"{'Detected':>10}"
        f"{'TP':>10}"
        f"{'FP':>10}"
        f"{'FN':>10}"
        f"{'Precision':>12}"
        f"{'Sensitivity':>12}"
        f"{'F1':>10}"
    )

    print("\nCardioDSP — MIT-BIH R-Peak Detector Benchmark")
    print(f"Matching tolerance: {TOLERANCE_SECONDS * 1000:.0f} ms")
    print(f"Reference beat symbols: {', '.join(sorted(VALID_BEAT_SYMBOLS))}")
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    results = []

    for record_name in RECORDS:
        try:
            ecg = load_ecg(record_name)
            signal = np.asarray(ecg["signal"], dtype=float)
            sampling_rate = float(ecg["sampling_rate"])
            reference_beats = get_reference_beats(ecg)

            if signal.ndim != 1:
                raise ValueError(
                    "Expected a one-dimensional ECG signal; "
                    "the selected lead may need to be chosen explicitly."
                )

            baseline_peaks = detect_r_peaks(signal, sampling_rate)
            adaptive_peaks = detect_r_peaks_adaptive(signal, sampling_rate)

            baseline_metrics = evaluate_detection(
                baseline_peaks,
                reference_beats,
                sampling_rate,
                tolerance_seconds=TOLERANCE_SECONDS,
            )
            adaptive_metrics = evaluate_detection(
                adaptive_peaks,
                reference_beats,
                sampling_rate,
                tolerance_seconds=TOLERANCE_SECONDS,
            )

            print_metrics(
                record_name,
                "Baseline",
                baseline_metrics,
                len(baseline_peaks),
            )
            print_metrics(
                record_name,
                "Adaptive",
                adaptive_metrics,
                len(adaptive_peaks),
            )

            results.append(
                {
                    "record": record_name,
                    "baseline": baseline_metrics,
                    "adaptive": adaptive_metrics,
                    "reference_beats": len(reference_beats),
                }
            )

        except Exception as error:
            print(f"\nRecord {record_name}: benchmark failed: {error}")

    print("-" * len(header))

    if not results:
        raise SystemExit(
            "No records were benchmarked successfully. "
            "Check data loading and dependencies."
        )

    # Micro-averaged metrics aggregate TP/FP/FN across all tested records.
    for detector_name in ("baseline", "adaptive"):
        total_tp = sum(
            item[detector_name]["true_positives"] for item in results
        )
        total_fp = sum(
            item[detector_name]["false_positives"] for item in results
        )
        total_fn = sum(
            item[detector_name]["false_negatives"] for item in results
        )

        precision = (
            total_tp / (total_tp + total_fp)
            if total_tp + total_fp else 0.0
        )
        sensitivity = (
            total_tp / (total_tp + total_fn)
            if total_tp + total_fn else 0.0
        )
        f1 = (
            2 * precision * sensitivity / (precision + sensitivity)
            if precision + sensitivity else 0.0
        )

        print(
            f"{detector_name.title():<20}"
            f"TP={total_tp}, FP={total_fp}, FN={total_fn}, "
            f"Precision={precision * 100:.2f}%, "
            f"Sensitivity={sensitivity * 100:.2f}%, "
            f"Micro-F1={f1 * 100:.2f}%"
        )

    print(
        "\nNote: Results apply only to the records tested and the stated "
        "beat-symbol policy and tolerance. They do not establish clinical "
        "performance or generalization to other datasets."
    )


if __name__ == "__main__":
    main()
