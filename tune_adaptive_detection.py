"""
Parameter sweep for the experimental adaptive R-peak detector.

Run from the Cardio-DSP project root:
    python tune_adaptive_detection.py

This script evaluates parameter combinations on MIT-BIH records 100, 101,
and 102 using the same reference-beat policy and 50 ms tolerance as the
current CardioDSP benchmark. It reports results; it does not modify
core/detection.py or select a new production default automatically.
"""

import numpy as np

from core.analysis import load_ecg
from core.detection import detect_r_peaks_adaptive, evaluate_detection

RECORDS = ("100", "101", "102")
VALID_BEAT_SYMBOLS = {"N", "A", "V", "/", "f"}
TOLERANCE_SECONDS = 0.05

# Small, controlled search grid. Expand only if the results justify it.
THRESHOLD_SCALES = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
THRESHOLD_WINDOWS = (1.0, 2.0, 3.0, 4.0)


def get_reference_beats(ecg):
    annotations = np.asarray(ecg["annotations"], dtype=int)
    symbols = np.asarray(ecg.get("symbols", []), dtype=str)

    if symbols.size != annotations.size:
        raise ValueError(
            "Annotation symbols are missing or do not match annotation count."
        )

    mask = np.isin(symbols, list(VALID_BEAT_SYMBOLS))
    reference = annotations[mask]

    if reference.size == 0:
        raise ValueError("No valid reference beats found.")

    return reference


def calculate_micro_metrics(record_results):
    tp = sum(item["tp"] for item in record_results)
    fp = sum(item["fp"] for item in record_results)
    fn = sum(item["fn"] for item in record_results)

    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "sensitivity": sensitivity,
        "f1": f1,
    }


def main():
    print("Loading MIT-BIH records...")
    records = {}

    for name in RECORDS:
        ecg = load_ecg(name)
        signal = np.asarray(ecg["signal"], dtype=float)

        if signal.ndim != 1:
            raise ValueError(
                f"Record {name} is not one-dimensional; select a lead explicitly."
            )

        records[name] = {
            "signal": signal,
            "fs": float(ecg["sampling_rate"]),
            "reference": get_reference_beats(ecg),
        }

    results = []

    total_combinations = len(THRESHOLD_SCALES) * len(THRESHOLD_WINDOWS)
    combination_number = 0

    for window_seconds in THRESHOLD_WINDOWS:
        for scale in THRESHOLD_SCALES:
            combination_number += 1
            per_record = []

            for record_name, record in records.items():
                detected = detect_r_peaks_adaptive(
                    record["signal"],
                    record["fs"],
                    threshold_window_seconds=window_seconds,
                    threshold_scale=scale,
                )

                metrics = evaluate_detection(
                    detected,
                    record["reference"],
                    record["fs"],
                    tolerance_seconds=TOLERANCE_SECONDS,
                )

                per_record.append({
                    "record": record_name,
                    "tp": metrics["true_positives"],
                    "fp": metrics["false_positives"],
                    "fn": metrics["false_negatives"],
                    "precision": metrics["precision"],
                    "sensitivity": metrics["sensitivity"],
                    "f1": metrics["f1_score"],
                })

            aggregate = calculate_micro_metrics(per_record)
            results.append({
                "window": window_seconds,
                "scale": scale,
                "aggregate": aggregate,
                "records": per_record,
            })

            print(
                f"[{combination_number:02d}/{total_combinations}] "
                f"window={window_seconds:.1f}s, scale={scale:.1f} | "
                f"FP={aggregate['fp']}, FN={aggregate['fn']}, "
                f"Micro-F1={aggregate['f1'] * 100:.3f}%"
            )

    results.sort(
        key=lambda item: (
            item["aggregate"]["f1"],
            -item["aggregate"]["fp"],
            -item["aggregate"]["fn"],
        ),
        reverse=True,
    )

    print("\nTop 10 parameter combinations:")
    print(
        f"{'Rank':<6}{'Window(s)':<12}{'Scale':<9}"
        f"{'TP':<9}{'FP':<9}{'FN':<9}{'Precision':<13}"
        f"{'Sensitivity':<14}{'Micro-F1':<10}"
    )

    for rank, item in enumerate(results[:10], start=1):
        m = item["aggregate"]
        print(
            f"{rank:<6}{item['window']:<12.1f}{item['scale']:<9.1f}"
            f"{m['tp']:<9}{m['fp']:<9}{m['fn']:<9}"
            f"{m['precision'] * 100:<13.3f}"
            f"{m['sensitivity'] * 100:<14.3f}"
            f"{m['f1'] * 100:<10.3f}"
        )

    best = results[0]
    print("\nBest combination details:")
    print(
        f"threshold_window_seconds={best['window']}, "
        f"threshold_scale={best['scale']}"
    )

    for item in best["records"]:
        print(
            f"Record {item['record']}: "
            f"TP={item['tp']}, FP={item['fp']}, FN={item['fn']}, "
            f"F1={item['f1'] * 100:.3f}%"
        )

    print(
        "\nImportant: choosing parameters on these same three records is "
        "exploratory tuning, not independent validation. Keep the baseline "
        "as the reference implementation until a separate validation set "
        "confirms a repeatable improvement."
    )


if __name__ == "__main__":
    main()
