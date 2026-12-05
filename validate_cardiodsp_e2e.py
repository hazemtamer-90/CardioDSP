import numpy as np

from core.analysis import load_ecg
from core.noise import add_powerline_noise, add_baseline_wander
from core.filters import (
    remove_powerline_noise,
    remove_baseline_wander,
    process_ecg_pipeline,
)
from core.detection import (
    detect_r_peaks,
    calculate_heart_rate,
    evaluate_detection,
)
from core.hrv import calculate_hrv
from core.evaluation import calculate_snr, calculate_rmse


RECORDS = ("100", "101", "102")
VALID_BEAT_SYMBOLS = {"N", "A", "V", "/", "f"}


def as_signal(value, label):
    if isinstance(value, tuple):
        value = value[0]
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise AssertionError(f"{label}: expected a non-empty 1-D signal.")
    if not np.all(np.isfinite(array)):
        raise AssertionError(f"{label}: output contains NaN or infinity.")
    return array


def check_same_length(reference, candidate, label):
    if len(reference) != len(candidate):
        raise AssertionError(
            f"{label}: sample count changed ({len(reference)} -> {len(candidate)})."
        )


def run_record(record_name):
    print(f"\nRECORD {record_name}")
    print("-" * 76)

    record = load_ecg(record_name)
    signal = as_signal(record["signal"], "loaded ECG")
    fs = float(record["sampling_rate"])
    if not np.isfinite(fs) or fs <= 0:
        raise AssertionError("Invalid sampling rate.")

    annotations = np.asarray(record["annotations"], dtype=int)
    symbols = np.asarray(record.get("symbols", []), dtype=str)
    if symbols.ndim != 1 or symbols.size != annotations.size:
        raise AssertionError("MIT-BIH annotation symbols do not match annotations.")

    beat_mask = np.isin(symbols, list(VALID_BEAT_SYMBOLS))
    beat_annotations = annotations[beat_mask]
    beat_symbols = symbols[beat_mask]
    if beat_annotations.size < 3:
        raise AssertionError("Too few valid beat annotations.")

    # Noise generation and filtering, following app.py experiment settings.
    powerline_noisy = as_signal(
        add_powerline_noise(
            signal, fs, frequency=50, target_snr_db=10
        ),
        "powerline noise",
    )
    baseline_noisy = as_signal(
        add_baseline_wander(
            signal, fs, frequency=0.3, amplitude=0.2
        ),
        "baseline wander",
    )
    check_same_length(signal, powerline_noisy, "powerline noise")
    check_same_length(signal, baseline_noisy, "baseline wander")

    powerline_filtered = as_signal(
        remove_powerline_noise(powerline_noisy, fs, frequency=50),
        "notch-filter output",
    )
    baseline_filtered = as_signal(
        remove_baseline_wander(baseline_noisy, fs, cutoff=0.5),
        "high-pass output",
    )
    pipeline = process_ecg_pipeline(signal, fs)
    for key in ("original", "baseline_filtered", "final_filtered"):
        pipeline[key] = as_signal(pipeline[key], f"pipeline {key}")
        check_same_length(signal, pipeline[key], f"pipeline {key}")

    # SNR/RMSE checks against clean signal and stage-matched clean references.
    clean_notch = remove_powerline_noise(signal, fs, frequency=50)
    clean_highpass = remove_baseline_wander(signal, fs, cutoff=0.5)
    powerline_snr_before = float(calculate_snr(signal, powerline_noisy))
    powerline_snr_after = float(calculate_snr(clean_notch, powerline_filtered))
    baseline_snr_before = float(calculate_snr(signal, baseline_noisy))
    baseline_snr_after = float(calculate_snr(clean_highpass, baseline_filtered))
    powerline_rmse_before = float(calculate_rmse(signal, powerline_noisy))
    powerline_rmse_after = float(calculate_rmse(clean_notch, powerline_filtered))
    baseline_rmse_before = float(calculate_rmse(signal, baseline_noisy))
    baseline_rmse_after = float(calculate_rmse(clean_highpass, baseline_filtered))

    numeric_metrics = [
        powerline_snr_before, powerline_snr_after,
        baseline_snr_before, baseline_snr_after,
        powerline_rmse_before, powerline_rmse_after,
        baseline_rmse_before, baseline_rmse_after,
    ]
    if not np.all(np.isfinite(numeric_metrics)):
        raise AssertionError("SNR/RMSE calculation returned non-finite values.")

    # Detection and annotation evaluation.
    detected = np.asarray(detect_r_peaks(signal, fs), dtype=int)
    if detected.ndim != 1 or detected.size < 3:
        raise AssertionError("R-peak detector returned too few peaks.")
    if not np.all(np.diff(detected) > 0):
        raise AssertionError("Detected R-peaks are not strictly increasing.")

    heart_rate = float(calculate_heart_rate(detected, fs))
    if not np.isfinite(heart_rate) or heart_rate <= 0:
        raise AssertionError("Heart-rate calculation returned an invalid value.")

    detection_metrics = evaluate_detection(
        detected,
        beat_annotations,
        fs,
        tolerance_seconds=0.05,
    )

    # Reference-annotation HRV, matching the current app's design.
    hrv = calculate_hrv(
        beat_annotations,
        fs,
        beat_symbols=beat_symbols,
    )
    required_hrv = (
        "mean_nn_ms", "sdnn_ms", "rmssd_ms",
        "pnn50_percent", "average_heart_rate",
    )
    for key in required_hrv:
        value = float(hrv[key])
        if not np.isfinite(value):
            raise AssertionError(f"HRV metric {key} is not finite.")

    print(f"Samples / fs:              {len(signal):,} / {fs:g} Hz")
    print(f"Valid beat annotations:    {len(beat_annotations):,}")
    print(f"Detected R-peaks:          {len(detected):,}")
    print(
        "Detection P / S / F1:      "
        f"{detection_metrics['precision'] * 100:.3f}% / "
        f"{detection_metrics['sensitivity'] * 100:.3f}% / "
        f"{detection_metrics['f1_score'] * 100:.3f}%"
    )
    print(f"Average detected HR:       {heart_rate:.2f} BPM")
    print(
        "Powerline SNR before/after: "
        f"{powerline_snr_before:.2f} / {powerline_snr_after:.2f} dB"
    )
    print(
        "Baseline SNR before/after:  "
        f"{baseline_snr_before:.2f} / {baseline_snr_after:.2f} dB"
    )
    print(
        "Powerline RMSE before/after:"
        f" {powerline_rmse_before:.6f} / {powerline_rmse_after:.6f}"
    )
    print(
        "Baseline RMSE before/after: "
        f"{baseline_rmse_before:.6f} / {baseline_rmse_after:.6f}"
    )
    print(
        "HRV Mean NN / SDNN / RMSSD: "
        f"{hrv['mean_nn_ms']:.2f} / {hrv['sdnn_ms']:.2f} / "
        f"{hrv['rmssd_ms']:.2f} ms"
    )
    print(
        "HRV pNN50 / Average HR:    "
        f"{hrv['pnn50_percent']:.2f}% / "
        f"{hrv['average_heart_rate']:.2f} BPM"
    )
    print(
        "Pipeline stages:          "
        f"{len(pipeline['original']):,} -> "
        f"{len(pipeline['baseline_filtered']):,} -> "
        f"{len(pipeline['final_filtered']):,} samples"
    )

    return {
        "record": record_name,
        "samples": len(signal),
        "detected": len(detected),
        "reference": len(beat_annotations),
        "precision": float(detection_metrics["precision"]),
        "sensitivity": float(detection_metrics["sensitivity"]),
        "f1": float(detection_metrics["f1_score"]),
        "heart_rate": heart_rate,
        "hrv_valid_nn": int(hrv["valid_nn_count"]),
    }


def main():
    print("CardioDSP | End-to-End Core Integration Validation")
    print("Records: 100, 101, 102")
    print("Checks: data loading, noise, filters, DSP pipeline,")
    print("        SNR/RMSE, R-peak detection, evaluation, and HRV")
    print("=" * 76)

    results = []
    failures = []

    for record_name in RECORDS:
        try:
            results.append(run_record(record_name))
            print("STATUS: PASS")
        except Exception as error:
            failures.append((record_name, type(error).__name__, str(error)))
            print(f"STATUS: FAIL — {type(error).__name__}: {error}")

    print("\n" + "=" * 76)
    print(f"RECORDS PASSED: {len(results)}/{len(RECORDS)}")
    print(f"RECORDS FAILED: {len(failures)}/{len(RECORDS)}")

    if failures:
        print("\nFAILURE DETAILS")
        for record_name, error_type, message in failures:
            print(f"- Record {record_name}: {error_type}: {message}")
        raise SystemExit(1)

    print("\nEND-TO-END CORE INTEGRATION: PASS")
    print(
        "Note: this validates the computational core and data flow. "
        "It does not automate Streamlit browser interaction or establish "
        "clinical validity."
    )


if __name__ == "__main__":
    main()
