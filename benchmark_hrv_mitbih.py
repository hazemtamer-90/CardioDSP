import numpy as np

from core.analysis import load_ecg
from core.hrv import calculate_hrv


VALID_BEAT_SYMBOLS = {"N", "A", "V", "/", "f"}
RECORDS = ("100", "101", "102")


def main():
    print("CardioDSP | MIT-BIH reference-annotation HRV validation")
    print("HRV uses intervals between adjacent normal (N) beats.")
    print("This is reference-annotation analysis, not detected-peak HRV.")
    print("=" * 76)

    for record_name in RECORDS:
        print(f"\nRecord {record_name}")

        try:
            record = load_ecg(record_name)
            fs = float(record["sampling_rate"])
            annotations = np.asarray(record["annotations"], dtype=int)
            symbols = np.asarray(record.get("symbols", []), dtype=str)

            if symbols.ndim != 1 or symbols.size != annotations.size:
                raise ValueError(
                    "Annotation symbols are missing or do not match "
                    "the annotation positions."
                )

            beat_mask = np.isin(symbols, list(VALID_BEAT_SYMBOLS))
            beat_annotations = annotations[beat_mask]
            beat_symbols = symbols[beat_mask]

            result = calculate_hrv(
                beat_annotations,
                fs,
                beat_symbols=beat_symbols,
            )

            print(f"Sampling rate:          {fs:g} Hz")
            print(f"Recognized beat labels:  {len(beat_annotations):,}")
            print(f"Normal reference beats:  {result['normal_beat_count']:,}")
            print(f"Candidate NN intervals:  {result['candidate_nn_count']:,}")
            print(f"Valid NN intervals:      {result['valid_nn_count']:,}")
            print(f"Removed intervals:       {result['removed_interval_count']:,}")
            print(f"Successive NN pairs:     {result['successive_pair_count']:,}")
            print(f"Mean NN:                 {result['mean_nn_ms']:.2f} ms")
            print(f"SDNN:                    {result['sdnn_ms']:.2f} ms")
            print(f"RMSSD:                   {result['rmssd_ms']:.2f} ms")
            print(f"pNN50:                   {result['pnn50_percent']:.2f}%")
            print(f"Average HR:              {result['average_heart_rate']:.2f} BPM")

        except Exception as error:
            print(f"FAILED: {type(error).__name__}: {error}")

    print("\n" + "=" * 76)
    print(
        "Interpretation: these are record-level descriptive results from "
        "MIT-BIH reference annotations. They are not clinical thresholds "
        "or a diagnostic assessment."
    )


if __name__ == "__main__":
    main()
