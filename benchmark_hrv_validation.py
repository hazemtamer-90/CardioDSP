import numpy as np

from core.hrv import calculate_hrv


def peaks_from_rr(rr_seconds, fs=1000):
    positions = np.concatenate(([0], np.cumsum(rr_seconds) * fs))
    return np.rint(positions).astype(int)


def main():
    fs = 1000

    # Deterministic synthetic NN intervals with known reference values.
    rr_seconds = np.array([0.80, 1.00, 0.90, 1.10, 1.00, 0.95, 1.05])
    peaks = peaks_from_rr(rr_seconds, fs)

    result = calculate_hrv(peaks, fs)

    rr_ms = rr_seconds * 1000.0
    differences_ms = np.diff(rr_ms)

    expected = {
        "mean_nn_ms": float(np.mean(rr_ms)),
        "sdnn_ms": float(np.std(rr_ms, ddof=1)),
        "rmssd_ms": float(np.sqrt(np.mean(differences_ms ** 2))),
        "pnn50_percent": float(
            100.0 * np.mean(np.abs(differences_ms) > 50.0)
        ),
        "average_heart_rate": float(60.0 / np.mean(rr_seconds)),
    }

    print("Synthetic HRV validation | fs=1000 Hz")
    print(f"RR intervals supplied: {len(rr_seconds)}")
    print(f"Valid NN intervals:     {result['valid_nn_count']}")
    print(f"Successive pairs:       {result['successive_pair_count']}")
    print()

    for key, reference in expected.items():
        measured = result[key]
        error = abs(measured - reference)
        print(
            f"{key:22s} measured={measured:10.4f} "
            f"reference={reference:10.4f} abs_error={error:.8f}"
        )

    print()
    print(
        "Note: deterministic synthetic validation checks implementation "
        "against known calculations; it is not clinical validation."
    )


if __name__ == "__main__":
    main()
