
import wfdb
import numpy as np


def load_ecg(record_name="100"):
    """
    Load an ECG recording and its reference annotations
    from the MIT-BIH Arrhythmia Database.

    Parameters
    ----------
    record_name : str
        MIT-BIH record number, e.g. "100", "101", or "102".

    Returns
    -------
    dict
        ECG signal, sampling rate, annotations, symbols,
        and recording duration.
    """

    record_name = str(record_name).strip()

    if not record_name.isdigit():
        raise ValueError("Record name must be a valid MIT-BIH record number.")

    record_path = (
        f"physionet://mitdb/latest/{record_name}"
    )

    # Load ECG recording
    record = wfdb.rdrecord(record_path)

    # Load reference annotations
    annotation = wfdb.rdann(record_path, "atr")

    # Extract first ECG channel
    if record.p_signal is None:
        raise ValueError("The ECG recording does not contain physical signal data.")

    signal = np.asarray(record.p_signal[:, 0], dtype=float)

    # Get sampling frequency
    sampling_rate = float(record.fs)

    if sampling_rate <= 0:
        raise ValueError("Invalid sampling frequency.")

    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError("ECG signal is empty or contains invalid values.")

    # Extract annotations and symbols
    annotations = np.asarray(annotation.sample, dtype=int)
    symbols = np.asarray(annotation.symbol, dtype=str)

    if len(annotations) != len(symbols):
        raise ValueError("Annotation samples and symbols do not match.")

    # Calculate signal duration
    duration = len(signal) / sampling_rate

    return {
        "signal": signal,
        "sampling_rate": sampling_rate,
        "annotations": annotations,
        "symbols": symbols,
        "duration": duration
    }
