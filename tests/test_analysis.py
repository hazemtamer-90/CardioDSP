
import numpy as np
import pytest
from types import SimpleNamespace

from core.analysis import load_ecg


def mock_wfdb(monkeypatch, signal=None, fs=360, samples=None, symbols=None):
    if signal is None:
        signal = np.array([[0.1], [0.2], [0.3], [0.4]])

    if samples is None:
        samples = [1, 3]

    if symbols is None:
        symbols = ["N", "N"]

    record = SimpleNamespace(
        p_signal=signal,
        fs=fs
    )

    annotation = SimpleNamespace(
        sample=samples,
        symbol=symbols
    )

    monkeypatch.setattr(
        "core.analysis.wfdb.rdrecord",
        lambda path: record
    )

    monkeypatch.setattr(
        "core.analysis.wfdb.rdann",
        lambda path, extension: annotation
    )


def test_load_ecg_returns_expected_data(monkeypatch):
    mock_wfdb(monkeypatch)

    result = load_ecg("100")

    assert isinstance(result, dict)
    assert np.array_equal(result["signal"], [0.1, 0.2, 0.3, 0.4])
    assert result["sampling_rate"] == 360
    assert np.array_equal(result["annotations"], [1, 3])
    assert np.array_equal(result["symbols"], ["N", "N"])
    assert result["duration"] == pytest.approx(4 / 360)


def test_load_ecg_strips_record_name(monkeypatch):
    mock_wfdb(monkeypatch)

    result = load_ecg(" 100 ")

    assert result["sampling_rate"] == 360


def test_load_ecg_rejects_invalid_record_name():
    with pytest.raises(ValueError):
        load_ecg("ABC")


def test_load_ecg_rejects_missing_signal(monkeypatch):
    mock_wfdb(monkeypatch, signal=None)

    monkeypatch.setattr(
        "core.analysis.wfdb.rdrecord",
        lambda path: SimpleNamespace(p_signal=None, fs=360)
    )

    with pytest.raises(ValueError, match="physical signal"):
        load_ecg("100")


def test_load_ecg_rejects_invalid_sampling_rate(monkeypatch):
    mock_wfdb(monkeypatch, fs=0)

    with pytest.raises(ValueError, match="sampling frequency"):
        load_ecg("100")


@pytest.mark.parametrize(
    "signal",
    [
        np.array([]).reshape(0, 1),
        np.array([[0.1], [np.nan], [0.3]]),
        np.array([[0.1], [np.inf], [0.3]])
    ]
)
def test_load_ecg_rejects_invalid_signal(monkeypatch, signal):
    mock_wfdb(monkeypatch, signal=signal)

    with pytest.raises(ValueError, match="empty or contains invalid"):
        load_ecg("100")


def test_load_ecg_rejects_mismatched_annotations(monkeypatch):
    mock_wfdb(
        monkeypatch,
        samples=[1, 2, 3],
        symbols=["N", "N"]
    )

    with pytest.raises(ValueError, match="do not match"):
        load_ecg("100")
