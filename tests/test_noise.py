
import numpy as np
import pytest

from core.noise import (
    add_powerline_noise,
    add_baseline_wander,
)


def create_test_signal():
    """Generate a simple ECG-like test signal."""
    fs = 360
    time = np.arange(0, 10, 1 / fs)

    signal = (
        0.5 * np.sin(2 * np.pi * 1.2 * time)
        + 0.1 * np.sin(2 * np.pi * 3 * time)
    )

    return signal, fs


def test_powerline_noise_preserves_signal_shape():
    signal, fs = create_test_signal()

    noisy_signal = add_powerline_noise(signal, fs)

    assert noisy_signal.shape == signal.shape
    assert np.all(np.isfinite(noisy_signal))


def test_powerline_noise_changes_signal():
    signal, fs = create_test_signal()

    noisy_signal = add_powerline_noise(signal, fs)

    assert not np.allclose(noisy_signal, signal)


def test_baseline_wander_preserves_signal_shape():
    signal, fs = create_test_signal()

    noisy_signal = add_baseline_wander(signal, fs)

    assert noisy_signal.shape == signal.shape
    assert np.all(np.isfinite(noisy_signal))


def test_baseline_wander_changes_signal():
    signal, fs = create_test_signal()

    noisy_signal = add_baseline_wander(signal, fs)

    assert not np.allclose(noisy_signal, signal)


def test_powerline_noise_achieves_target_snr():
    fs = 360
    t = np.arange(3600) / fs

    clean_signal = (
        np.sin(2 * np.pi * 1.2 * t)
        + 0.5 * np.sin(2 * np.pi * 2.5 * t)
    )

    target_snr_db = 10

    noisy_signal = add_powerline_noise(
        clean_signal,
        fs,
        frequency=50,
        target_snr_db=target_snr_db
    )

    added_noise = noisy_signal - clean_signal

    signal_centered = clean_signal - np.mean(clean_signal)
    noise_centered = added_noise - np.mean(added_noise)

    signal_power = np.mean(signal_centered ** 2)
    noise_power = np.mean(noise_centered ** 2)

    measured_snr_db = 10 * np.log10(
        signal_power / noise_power
    )

    assert measured_snr_db == pytest.approx(
        target_snr_db,
        abs=0.2
    )
