"""Synthetic benchmark for CardioDSP filtering (run from project root).

This is a controlled signal-processing test, not clinical validation and not
an evaluation on MIT-BIH patient recordings.
"""
import numpy as np
from core.filters import remove_powerline_noise, remove_baseline_wander, process_ecg_pipeline

FS = 360
DURATION = 10


def tone_amplitude(x, frequency):
    t = np.arange(len(x)) / FS
    n = int(FS)
    x = x[n:-n]
    t = t[n:-n]
    A = np.column_stack((np.sin(2*np.pi*frequency*t), np.cos(2*np.pi*frequency*t), np.ones(len(t))))
    c, *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(np.hypot(c[0], c[1]))


def make_ecg():
    t = np.arange(FS * DURATION) / FS
    x = np.zeros_like(t)
    beats = np.arange(0.8, DURATION - 0.3, 1.0)
    for b in beats:
        x += 0.12*np.exp(-0.5*((t-(b-0.20))/0.045)**2)
        x -= 0.15*np.exp(-0.5*((t-(b-0.025))/0.012)**2)
        x += 1.00*np.exp(-0.5*((t-b)/0.010)**2)
        x -= 0.25*np.exp(-0.5*((t-(b+0.025))/0.014)**2)
        x += 0.30*np.exp(-0.5*((t-(b+0.25))/0.075)**2)
    return t, x, beats


def main():
    t, clean, beats = make_ecg()
    noisy = clean + 0.5*np.sin(2*np.pi*0.2*t) + 0.2*np.sin(2*np.pi*50*t)
    stages = process_ecg_pipeline(noisy, FS)
    print("Synthetic ECG filtering benchmark | fs=360 Hz")
    print("50 Hz amplitude before/after notch:",
          f"{tone_amplitude(noisy, 50):.5f} -> {tone_amplitude(remove_powerline_noise(noisy, FS), 50):.5f}")
    print("0.2 Hz amplitude before/after high-pass:",
          f"{tone_amplitude(noisy, 0.2):.5f} -> {tone_amplitude(stages['baseline_filtered'], 0.2):.5f}")

    shifts_ms, ratios = [], []
    filtered = stages["final_filtered"]
    for beat in beats:
        lo, hi = int((beat-0.06)*FS), int((beat+0.06)*FS)
        p0 = lo + np.argmax(clean[lo:hi])
        p1 = lo + np.argmax(filtered[lo:hi])
        shifts_ms.append(abs(p1-p0)/FS*1000)
        ratios.append(filtered[p1]/clean[p0])
    print("R-peak max absolute shift:", f"{max(shifts_ms):.2f} ms")
    print("Mean R-peak amplitude ratio:", f"{np.mean(ratios):.4f}")
    print("Note: synthetic benchmark only; not clinical validation.")


if __name__ == "__main__":
    main()
