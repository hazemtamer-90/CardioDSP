import time

import numpy as np

from core.acquisition.serial_receiver import ECGSerialReceiver


class LiveECG:
    """
    Live ECG acquisition from Arduino UNO R3.

    ADC range: 0-1023
    Serial format: sequence,sample,LO+,LO-

    A capture is rejected if either lead-off indicator is active
    at the start of capture or becomes active during capture.
    """

    def __init__(
        self,
        port="/dev/cu.usbmodem1101",
        sampling_rate=360,
    ):
        if sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")

        self.receiver = ECGSerialReceiver(
            port=port,
            baudrate=115200,
            sampling_rate=sampling_rate,
            buffer_seconds=10,
            adc_max=1023,
        )
        self.sampling_rate = sampling_rate
        self.connected = False

    def connect(self):
        if self.connected:
            return

        self.receiver.start()
        self.connected = True

    def get_signal(self, duration=2):
        if not self.connected:
            raise RuntimeError("Arduino UNO is not connected")

        if duration <= 0:
            raise ValueError("Duration must be positive")

        required_samples = int(round(duration * self.sampling_rate))
        if required_samples <= 0:
            raise ValueError("Duration is too short to collect samples")

        initial_status = self.receiver.get_status()
        initial_received = initial_status["received"]
        initial_lead_off = initial_status["lead_off_count"]

        if initial_status["lo_plus"] == 1 or initial_status["lo_minus"] == 1:
            raise RuntimeError(
                "Lead-off detected. Check the ECG electrodes before recording."
            )

        deadline = time.monotonic() + duration + 5.0

        while time.monotonic() < deadline:
            status = self.receiver.get_status()

            if status["error"]:
                raise RuntimeError(status["error"])

            if not status["running"]:
                raise RuntimeError("ECG receiver stopped unexpectedly")

            if status["lead_off_count"] > initial_lead_off:
                raise RuntimeError(
                    "Lead-off detected during recording. "
                    "Capture rejected; check electrode connections and try again."
                )

            if status["received"] - initial_received >= required_samples:
                break

            time.sleep(0.05)

        final_status = self.receiver.get_status()
        collected = final_status["received"] - initial_received

        if final_status["lead_off_count"] > initial_lead_off:
            raise RuntimeError(
                "Lead-off detected during recording. Capture rejected."
            )

        if collected < required_samples:
            raise TimeoutError(
                f"Expected {required_samples} samples, received {collected}"
            )

        samples = self.receiver.get_latest_samples(required_samples)
        if len(samples) != required_samples:
            raise RuntimeError(
                "Insufficient samples in ECG buffer. "
                "Try a shorter capture or increase the buffer size."
            )

        return np.asarray(samples, dtype=np.float64)

    def get_status(self):
        return self.receiver.get_status()

    def disconnect(self):
        if not self.connected:
            return

        self.receiver.disconnect()
        self.connected = False
