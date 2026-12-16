import threading
import time
from typing import Optional

import serial
from serial import SerialException

from .data_buffer import ECGDataBuffer
from .signal_validation import SignalValidator


class ECGSerialReceiver:
    """
    Receives ECG packets from Arduino UNO R3.

    Expected format:
        sequence,sample,LO+,LO-

    ADC range:
        0 - 1023
    """

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        sampling_rate: int = 360,
        buffer_seconds: int = 10,
        timeout: float = 1.0,
        adc_max: int = 1023,
    ):
        if not port:
            raise ValueError("Serial port must be provided")
        if baudrate <= 0:
            raise ValueError("baudrate must be positive")
        if sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")
        if buffer_seconds <= 0:
            raise ValueError("buffer_seconds must be positive")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if not isinstance(adc_max, int) or adc_max <= 0:
            raise ValueError("adc_max must be a positive integer")

        self.port = port
        self.baudrate = baudrate
        self.sampling_rate = sampling_rate
        self.timeout = timeout
        self.adc_max = adc_max

        self.buffer = ECGDataBuffer(
            max_samples=sampling_rate * buffer_seconds
        )
        self.validator = SignalValidator(adc_max=adc_max)

        self.serial_connection: Optional[serial.Serial] = None
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None

        self._stop_event = threading.Event()
        self._state_lock = threading.RLock()
        self._counter_lock = threading.Lock()

        # Kept for compatibility with existing code.
        self.lead_off_count = 0

    def connect(self) -> None:
        with self._state_lock:
            if (
                self.serial_connection is not None
                and self.serial_connection.is_open
            ):
                return

            try:
                self.serial_connection = serial.Serial(
                    port=self.port,
                    baudrate=self.baudrate,
                    timeout=self.timeout,
                )
            except (SerialException, OSError) as exc:
                self.error = f"Unable to open serial port {self.port}: {exc}"
                raise

        # Arduino boards commonly reset when the serial port is opened.
        time.sleep(2)

        self.validator.reset()
        self.buffer.clear()
        with self._counter_lock:
            self.lead_off_count = 0
        self.error = None

    def start(self) -> None:
        with self._state_lock:
            if self.running:
                return

            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError("Previous receiver thread is still running")

        if (
            self.serial_connection is None
            or not self.serial_connection.is_open
        ):
            self.connect()

        self._stop_event.clear()
        self.error = None

        thread = threading.Thread(
            target=self._read_loop,
            name="ECGSerialReceiver",
            daemon=True,
        )

        with self._state_lock:
            self.thread = thread
            self.running = True

        try:
            thread.start()
        except Exception:
            with self._state_lock:
                self.running = False
            raise

    def _read_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                connection = self.serial_connection

                if connection is None or not connection.is_open:
                    raise SerialException("Serial connection is closed")

                raw_line = connection.readline()
                if not raw_line:
                    continue

                line = raw_line.decode("utf-8", errors="replace").strip()
                result = self.validator.validate(line)

                if not result.valid:
                    continue

                # Preserve every valid packet in the buffer, including
                # lead-off packets. LiveECG rejects contaminated captures.
                self.buffer.add_sample(result.sequence, result.sample)

                if result.lead_off:
                    with self._counter_lock:
                        self.lead_off_count += 1

        except (SerialException, OSError) as exc:
            if not self._stop_event.is_set():
                self.error = f"Serial error: {exc}"
        except Exception as exc:
            self.error = f"Receiver error: {exc}"
        finally:
            with self._state_lock:
                self.running = False

    def get_latest_samples(self, count: int = 360):
        if count <= 0:
            raise ValueError("count must be positive")
        return self.buffer.get_latest(count)

    def get_all_samples(self):
        return self.buffer.get_samples()

    def get_all_packets(self):
        return self.buffer.get_packets()

    def get_status(self):
        connection = self.serial_connection
        with self._counter_lock:
            lead_off_count = self.lead_off_count

        return {
            "port": self.port,
            "baudrate": self.baudrate,
            "sampling_rate_target": self.sampling_rate,
            "adc_max": self.adc_max,
            "connected": connection is not None and connection.is_open,
            "running": self.running,
            "received": self.validator.total_received,
            "missing": self.validator.total_missing,
            "invalid": self.validator.total_invalid,
            "lead_off_count": lead_off_count,
            "lo_plus": self.validator.last_lo_plus,
            "lo_minus": self.validator.last_lo_minus,
            "buffer_size": self.buffer.size(),
            "buffer_capacity": self.buffer.max_samples,
            "error": self.error,
        }

    def stop(self) -> None:
        self._stop_event.set()

        thread = self.thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.timeout + 2.0)

        with self._state_lock:
            if thread is None or not thread.is_alive():
                self.running = False

    def disconnect(self) -> None:
        self.stop()

        thread = self.thread
        if thread is not None and thread.is_alive():
            raise RuntimeError(
                "Receiver thread is still running; connection was not closed"
            )

        with self._state_lock:
            if (
                self.serial_connection is not None
                and self.serial_connection.is_open
            ):
                self.serial_connection.close()
