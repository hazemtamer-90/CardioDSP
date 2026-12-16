
from collections import deque
from threading import Lock
from typing import Iterable, List, Tuple


class ECGDataBuffer:
    """Thread-safe rolling buffer for incoming ECG samples."""

    def __init__(self, max_samples: int = 3600):
        if not isinstance(max_samples, int) or max_samples <= 0:
            raise ValueError("max_samples must be a positive integer")

        self.max_samples = max_samples
        self._samples = deque(maxlen=max_samples)
        self._lock = Lock()

    def add_sample(self, sequence: int, sample: int) -> None:
        with self._lock:
            self._samples.append((sequence, sample))

    def add_many(
        self,
        packets: Iterable[Tuple[int, int]]
    ) -> None:
        with self._lock:
            self._samples.extend(packets)

    def get_samples(self) -> List[int]:
        with self._lock:
            return [sample for _, sample in self._samples]

    def get_packets(self) -> List[Tuple[int, int]]:
        with self._lock:
            return list(self._samples)

    def get_latest(self, count: int = 360) -> List[int]:
        if not isinstance(count, int) or count < 0:
            raise ValueError("count must be a non-negative integer")

        if count == 0:
            return []

        with self._lock:
            packets = list(self._samples)[-count:]
            return [sample for _, sample in packets]

    def size(self) -> int:
        with self._lock:
            return len(self._samples)

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
