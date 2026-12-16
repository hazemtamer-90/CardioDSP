from dataclasses import dataclass
from typing import Optional


@dataclass
class ValidationResult:
    valid: bool
    sequence: Optional[int] = None
    sample: Optional[int] = None
    lo_plus: Optional[int] = None
    lo_minus: Optional[int] = None
    error: Optional[str] = None
    missing_samples: int = 0

    @property
    def lead_off(self) -> bool:
        return self.lo_plus == 1 or self.lo_minus == 1


class SignalValidator:
    """
    Validates incoming ECG packets.

    Expected format:
        sequence,sample,LO+,LO-

    Arduino UNO ADC range:
        0 - 1023

    Lead-off values:
        0 = electrode connection detected
        1 = lead-off detected
    """

    def __init__(self, adc_max: int = 1023):
        if not isinstance(adc_max, int) or isinstance(adc_max, bool) or adc_max <= 0:
            raise ValueError("adc_max must be a positive integer")

        self.adc_max = adc_max
        self.reset()

    def validate(self, line: str) -> ValidationResult:
        if not isinstance(line, str):
            return self._invalid("Packet must be a string")

        line = line.strip()
        if not line:
            return self._invalid("Empty packet")

        parts = line.split(",")
        if len(parts) != 4:
            return self._invalid("Expected sequence,sample,LO+,LO-")

        try:
            sequence, sample, lo_plus, lo_minus = (
                int(part.strip()) for part in parts
            )
        except ValueError:
            return self._invalid("Packet contains non-integer data")

        if sequence < 0:
            return self._invalid("Negative sequence number")
        if not 0 <= sample <= self.adc_max:
            return self._invalid(
                f"Sample outside ADC range 0-{self.adc_max}"
            )
        if lo_plus not in (0, 1):
            return self._invalid("Invalid LO+ value")
        if lo_minus not in (0, 1):
            return self._invalid("Invalid LO- value")

        if self.last_sequence is None:
            missing = 0
        else:
            if sequence <= self.last_sequence:
                return self._invalid(
                    "Duplicate or out-of-order sequence"
                )
            missing = sequence - self.last_sequence - 1

        self.last_sequence = sequence
        self.total_received += 1
        self.total_missing += missing
        self.last_lo_plus = lo_plus
        self.last_lo_minus = lo_minus

        lead_off = lo_plus == 1 or lo_minus == 1
        if lead_off:
            self.lead_off_count += 1

        return ValidationResult(
            valid=True,
            sequence=sequence,
            sample=sample,
            lo_plus=lo_plus,
            lo_minus=lo_minus,
            missing_samples=missing,
        )

    def _invalid(self, message: str) -> ValidationResult:
        self.total_invalid += 1
        return ValidationResult(valid=False, error=message)

    def reset(self) -> None:
        self.last_sequence = None
        self.total_received = 0
        self.total_missing = 0
        self.total_invalid = 0
        self.lead_off_count = 0
        self.last_lo_plus = None
        self.last_lo_minus = None
