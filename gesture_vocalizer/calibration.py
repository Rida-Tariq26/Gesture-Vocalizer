"""Calibration data model, persistence, normalization, and finger state classification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from .config import (
    DEFAULT_BENT_THRESHOLD,
    DEFAULT_STRAIGHT_THRESHOLD,
    FINGER_NAMES,
    GYRO_AXES,
)


@dataclass(frozen=True)
class FingerCalibration:
    """Independent straight and bent calibration values for one finger."""

    straight_value: float
    bent_value: float

    @property
    def span(self) -> float:
        """Absolute calibration span |bent - straight|."""
        return abs(self.bent_value - self.straight_value)


@dataclass(frozen=True)
class CalibrationData:
    """Full glove calibration stored in calibration.json."""

    fingers: dict[str, FingerCalibration]
    gyro_offsets: dict[str, float]
    accel_range_g: int = 2
    gyro_range_dps: int = 250
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "fingers": {
                name: {
                    "straight_value": cal.straight_value,
                    "bent_value": cal.bent_value,
                }
                for name, cal in self.fingers.items()
            },
            "mpu6050": {
                "gyro_offsets": {axis: self.gyro_offsets[axis] for axis in GYRO_AXES},
                "accel_range_g": self.accel_range_g,
                "gyro_range_dps": self.gyro_range_dps,
            },
            "created_at": self.created_at or datetime.now(timezone.utc).isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "CalibrationData":
        fingers_raw = data.get("fingers", {})
        fingers: dict[str, FingerCalibration] = {}
        for name in FINGER_NAMES:
            if name not in fingers_raw:
                raise ValueError(f"Missing calibration for finger '{name}'.")
            entry = fingers_raw[name]
            straight = float(entry["straight_value"])
            bent = float(entry["bent_value"])
            if straight == bent:
                raise ValueError(
                    f"Invalid calibration for '{name}': straight_value equals bent_value ({straight})."
                )
            fingers[name] = FingerCalibration(straight_value=straight, bent_value=bent)

        mpu_raw = data.get("mpu6050", {})
        gyro_raw = mpu_raw.get("gyro_offsets", {})
        gyro_offsets: dict[str, float] = {}
        for axis in GYRO_AXES:
            if axis not in gyro_raw:
                raise ValueError(f"Missing MPU6050 gyro offset '{axis}'.")
            gyro_offsets[axis] = float(gyro_raw[axis])

        return cls(
            fingers=fingers,
            gyro_offsets=gyro_offsets,
            accel_range_g=int(mpu_raw.get("accel_range_g", 2)),
            gyro_range_dps=int(mpu_raw.get("gyro_range_dps", 250)),
            created_at=str(data.get("created_at", "")),
        )


def normalize_finger(raw_value: float, straight_value: float, bent_value: float) -> float:
    """Normalize a single finger to 0.0 (straight) - 1.0 (bent).

    Works regardless of whether bent_value > straight_value or bent_value < straight_value.
    """
    denom = bent_value - straight_value
    if denom == 0.0:
        raise ValueError("Calibration straight_value and bent_value cannot be identical.")
    return (raw_value - straight_value) / denom


def classify_finger_state(
    norm_value: float,
    straight_thresh: float = DEFAULT_STRAIGHT_THRESHOLD,
    bent_thresh: float = DEFAULT_BENT_THRESHOLD,
) -> str:
    """Classify a normalized finger reading into STRAIGHT, HALF, or BENT."""
    if norm_value < straight_thresh:
        return "STRAIGHT"
    if norm_value <= bent_thresh:
        return "HALF"
    return "BENT"


def save_calibration(calibration: CalibrationData, path: Path) -> None:
    """Write CalibrationData to calibration.json."""
    path = Path(path)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(calibration.to_dict(), fh, indent=2)


def load_calibration(path: Path) -> CalibrationData:
    """Load CalibrationData from calibration.json."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {path}. Run calibrate.py first."
        )
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return CalibrationData.from_dict(data)
