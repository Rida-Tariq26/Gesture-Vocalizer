"""Frame validation, discard logging, and calibration application."""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .calibration import CalibrationData, classify_finger_state, normalize_finger
from .config import (
    ADC_MAX,
    ADC_MIN,
    DEFAULT_BENT_THRESHOLD,
    DEFAULT_STRAIGHT_THRESHOLD,
    FINGER_NAMES,
    MPU_AXES,
    MPU_SAT_NEG,
    MPU_SAT_POS,
    NORM_MAX_VALID,
    NORM_MIN_VALID,
)
from .stream import RawFrame

logger = logging.getLogger("gesture_vocalizer.validation")


@dataclass(frozen=True)
class ValidatedFrame:
    """A frame that passed all flex and MPU6050 validation checks."""

    timestamp: float
    raw_flex: tuple[int, ...]
    norm_flex: tuple[float, ...]
    finger_states: tuple[str, ...]
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float


@dataclass
class ValidationStats:
    """Tracks total, valid, and discarded frames along with per-cause counts."""

    total_frames: int = 0
    valid_frames: int = 0
    discarded_frames: int = 0
    cause_counts: Counter[str] = field(default_factory=Counter)

    def record_valid(self) -> None:
        self.total_frames += 1
        self.valid_frames += 1

    def record_discard(self, causes: list[str], raw_line: str = "") -> None:
        self.total_frames += 1
        self.discarded_frames += 1
        for cause in causes:
            self.cause_counts[cause] += 1
        logger.warning(
            "Discarded frame #%d | causes=%s | line=%s",
            self.total_frames,
            ", ".join(causes),
            raw_line,
        )

    def format_summary(self) -> str:
        lines = [
            f"Validation Summary: total={self.total_frames}, "
            f"valid={self.valid_frames}, discarded={self.discarded_frames}"
        ]
        if self.cause_counts:
            lines.append("Discard causes:")
            for cause, count in sorted(
                self.cause_counts.items(), key=lambda item: (-item[1], item[0])
            ):
                lines.append(f"  - {cause}: {count}")
        return "\n".join(lines)


def validate_raw_mpu(mpu: tuple[float, ...], mpu_i2c_ok: bool = True) -> list[str]:
    """Validate raw MPU6050 6-axis values.

    Discards on failed I2C read, NaN/Inf, all six values == 0, or raw saturation (+/-32768).
    Does NOT apply any flex range rule to MPU values.
    """
    causes: list[str] = []

    if not mpu_i2c_ok or any(math.isnan(v) or math.isinf(v) for v in mpu):
        causes.append("mpu:i2c_failed_or_nan")
        return causes

    if all(v == 0.0 for v in mpu):
        causes.append("mpu:all_zero")

    for axis_name, val in zip(MPU_AXES, mpu):
        if val <= MPU_SAT_NEG or val >= MPU_SAT_POS:
            causes.append(f"mpu:saturated:{axis_name}")

    return causes


def validate_raw_flex_adc(raw_val: float, finger_name: str) -> list[str]:
    """Check raw flex ADC value (must not be NaN, <=0, or >=4095)."""
    if math.isnan(raw_val) or math.isinf(raw_val):
        return [f"flex:{finger_name}:nan"]
    if raw_val == ADC_MIN or raw_val == ADC_MAX:
        return [f"flex:{finger_name}:adc_rail_{int(raw_val)}"]
    if raw_val < ADC_MIN or raw_val > ADC_MAX:
        return [f"flex:{finger_name}:adc_out_of_bounds"]
    return []


def validate_and_calibrate_frame(
    frame: RawFrame,
    calibration: CalibrationData,
    straight_thresh: float = DEFAULT_STRAIGHT_THRESHOLD,
    bent_thresh: float = DEFAULT_BENT_THRESHOLD,
) -> tuple[Optional[ValidatedFrame], list[str]]:
    """Validate one RawFrame against flex and MPU rules, then apply calibration.

    Discards the whole frame if any finger or MPU check fails.
    Returns (ValidatedFrame, []) on success, or (None, [causes...]) on failure.
    """
    causes: list[str] = []
    raw_flex_ints: list[int] = []
    norm_flex_vals: list[float] = []
    states: list[str] = []

    for idx, finger_name in enumerate(FINGER_NAMES):
        raw_val = frame.flex[idx]
        adc_causes = validate_raw_flex_adc(raw_val, finger_name)
        if adc_causes:
            causes.extend(adc_causes)
            continue

        cal = calibration.fingers[finger_name]
        norm_val = normalize_finger(raw_val, cal.straight_value, cal.bent_value)
        if norm_val < NORM_MIN_VALID or norm_val > NORM_MAX_VALID:
            causes.append(f"flex:{finger_name}:out_of_range")
            continue

        raw_flex_ints.append(int(round(raw_val)))
        norm_flex_vals.append(norm_val)
        states.append(classify_finger_state(norm_val, straight_thresh, bent_thresh))

    mpu_causes = validate_raw_mpu(frame.mpu, mpu_i2c_ok=frame.mpu_i2c_ok)
    causes.extend(mpu_causes)

    if causes:
        return None, causes

    ax, ay, az, gx_raw, gy_raw, gz_raw = frame.mpu
    gx = gx_raw - calibration.gyro_offsets["gx"]
    gy = gy_raw - calibration.gyro_offsets["gy"]
    gz = gz_raw - calibration.gyro_offsets["gz"]

    return ValidatedFrame(
        timestamp=frame.timestamp,
        raw_flex=tuple(raw_flex_ints),
        norm_flex=tuple(norm_flex_vals),
        finger_states=tuple(states),
        ax=ax,
        ay=ay,
        az=az,
        gx=gx,
        gy=gy,
        gz=gz,
    ), []
