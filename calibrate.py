"""Interactive calibration for 5 flex sensors and MPU6050 gyroscope offsets."""

from __future__ import annotations

import argparse
import logging
import statistics
import time
from pathlib import Path
from typing import Callable

from gesture_vocalizer.calibration import (
    CalibrationData,
    FingerCalibration,
    save_calibration,
)
from gesture_vocalizer.config import (
    ADC_MAX,
    ADC_MIN,
    DEFAULT_BAUD_RATE,
    DEFAULT_CALIBRATION_DURATION_SEC,
    DEFAULT_CALIBRATION_PATH,
    FINGER_NAMES,
    GYRO_AXES,
)
from gesture_vocalizer.stream import SerialFrameStream, select_serial_port
from gesture_vocalizer.validation import validate_raw_flex_adc, validate_raw_mpu


def capture_flex_phase(
    stream,
    prompt_message: str,
    duration_sec: float = DEFAULT_CALIBRATION_DURATION_SEC,
    input_fn: Callable[[str], str] = input,
) -> dict[str, float]:
    """Prompt user, capture ~duration_sec of flex data, reject 0/4095 samples, and average."""
    while True:
        print(f"\n>>> {prompt_message}")
        input_fn("Press Enter to begin recording (~2 s)... ")
        stream.flush_input()

        per_finger_samples: dict[str, list[float]] = {name: [] for name in FINGER_NAMES}
        rejected_fingers: dict[str, int] = {name: 0 for name in FINGER_NAMES}
        malformed_count = 0

        start_t = time.monotonic()
        for frame, _line, parse_err in stream.iter_frames():
            if frame is None or parse_err is not None:
                malformed_count += 1
            else:
                frame_bad = False
                for idx, name in enumerate(FINGER_NAMES):
                    raw_val = frame.flex[idx]
                    causes = validate_raw_flex_adc(raw_val, name)
                    if causes:
                        rejected_fingers[name] += 1
                        frame_bad = True
                if not frame_bad:
                    for idx, name in enumerate(FINGER_NAMES):
                        per_finger_samples[name].append(frame.flex[idx])

            if time.monotonic() - start_t >= duration_sec:
                break

        any_rail = {k: v for k, v in rejected_fingers.items() if v > 0}
        if any_rail:
            details = ", ".join(f"{name} ({cnt} bad samples)" for name, cnt in any_rail.items())
            print(
                f"ERROR: Rejected calibration samples with ADC {ADC_MIN} or {ADC_MAX} on: {details}."
            )
            print("Check sensor wiring/posture and please retry this step.")
            continue

        sample_count = len(per_finger_samples[FINGER_NAMES[0]])
        if sample_count == 0:
            print(
                f"ERROR: No valid flex samples captured (malformed lines: {malformed_count}). Please retry."
            )
            continue

        averages = {
            name: statistics.fmean(per_finger_samples[name]) for name in FINGER_NAMES
        }
        summary = ", ".join(f"{name}={averages[name]:.1f}" for name in FINGER_NAMES)
        print(f"Captured {sample_count} valid frames -> {summary}")
        return averages


def capture_mpu_phase(
    stream,
    duration_sec: float = DEFAULT_CALIBRATION_DURATION_SEC,
    input_fn: Callable[[str], str] = input,
) -> dict[str, float]:
    """Prompt 'Keep the hand still', capture ~duration_sec of valid MPU frames, and average gyro."""
    while True:
        print("\n>>> Keep the hand still")
        input_fn("Press Enter to begin MPU6050 gyro offset calibration (~2 s)... ")
        stream.flush_input()

        gyro_samples: dict[str, list[float]] = {axis: [] for axis in GYRO_AXES}
        rejected_count = 0
        malformed_count = 0

        start_t = time.monotonic()
        for frame, _line, parse_err in stream.iter_frames():
            if frame is None or parse_err is not None:
                malformed_count += 1
            else:
                mpu_causes = validate_raw_mpu(frame.mpu, mpu_i2c_ok=frame.mpu_i2c_ok)
                if mpu_causes:
                    rejected_count += 1
                else:
                    # frame.mpu = (ax, ay, az, gx, gy, gz)
                    gyro_samples["gx"].append(frame.mpu[3])
                    gyro_samples["gy"].append(frame.mpu[4])
                    gyro_samples["gz"].append(frame.mpu[5])

            if time.monotonic() - start_t >= duration_sec:
                break

        sample_count = len(gyro_samples["gx"])
        if rejected_count > 0 or sample_count == 0:
            print(
                f"ERROR: MPU calibration encountered {rejected_count} invalid frames "
                f"(valid={sample_count}, malformed={malformed_count}). Please retry."
            )
            continue

        offsets = {axis: statistics.fmean(gyro_samples[axis]) for axis in GYRO_AXES}
        print(
            f"Captured {sample_count} valid MPU frames -> "
            f"gx={offsets['gx']:.2f}, gy={offsets['gy']:.2f}, gz={offsets['gz']:.2f}"
        )
        return offsets


def run_calibration(
    stream,
    output_path: Path = DEFAULT_CALIBRATION_PATH,
    duration_sec: float = DEFAULT_CALIBRATION_DURATION_SEC,
    input_fn: Callable[[str], str] = input,
) -> CalibrationData:
    """Execute full flex + MPU6050 calibration and save to calibration.json."""
    while True:
        straight_avgs = capture_flex_phase(
            stream,
            "Hold all fingers STRAIGHT",
            duration_sec=duration_sec,
            input_fn=input_fn,
        )
        bent_avgs = capture_flex_phase(
            stream,
            "Hold all fingers fully BENT",
            duration_sec=duration_sec,
            input_fn=input_fn,
        )

        equal_fingers = [
            name for name in FINGER_NAMES if straight_avgs[name] == bent_avgs[name]
        ]
        if equal_fingers:
            print(
                f"ERROR: Straight and bent averages are identical for: {', '.join(equal_fingers)}. "
                "Please redo flex calibration."
            )
            continue
        break

    gyro_offsets = capture_mpu_phase(
        stream, duration_sec=duration_sec, input_fn=input_fn
    )

    fingers = {
        name: FingerCalibration(
            straight_value=round(straight_avgs[name], 3),
            bent_value=round(bent_avgs[name], 3),
        )
        for name in FINGER_NAMES
    }
    calibration = CalibrationData(
        fingers=fingers,
        gyro_offsets={axis: round(gyro_offsets[axis], 3) for axis in GYRO_AXES},
    )
    save_calibration(calibration, output_path)
    print(f"\nSaved calibration to {output_path.resolve()}")
    return calibration


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Calibrate Gesture Vocalizer glove.")
    parser.add_argument("--port", help="Serial / Bluetooth COM port (e.g. COM5)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--duration", type=float, default=DEFAULT_CALIBRATION_DURATION_SEC)
    parser.add_argument("--output", type=Path, default=DEFAULT_CALIBRATION_PATH)
    args = parser.parse_args()

    port = select_serial_port(args.port)
    with SerialFrameStream(port, baudrate=args.baud) as stream:
        run_calibration(stream, output_path=args.output, duration_sec=args.duration)


if __name__ == "__main__":
    main()
