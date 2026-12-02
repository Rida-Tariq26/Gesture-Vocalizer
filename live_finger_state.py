"""Continuously print normalized flex values and STRAIGHT / HALF / BENT states."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from gesture_vocalizer.calibration import load_calibration
from gesture_vocalizer.config import (
    DEFAULT_BAUD_RATE,
    DEFAULT_BENT_THRESHOLD,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_STRAIGHT_THRESHOLD,
    FINGER_NAMES,
)
from gesture_vocalizer.stream import SerialFrameStream, select_serial_port
from gesture_vocalizer.validation import ValidationStats, validate_and_calibrate_frame


def run_live_finger_state(
    stream,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    straight_thresh: float = DEFAULT_STRAIGHT_THRESHOLD,
    bent_thresh: float = DEFAULT_BENT_THRESHOLD,
) -> ValidationStats:
    """Read stream, validate frames, normalize per finger, and print states continuously."""
    calibration = load_calibration(calibration_path)
    stats = ValidationStats()

    print(
        f"Streaming live finger states (thresholds: STRAIGHT < {straight_thresh}, "
        f"HALF {straight_thresh}-{bent_thresh}, BENT > {bent_thresh}). Press Ctrl+C to stop."
    )
    try:
        for frame, raw_line, parse_err in stream.iter_frames():
            if frame is None or parse_err is not None:
                stats.record_discard([f"frame:{parse_err or 'parse_error'}"], raw_line)
                continue

            vframe, causes = validate_and_calibrate_frame(
                frame,
                calibration,
                straight_thresh=straight_thresh,
                bent_thresh=bent_thresh,
            )
            if vframe is None:
                stats.record_discard(causes, raw_line)
                continue

            stats.record_valid()
            parts = [
                f"{name[:2].upper()}: {norm:+.2f} [{state:<8}]"
                for name, norm, state in zip(
                    FINGER_NAMES, vframe.norm_flex, vframe.finger_states
                )
            ]
            print(" | ".join(parts))
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        print("\n" + stats.format_summary())

    return stats


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Display live normalized finger states.")
    parser.add_argument("--port", help="Serial / Bluetooth COM port (e.g. COM5)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--straight-thresh", type=float, default=DEFAULT_STRAIGHT_THRESHOLD)
    parser.add_argument("--bent-thresh", type=float, default=DEFAULT_BENT_THRESHOLD)
    args = parser.parse_args()

    port = select_serial_port(args.port)
    with SerialFrameStream(port, baudrate=args.baud) as stream:
        run_live_finger_state(
            stream,
            calibration_path=args.calibration,
            straight_thresh=args.straight_thresh,
            bent_thresh=args.bent_thresh,
        )


if __name__ == "__main__":
    main()
