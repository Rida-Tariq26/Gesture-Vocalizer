"""Record 25 seconds of validated gesture frames for a chosen A-Z label into data.csv."""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Optional

from gesture_vocalizer.calibration import load_calibration
from gesture_vocalizer.config import (
    CSV_COLUMNS,
    DEFAULT_BAUD_RATE,
    DEFAULT_BENT_THRESHOLD,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_COLLECTION_DURATION_SEC,
    DEFAULT_DATA_PATH,
    DEFAULT_STRAIGHT_THRESHOLD,
)
from gesture_vocalizer.stream import SerialFrameStream, select_serial_port
from gesture_vocalizer.validation import ValidationStats, validate_and_calibrate_frame


def validate_label(label: str) -> str:
    """Normalize and validate that a gesture label is a single uppercase letter A-Z."""
    cleaned = label.strip().upper()
    if len(cleaned) != 1 or not ("A" <= cleaned <= "Z"):
        raise ValueError(f"Label must be a single letter A-Z, got {label!r}.")
    return cleaned


def prompt_label() -> str:
    """Interactively prompt for a valid A-Z gesture label."""
    while True:
        raw = input("Enter gesture label (A-Z): ")
        try:
            return validate_label(raw)
        except ValueError as exc:
            print(exc)


def collect_gesture_data(
    stream,
    label: str,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    output_csv: Path = DEFAULT_DATA_PATH,
    duration_sec: float = DEFAULT_COLLECTION_DURATION_SEC,
    straight_thresh: float = DEFAULT_STRAIGHT_THRESHOLD,
    bent_thresh: float = DEFAULT_BENT_THRESHOLD,
    wait_for_enter: bool = True,
) -> ValidationStats:
    """Record valid calibrated frames for duration_sec and append to data.csv."""
    clean_label = validate_label(label)
    calibration = load_calibration(calibration_path)
    stats = ValidationStats()

    if wait_for_enter:
        input(f"Hold gesture '{clean_label}' ready and press Enter to record {duration_sec:.0f}s... ")

    stream.flush_input()
    output_csv = Path(output_csv)
    write_header = not output_csv.exists() or output_csv.stat().st_size == 0

    print(f"Recording label '{clean_label}' for {duration_sec:.1f} seconds...")
    start_t = time.monotonic()

    with output_csv.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(CSV_COLUMNS)

        try:
            for frame, raw_line, parse_err in stream.iter_frames():
                if frame is None or parse_err is not None:
                    stats.record_discard([f"frame:{parse_err or 'parse_error'}"], raw_line)
                else:
                    vframe, causes = validate_and_calibrate_frame(
                        frame,
                        calibration,
                        straight_thresh=straight_thresh,
                        bent_thresh=bent_thresh,
                    )
                    if vframe is None:
                        stats.record_discard(causes, raw_line)
                    else:
                        stats.record_valid()
                        row = [
                            f"{vframe.timestamp:.6f}",
                            clean_label,
                            *vframe.raw_flex,
                            *(f"{v:.6f}" for v in vframe.norm_flex),
                            *vframe.finger_states,
                            vframe.ax,
                            vframe.ay,
                            vframe.az,
                            f"{vframe.gx:.3f}",
                            f"{vframe.gy:.3f}",
                            f"{vframe.gz:.3f}",
                        ]
                        writer.writerow(row)

                if time.monotonic() - start_t >= duration_sec:
                    break
        except KeyboardInterrupt:
            print("\nRecording interrupted early by user.")

    print(f"Finished recording '{clean_label}' -> {output_csv.resolve()}")
    print(stats.format_summary())
    return stats


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Collect labeled gesture data into data.csv.")
    parser.add_argument("--label", help="Gesture letter A-Z")
    parser.add_argument("--port", help="Serial / Bluetooth COM port (e.g. COM5)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--duration", type=float, default=DEFAULT_COLLECTION_DURATION_SEC)
    parser.add_argument("--straight-thresh", type=float, default=DEFAULT_STRAIGHT_THRESHOLD)
    parser.add_argument("--bent-thresh", type=float, default=DEFAULT_BENT_THRESHOLD)
    parser.add_argument("--no-wait", action="store_true", help="Start recording immediately")
    args = parser.parse_args()

    label = validate_label(args.label) if args.label else prompt_label()
    port = select_serial_port(args.port)
    with SerialFrameStream(port, baudrate=args.baud) as stream:
        collect_gesture_data(
            stream,
            label=label,
            calibration_path=args.calibration,
            output_csv=args.output,
            duration_sec=args.duration,
            straight_thresh=args.straight_thresh,
            bent_thresh=args.bent_thresh,
            wait_for_enter=not args.no_wait,
        )


if __name__ == "__main__":
    main()
