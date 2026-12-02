"""Serial / Bluetooth stream reading and frame parsing."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import serial
import serial.tools.list_ports

from .config import DEFAULT_BAUD_RATE, FINGER_NAMES, MPU_AXES


@dataclass(frozen=True)
class RawFrame:
    """One parsed line from the ESP32 glove stream."""

    timestamp: float
    flex: tuple[float, ...]  # 5 raw ADC values (thumb .. little)
    mpu: tuple[float, ...]   # 6 raw MPU values (ax, ay, az, gx, gy, gz)
    mpu_i2c_ok: bool = True


def parse_frame_line(
    line: str,
    timestamp: Optional[float] = None,
) -> tuple[Optional[RawFrame], Optional[str]]:
    """Parse one CSV line: f0,f1,f2,f3,f4,ax,ay,az,gx,gy,gz.

    Returns (RawFrame, None) on structural parse success (even if MPU values are NaN),
    or (None, error_reason) if the line is malformed.
    """
    ts = time.time() if timestamp is None else timestamp
    stripped = line.strip()
    if not stripped:
        return None, "empty_line"

    parts = [p.strip() for p in stripped.split(",")]
    expected_len = len(FINGER_NAMES) + len(MPU_AXES)
    if len(parts) != expected_len:
        return None, f"expected_{expected_len}_fields_got_{len(parts)}"

    flex_vals: list[float] = []
    for idx, token in enumerate(parts[: len(FINGER_NAMES)]):
        try:
            val = float(token)
        except ValueError:
            return None, f"non_numeric_flex_{FINGER_NAMES[idx]}"
        flex_vals.append(val)

    mpu_vals: list[float] = []
    mpu_i2c_ok = True
    for idx, token in enumerate(parts[len(FINGER_NAMES) :]):
        lowered = token.lower()
        if lowered in ("err", "i2c_err", "fail", "nan"):
            mpu_i2c_ok = False
            mpu_vals.append(math.nan)
            continue
        try:
            val = float(token)
        except ValueError:
            mpu_i2c_ok = False
            mpu_vals.append(math.nan)
            continue
        if math.isnan(val) or math.isinf(val):
            mpu_i2c_ok = False
        mpu_vals.append(val)

    return RawFrame(
        timestamp=ts,
        flex=tuple(flex_vals),
        mpu=tuple(mpu_vals),
        mpu_i2c_ok=mpu_i2c_ok,
    ), None


def list_serial_ports() -> list[tuple[str, str]]:
    """Return available (device, description) serial ports."""
    return [(p.device, p.description) for p in serial.tools.list_ports.comports()]


def select_serial_port(preferred_port: Optional[str] = None) -> str:
    """Return preferred_port or interactively prompt user to pick a serial/BT port."""
    if preferred_port:
        return preferred_port

    ports = list_serial_ports()
    if not ports:
        raise RuntimeError(
            "No serial/Bluetooth COM ports found. Pair the ESP32 ('GestureVocalizer') "
            "or connect via USB and pass --port <PORT>."
        )

    if len(ports) == 1:
        device, desc = ports[0]
        print(f"Using detected port: {device} ({desc})")
        return device

    print("Available serial / Bluetooth ports:")
    for idx, (device, desc) in enumerate(ports, start=1):
        print(f"  [{idx}] {device} - {desc}")

    while True:
        choice = input("Select port number (or enter port name e.g. COM5): ").strip()
        if choice.isdigit():
            pos = int(choice)
            if 1 <= pos <= len(ports):
                return ports[pos - 1][0]
        elif choice:
            return choice
        print("Invalid selection, try again.")


class SerialFrameStream:
    """Context-managed serial reader yielding parsed RawFrame objects."""

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUD_RATE,
        timeout: float = 1.0,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser: Optional[serial.Serial] = None

    def __enter__(self) -> "SerialFrameStream":
        self._ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        time.sleep(0.2)
        self.flush_input()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.close()
        self._ser = None

    def flush_input(self) -> None:
        """Discard stale buffered bytes before starting a timed capture."""
        if self._ser is not None and self._ser.is_open:
            self._ser.reset_input_buffer()

    def iter_frames(self) -> Iterator[tuple[Optional[RawFrame], str, Optional[str]]]:
        """Yield (RawFrame | None, raw_line, parse_error) indefinitely."""
        if self._ser is None:
            raise RuntimeError("SerialFrameStream must be used as a context manager.")

        while True:
            raw_bytes = self._ser.readline()
            if not raw_bytes:
                continue
            line = raw_bytes.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            frame, err = parse_frame_line(line)
            yield frame, line, err


class IterableFrameStream:
    """In-memory frame stream adapter for testing without hardware."""

    def __init__(self, lines: Iterable[str], timestamps: Optional[Iterable[float]] = None) -> None:
        self._lines = list(lines)
        self._timestamps = list(timestamps) if timestamps is not None else None

    def __enter__(self) -> "IterableFrameStream":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def flush_input(self) -> None:
        return None

    def iter_frames(self) -> Iterator[tuple[Optional[RawFrame], str, Optional[str]]]:
        for idx, line in enumerate(self._lines):
            ts = self._timestamps[idx] if self._timestamps is not None else None
            frame, err = parse_frame_line(line, timestamp=ts)
            yield frame, line, err
