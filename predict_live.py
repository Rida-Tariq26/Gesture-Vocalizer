"""Interval-based gesture prediction: collect for N seconds, vote, then display and speak one letter."""

from __future__ import annotations

import argparse
import logging
import time
from collections import deque, defaultdict
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from gesture_vocalizer.calibration import load_calibration
from gesture_vocalizer.config import (
    DEFAULT_BAUD_RATE,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MODEL_PATH,
    MAX_FRAME_GAP_SEC,
)
from gesture_vocalizer.features import extract_window_features, frame_to_channels
from gesture_vocalizer.speech import SpeechEngine
from gesture_vocalizer.stream import SerialFrameStream, select_serial_port
from gesture_vocalizer.validation import ValidationStats, validate_and_calibrate_frame

DEFAULT_INTERVAL_SEC = 10.0


def decide_letter(votes: dict[str, int], conf_sum: dict[str, float]) -> tuple[str, int, int]:
    """Majority vote; ties broken by highest summed confidence. Returns (letter, count, total)."""
    total = sum(votes.values())
    best = max(votes, key=lambda k: (votes[k], conf_sum.get(k, 0.0)))
    return best, votes[best], total


def run_live_prediction(
    stream,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    interval_sec: float = DEFAULT_INTERVAL_SEC,
    speech_rate: Optional[int] = None,
    disable_speech: bool = False,
) -> ValidationStats:
    """Every `interval_sec`: collect readings silently, predict on each window, vote, display and speak."""
    calibration = load_calibration(calibration_path)
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run train_model.py first."
        )

    bundle = joblib.load(model_path)
    clf = bundle["model"]
    window_size = int(bundle["window_size"])
    window_stride = int(bundle["window_stride"])
    straight_thresh = float(bundle.get("straight_thresh", 0.33))
    bent_thresh = float(bundle.get("bent_thresh", 0.66))
    has_proba = hasattr(clf, "predict_proba")

    window_buf: deque[list[float]] = deque(maxlen=window_size)
    frames_since_pred = 0
    last_valid_ts: Optional[float] = None

    votes: dict[str, int] = defaultdict(int)
    conf_sum: dict[str, float] = defaultdict(float)
    cycle_start = time.monotonic()
    cycle_no = 1

    speaker = SpeechEngine(rate=speech_rate, enabled=not disable_speech)
    stats = ValidationStats()

    print(
        f"Live prediction started (window={window_size}, stride={window_stride}, "
        f"one prediction every {interval_sec:g}s). Press Ctrl+C to stop."
    )
    print(f"\n[Cycle {cycle_no}] Hold your sign... collecting for {interval_sec:g}s")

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

                    # Reset the sliding window (not the votes) after a long gap between valid frames
                    if last_valid_ts is not None and (vframe.timestamp - last_valid_ts) > MAX_FRAME_GAP_SEC:
                        window_buf.clear()
                        frames_since_pred = 0
                    last_valid_ts = vframe.timestamp

                    window_buf.append(frame_to_channels(vframe))
                    frames_since_pred += 1

                    # Silent collection: predict per window, only record the vote
                    if len(window_buf) >= window_size and frames_since_pred >= window_stride:
                        frames_since_pred = 0
                        feat = extract_window_features(
                            np.asarray(window_buf, dtype=np.float64)
                        ).reshape(1, -1)
                        letter = str(clf.predict(feat)[0])
                        votes[letter] += 1
                        if has_proba:
                            conf_sum[letter] += float(np.max(clf.predict_proba(feat)[0]))

            # End of interval: decide, display, speak, then start a fresh cycle
            if time.monotonic() - cycle_start >= interval_sec:
                if votes:
                    letter, count, total = decide_letter(votes, conf_sum)
                    avg_conf = f", avg confidence {conf_sum[letter] / count * 100:.0f}%" if has_proba else ""
                    dist = ", ".join(
                        f"{k}:{v}" for k, v in sorted(votes.items(), key=lambda kv: -kv[1])
                    )
                    print(f"[Cycle {cycle_no}] Prediction: {letter} ({count}/{total} windows{avg_conf})")
                    print(f"           Votes: {dist}")
                    print(f"           Text: {letter}  -> SPEAKING '{letter}'")
                    speaker.speak(letter)
                else:
                    print(f"[Cycle {cycle_no}] No valid readings collected; no prediction made.")

                votes.clear()
                conf_sum.clear()
                window_buf.clear()
                frames_since_pred = 0
                last_valid_ts = None
                cycle_no += 1
                # Restart timer after speech so speaking time is not counted as collection time
                cycle_start = time.monotonic()
                print(f"\n[Cycle {cycle_no}] Hold your sign... collecting for {interval_sec:g}s")
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        speaker.close()
        print("\n" + stats.format_summary())

    return stats


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Gesture Vocalizer: one prediction per interval, with speech.")
    parser.add_argument("--port", help="Serial / Bluetooth COM port (e.g. COM5)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_SEC,
                        help="Seconds of collection per prediction (default 10)")
    parser.add_argument("--speech-rate", type=int, default=None, help="Optional pyttsx3 words/min")
    parser.add_argument("--no-speech", action="store_true", help="Disable audio speech output")
    args = parser.parse_args()

    port = select_serial_port(args.port)
    with SerialFrameStream(port, baudrate=args.baud) as stream:
        run_live_prediction(
            stream,
            calibration_path=args.calibration,
            model_path=args.model,
            interval_sec=args.interval,
            speech_rate=args.speech_rate,
            disable_speech=args.no_speech,
        )


if __name__ == "__main__":
    main()