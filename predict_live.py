"""Live gesture prediction with windowed features and stable pyttsx3 speech output."""

from __future__ import annotations

import argparse
import logging
from collections import deque
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from gesture_vocalizer.calibration import load_calibration
from gesture_vocalizer.config import (
    DEFAULT_BAUD_RATE,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_STABILITY_WINDOWS,
    MAX_FRAME_GAP_SEC,
)
from gesture_vocalizer.features import extract_window_features, frame_to_channels
from gesture_vocalizer.speech import SpeechEngine, StabilityTracker
from gesture_vocalizer.stream import SerialFrameStream, select_serial_port
from gesture_vocalizer.validation import ValidationStats, validate_and_calibrate_frame


def run_live_prediction(
    stream,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    stability_windows: int = DEFAULT_STABILITY_WINDOWS,
    speech_rate: Optional[int] = None,
    disable_speech: bool = False,
) -> ValidationStats:
    """Stream frames, validate, build windowed features, predict, display, and speak."""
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

    window_buf: deque[list[float]] = deque(maxlen=window_size)
    frames_since_pred = 0
    last_valid_ts: Optional[float] = None

    tracker = StabilityTracker(stability_windows=stability_windows)
    speaker = SpeechEngine(rate=speech_rate, enabled=not disable_speech)
    stats = ValidationStats()

    print(
        f"Live prediction started (window={window_size}, stride={window_stride}, "
        f"stability={stability_windows} windows). Press Ctrl+C to stop."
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

            # Reset sliding window if a long time gap occurred between valid frames
            if last_valid_ts is not None and (vframe.timestamp - last_valid_ts) > MAX_FRAME_GAP_SEC:
                window_buf.clear()
                frames_since_pred = 0
                tracker.reset()
            last_valid_ts = vframe.timestamp

            window_buf.append(frame_to_channels(vframe))
            frames_since_pred += 1

            if len(window_buf) < window_size or frames_since_pred < window_stride:
                continue

            frames_since_pred = 0
            feat_vec = extract_window_features(np.asarray(window_buf, dtype=np.float64))
            pred_letter = str(clf.predict(feat_vec.reshape(1, -1))[0])

            conf_str = ""
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(feat_vec.reshape(1, -1))[0]
                conf_str = f" ({float(np.max(probs)) * 100:.0f}%)"

            should_speak, count = tracker.update(pred_letter)
            if should_speak:
                print(f"Predicted: {pred_letter}{conf_str} [stable {count}/{stability_windows}] -> SPEAKING '{pred_letter}'")
                speaker.speak(pred_letter)
            else:
                print(f"Predicted: {pred_letter}{conf_str} [stable {count}/{stability_windows}]")
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        speaker.close()
        print("\n" + stats.format_summary())

    return stats


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Live Gesture Vocalizer prediction and speech.")
    parser.add_argument("--port", help="Serial / Bluetooth COM port (e.g. COM5)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--stability", type=int, default=DEFAULT_STABILITY_WINDOWS)
    parser.add_argument("--speech-rate", type=int, default=None, help="Optional pyttsx3 words/min")
    parser.add_argument("--no-speech", action="store_true", help="Disable audio speech output")
    args = parser.parse_args()

    port = select_serial_port(args.port)
    with SerialFrameStream(port, baudrate=args.baud) as stream:
        run_live_prediction(
            stream,
            calibration_path=args.calibration,
            model_path=args.model,
            stability_windows=args.stability,
            speech_rate=args.speech_rate,
            disable_speech=args.no_speech,
        )


if __name__ == "__main__":
    main()
