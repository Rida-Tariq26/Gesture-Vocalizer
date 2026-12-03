"""Comprehensive unit and integration tests for the Gesture Vocalizer pipeline."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibrate import run_calibration
from collect_data import collect_gesture_data, validate_label
from gesture_vocalizer.calibration import (
    CalibrationData,
    FingerCalibration,
    classify_finger_state,
    load_calibration,
    normalize_finger,
)
from gesture_vocalizer.config import CSV_COLUMNS, FINGER_NAMES
from gesture_vocalizer.features import build_windows_from_dataframe, extract_window_features
from gesture_vocalizer.speech import StabilityTracker
from gesture_vocalizer.stream import IterableFrameStream, parse_frame_line
from gesture_vocalizer.validation import ValidationStats, validate_and_calibrate_frame
from live_finger_state import run_live_finger_state
from predict_live import run_live_prediction
from train_model import train_and_evaluate


class MultiAttemptStream:
    """Test stream yielding a different list of lines on each iter_frames() call."""

    def __init__(self, attempts: list[list[str]]) -> None:
        self._attempts = attempts
        self._idx = 0

    def __enter__(self) -> "MultiAttemptStream":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def flush_input(self) -> None:
        return None

    def iter_frames(self):
        lines = self._attempts[self._idx]
        self._idx += 1
        for line in lines:
            frame, err = parse_frame_line(line)
            yield frame, line, err


def make_calibration() -> CalibrationData:
    """Create mixed-polarity calibration (some bent > straight, some bent < straight)."""
    return CalibrationData(
        fingers={
            "thumb": FingerCalibration(straight_value=1000.0, bent_value=2000.0),   # bent > straight
            "index": FingerCalibration(straight_value=3000.0, bent_value=1500.0),   # bent < straight
            "middle": FingerCalibration(straight_value=1200.0, bent_value=2400.0),  # bent > straight
            "ring": FingerCalibration(straight_value=2800.0, bent_value=1400.0),    # bent < straight
            "little": FingerCalibration(straight_value=1100.0, bent_value=2100.0),  # bent > straight
        },
        gyro_offsets={"gx": 10.0, "gy": -20.0, "gz": 5.0},
    )


def test_normalization_both_directions_and_states() -> None:
    # bent > straight
    assert normalize_finger(1000, 1000, 2000) == pytest.approx(0.0)
    assert normalize_finger(1500, 1000, 2000) == pytest.approx(0.5)
    assert normalize_finger(2000, 1000, 2000) == pytest.approx(1.0)

    # bent < straight
    assert normalize_finger(3000, 3000, 1500) == pytest.approx(0.0)
    assert normalize_finger(2250, 3000, 1500) == pytest.approx(0.5)
    assert normalize_finger(1500, 3000, 1500) == pytest.approx(1.0)

    assert classify_finger_state(0.0) == "STRAIGHT"
    assert classify_finger_state(0.32) == "STRAIGHT"
    assert classify_finger_state(0.33) == "HALF"
    assert classify_finger_state(0.66) == "HALF"
    assert classify_finger_state(0.67) == "BENT"


def test_calibration_retries_on_0_or_4095_and_saves(tmp_path: Path) -> None:
    calib_path = tmp_path / "calibration.json"
    # Attempt 1 (straight): has 0 on thumb -> rejected
    # Attempt 2 (straight): valid
    # Attempt 3 (bent): has 4095 on index -> rejected
    # Attempt 4 (bent): valid (with mixed sensor polarity!)
    # Attempt 5 (mpu): all zero -> rejected
    # Attempt 6 (mpu): valid
    stream = MultiAttemptStream(
        [
            ["0,3000,1200,2800,1100,100,200,16384,12,-18,6"],
            ["1000,3000,1200,2800,1100,100,200,16384,12,-18,6"] * 3,
            ["2000,4095,2400,1400,2100,100,200,16384,12,-18,6"],
            ["2000,1500,2400,1400,2100,100,200,16384,12,-18,6"] * 3,
            ["1000,3000,1200,2800,1100,0,0,0,0,0,0"],
            ["1000,3000,1200,2800,1100,0,0,16384,10,-20,5"] * 3,
        ]
    )

    calib = run_calibration(
        stream,
        output_path=calib_path,
        duration_sec=0.05,
        input_fn=lambda _msg: "",
    )
    loaded = load_calibration(calib_path)
    assert loaded.fingers["thumb"].straight_value == 1000.0
    assert loaded.fingers["thumb"].bent_value == 2000.0
    assert loaded.fingers["index"].straight_value == 3000.0
    assert loaded.fingers["index"].bent_value == 1500.0
    assert loaded.gyro_offsets == {"gx": 10.0, "gy": -20.0, "gz": 5.0}
    assert calib.fingers == loaded.fingers


def test_validation_rules_flex_and_mpu(caplog) -> None:
    # Use calibration with ADC headroom on both sides so norm=-1.0 / 2.0 boundaries
    # do not collide with ADC rail (0 / 4095) checks:
    # thumb: straight=1500, bent=2000 (range=500 -> valid raw in [1000, 2500])
    # index: straight=2500, bent=1800 (range=700 -> valid raw in [1100, 3200])
    calib = CalibrationData(
        fingers={
            "thumb": FingerCalibration(straight_value=1500.0, bent_value=2000.0),
            "index": FingerCalibration(straight_value=2500.0, bent_value=1800.0),
            "middle": FingerCalibration(straight_value=1200.0, bent_value=2400.0),
            "ring": FingerCalibration(straight_value=2800.0, bent_value=1400.0),
            "little": FingerCalibration(straight_value=1100.0, bent_value=2100.0),
        },
        gyro_offsets={"gx": 10.0, "gy": -20.0, "gz": 5.0},
    )
    stats = ValidationStats()

    # Valid frame: thumb=1750 (norm 0.5), index=2150 (norm 0.5), large valid MPU values
    # MPU values like 16384 or -15000 must NOT be rejected by flex range rule
    valid_line = "1750,2150,1800,2100,1600,16384,-15000,5000,20,-30,15"
    f_ok, err = parse_frame_line(valid_line, timestamp=1.0)
    assert err is None and f_ok is not None
    vf, causes = validate_and_calibrate_frame(f_ok, calib)
    assert vf is not None and causes == []
    assert vf.gx == pytest.approx(10.0)   # 20 - 10
    assert vf.gy == pytest.approx(-10.0)  # -30 - (-20)
    assert vf.gz == pytest.approx(10.0)   # 15 - 5
    stats.record_valid()

    # Boundary valid: thumb at norm=-1.0 (1000) and index at norm=2.0 (1100)
    boundary_line = "1000,1100,1800,2100,1600,100,200,16384,10,-20,5"
    f_bnd, _ = parse_frame_line(boundary_line, timestamp=1.1)
    vf_bnd, causes_bnd = validate_and_calibrate_frame(f_bnd, calib)
    assert vf_bnd is not None and causes_bnd == []

    bad_cases = [
        ("1750,0,1800,2100,1600,100,200,16384,10,-20,5", "flex:index:adc_rail_0"),
        ("4095,2150,1800,2100,1600,100,200,16384,10,-20,5", "flex:thumb:adc_rail_4095"),
        # thumb straight=1500, bent=2000, range=500 -> <1000 (norm<-1.0) or >2500 (norm>2.0) fails
        ("999,2150,1800,2100,1600,100,200,16384,10,-20,5", "flex:thumb:out_of_range"),
        ("2501,2150,1800,2100,1600,100,200,16384,10,-20,5", "flex:thumb:out_of_range"),
        # index straight=2500, bent=1800, range=700 -> >3200 (norm<-1.0) or <1100 (norm>2.0) fails
        ("1750,3201,1800,2100,1600,100,200,16384,10,-20,5", "flex:index:out_of_range"),
        ("1750,1099,1800,2100,1600,100,200,16384,10,-20,5", "flex:index:out_of_range"),
        # MPU failed I2C / NaN
        ("1750,2150,1800,2100,1600,nan,nan,nan,nan,nan,nan", "mpu:i2c_failed_or_nan"),
        # MPU all six 0
        ("1750,2150,1800,2100,1600,0,0,0,0,0,0", "mpu:all_zero"),
        # MPU saturated (-32768 and +32767/32768)
        ("1750,2150,1800,2100,1600,-32768,200,16384,10,-20,5", "mpu:saturated:ax"),
        ("1750,2150,1800,2100,1600,100,200,16384,10,-20,32768", "mpu:saturated:gz"),
    ]

    with caplog.at_level(logging.WARNING):
        for line, expected_cause in bad_cases:
            raw_f, err = parse_frame_line(line, timestamp=1.2)
            assert err is None and raw_f is not None
            vf_bad, causes_bad = validate_and_calibrate_frame(raw_f, calib)
            assert vf_bad is None
            assert expected_cause in causes_bad
            stats.record_discard(causes_bad, line)

    assert stats.valid_frames == 1
    assert stats.discarded_frames == len(bad_cases)
    summary = stats.format_summary()
    assert "discarded=10" in summary
    assert "flex:index:adc_rail_0" in summary
    assert "mpu:saturated:ax" in summary


def test_end_to_end_collect_train_and_predict(tmp_path: Path) -> None:
    calib = make_calibration()
    calib_path = tmp_path / "calibration.json"
    from gesture_vocalizer.calibration import save_calibration

    save_calibration(calib, calib_path)

    # Check live_finger_state runs cleanly on a mixed valid/invalid stream
    live_stream = IterableFrameStream(
        [
            "1000,3000,1200,2800,1100,100,200,16384,10,-20,5",
            "0,3000,1200,2800,1100,100,200,16384,10,-20,5",  # discarded
            "2000,1500,2400,1400,2100,100,200,16384,10,-20,5",
        ]
    )
    live_stats = run_live_finger_state(live_stream, calibration_path=calib_path)
    assert live_stats.valid_frames == 2
    assert live_stats.discarded_frames == 1

    # Validate label enforcement
    assert validate_label(" a ") == "A"
    with pytest.raises(ValueError):
        validate_label("AB")
    with pytest.raises(ValueError):
        validate_label("1")

    csv_path = tmp_path / "data.csv"
    # Collect letter A (60 valid frames + 2 invalid frames) at 50 Hz timestamps
    a_lines = ["1050,2950,1250,2750,1150,200,100,16300,12,-18,6"] * 60
    a_lines.insert(10, "1050,2950,1250,2750,1150,0,0,0,0,0,0")  # invalid MPU all zero
    a_lines.insert(25, "4095,2950,1250,2750,1150,200,100,16300,12,-18,6")  # invalid thumb 4095
    a_ts = [1000.0 + i * 0.02 for i in range(len(a_lines))]

    stats_a = collect_gesture_data(
        IterableFrameStream(a_lines, timestamps=a_ts),
        label="A",
        calibration_path=calib_path,
        output_csv=csv_path,
        duration_sec=5.0,
        wait_for_enter=False,
    )
    assert stats_a.valid_frames == 60
    assert stats_a.discarded_frames == 2

    # Collect letter B (60 valid frames, appended to same data.csv)
    b_lines = ["1950,1550,2350,1450,2050,-3000,5000,14000,50,-50,30"] * 60
    b_ts = [2000.0 + i * 0.02 for i in range(len(b_lines))]
    stats_b = collect_gesture_data(
        IterableFrameStream(b_lines, timestamps=b_ts),
        label="B",
        calibration_path=calib_path,
        output_csv=csv_path,
        duration_sec=5.0,
        wait_for_enter=False,
    )
    assert stats_b.valid_frames == 60

    df = pd.read_csv(csv_path)
    assert list(df.columns) == CSV_COLUMNS
    assert len(df) == 120
    assert set(df["label"].unique()) == {"A", "B"}

    # Train Random Forest
    model_path = tmp_path / "model.pkl"
    results = train_and_evaluate(
        data_path=csv_path,
        model_path=model_path,
        window_size=20,
        window_stride=5,
    )
    assert model_path.exists()
    assert results["overall_accuracy"] == pytest.approx(1.0)
    assert results["labels"] == ["A", "B"]

    # Live prediction (disable audio hardware in headless test, verify StabilityTracker)
    pred_lines = (
        ["1050,2950,1250,2750,1150,200,100,16300,12,-18,6"] * 45
        + ["1950,1550,2350,1450,2050,-3000,5000,14000,50,-50,30"] * 45
    )
    pred_ts = [3000.0 + i * 0.02 for i in range(len(pred_lines))]
    pred_stats = run_live_prediction(
        IterableFrameStream(pred_lines, timestamps=pred_ts),
        calibration_path=calib_path,
        model_path=model_path,
        stability_windows=5,
        disable_speech=True,
    )
    assert pred_stats.valid_frames == 90
    assert pred_stats.discarded_frames == 0


def test_stability_tracker_speaks_only_on_change_after_5_windows() -> None:
    tracker = StabilityTracker(stability_windows=5)
    spoken: list[str] = []

    # 4 windows of A -> should not speak yet
    for _ in range(4):
        should, _ = tracker.update("A")
        assert not should

    # 5th window of A -> speaks A
    should, cnt = tracker.update("A")
    assert should and cnt == 5
    spoken.append("A")

    # Holding A for more windows -> does NOT repeat A
    for _ in range(4):
        should, _ = tracker.update("A")
        assert not should

    # Single-window glitch to B then back to A -> does NOT speak B or repeat A
    assert tracker.update("B") == (False, 1)
    for _ in range(6):
        should, _ = tracker.update("A")
        assert not should

    # Transition to B for 5 windows -> speaks B
    for _ in range(4):
        should, _ = tracker.update("B")
        assert not should
    should, cnt = tracker.update("B")
    assert should and cnt == 5
    spoken.append("B")

    assert spoken == ["A", "B"]


def test_window_extraction_never_crosses_label_or_gap() -> None:
    cols = ["timestamp", "label", "norm_thumb", "norm_index", "norm_middle",
            "norm_ring", "norm_little", "ax", "ay", "az", "gx", "gy", "gz"]
    # 15 frames of A, then 15 frames of B -> with window_size=20, 0 windows should form!
    rows = []
    for i in range(15):
        rows.append([1.0 + i * 0.02, "A", 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 16384, 0, 0, 0])
    for i in range(15):
        rows.append([1.3 + i * 0.02, "B", 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0, 16384, 0, 0, 0])
    df = pd.DataFrame(rows, columns=cols)
    X, y = build_windows_from_dataframe(df, window_size=20, window_stride=5)
    assert len(X) == 0 and len(y) == 0

    # Verify single window feature vector shape is 59
    feats = extract_window_features(np.zeros((20, 11)))
    assert feats.shape == (59,)
