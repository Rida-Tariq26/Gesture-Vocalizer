"""Shared constants and configuration for the Gesture Vocalizer."""

from pathlib import Path

FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")
MPU_AXES: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")
GYRO_AXES: tuple[str, ...] = ("gx", "gy", "gz")

# Flex ADC bounds (12-bit ADC1: 0-4095)
ADC_MIN: int = 0
ADC_MAX: int = 4095

# Normalized flex thresholds for STRAIGHT / HALF / BENT
DEFAULT_STRAIGHT_THRESHOLD: float = 0.33
DEFAULT_BENT_THRESHOLD: float = 0.66

# Allowed normalized flex range before discarding: [-1.0, 2.0]
# (discard if more than |bent - straight| beyond straight or bent)
NORM_MIN_VALID: float = -1.0
NORM_MAX_VALID: float = 2.0

# MPU6050 raw 16-bit saturation bounds (+/-32768; int16 max is 32767)
MPU_SAT_NEG: int = -32768
MPU_SAT_POS: int = 32767

# Windowing & live speech stability
DEFAULT_WINDOW_SIZE: int = 20        # ~0.4 s at 50 Hz
DEFAULT_WINDOW_STRIDE: int = 5       # ~0.1 s step at 50 Hz
DEFAULT_STABILITY_WINDOWS: int = 5   # ~0.5 s stable before speaking
MAX_FRAME_GAP_SEC: float = 1.0       # Split segments / reset live window on long gap

# Default file paths & serial settings
DEFAULT_CALIBRATION_PATH: Path = Path("calibration.json")
DEFAULT_DATA_PATH: Path = Path("data.csv")
DEFAULT_MODEL_PATH: Path = Path("model.pkl")
DEFAULT_BAUD_RATE: int = 115200
DEFAULT_SAMPLE_RATE_HZ: float = 50.0
DEFAULT_CALIBRATION_DURATION_SEC: float = 2.0
DEFAULT_COLLECTION_DURATION_SEC: float = 25.0

# CSV columns for data.csv
CSV_COLUMNS: list[str] = (
    ["timestamp", "label"]
    + [f"raw_{name}" for name in FINGER_NAMES]
    + [f"norm_{name}" for name in FINGER_NAMES]
    + [f"state_{name}" for name in FINGER_NAMES]
    + list(MPU_AXES)
)
