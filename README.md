# Gesture Vocalizer Glove

ESP32-WROOM (30-pin DevKit) + 5 flex sensors + MPU6050/GY-521 streaming over Bluetooth Classic SPP to a Python calibration, data collection, Random Forest training, and `pyttsx3` live speech pipeline.

## Hardware Mapping

| Component | ESP32 Pin | Notes |
|---|---|---|
| Thumb flex | `GPIO33` | ADC1 (12-bit, 0–4095) |
| Index flex | `GPIO32` | ADC1 (12-bit, 0–4095) |
| Middle flex | `GPIO34` | ADC1 (12-bit, input-only) |
| Ring flex | `GPIO35` | ADC1 (12-bit, input-only) |
| Little flex | `GPIO36` | ADC1 (12-bit, input-only) |
| MPU6050 SDA | `GPIO21` | I2C (±2g accel, ±250°/s gyro) |
| MPU6050 SCL | `GPIO22` | I2C (100 kHz) |

## Setup

1. Flash `esp32/gesture_glove/gesture_glove.ino` to your ESP32-WROOM DevKit via Arduino IDE.
2. Pair your computer with the Bluetooth device named **`GestureVocalizer`** and note its outgoing COM port (e.g., `COM5`), or connect via USB.
3. Install Python dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```

## Workflow

1. **Calibrate** (saves `calibration.json`):
   ```powershell
   python calibrate.py --port COM5
   ```
2. **Verify Live Finger State** (`STRAIGHT` / `HALF` / `BENT`):
   ```powershell
   python live_finger_state.py --port COM5
   ```
3. **Collect Gesture Data** (records 25s per letter, appends to `data.csv`):
   ```powershell
   python collect_data.py --port COM5 --label A
   python collect_data.py --port COM5 --label B
   ```
4. **Train Model** (stratified split, Random Forest, saves `model.pkl`):
   ```powershell
   python train_model.py
   ```
   Re-run `train_model.py` after adding each new letter to `data.csv`.
5. **Live Prediction + Speech** (`pyttsx3`, speaks on change after 5 stable windows):
   ```powershell
   python predict_live.py --port COM5
   ```
