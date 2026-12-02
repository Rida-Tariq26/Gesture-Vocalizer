#include <Wire.h>
#include <BluetoothSerial.h>

#if !defined(CONFIG_BT_ENABLED) || !defined(CONFIG_BLUEDROID_ENABLED)
#error Bluetooth Classic is not enabled! Please enable Bluetooth in ESP32 board config.
#endif

// ============================================================================
// HARDWARE CONFIGURATION
// ============================================================================

struct FlexSensorConfig {
  const char* name;
  uint8_t pin;
};

// ADC1 pins (12-bit, 0-4095) kept in one config array:
// Thumb=GPIO33, Index=GPIO32, Middle=GPIO34, Ring=GPIO35, Little=GPIO36
constexpr uint8_t NUM_FINGERS = 5;
const FlexSensorConfig FLEX_SENSORS[NUM_FINGERS] = {
  {"thumb",  33},
  {"index",  32},
  {"middle", 34},
  {"ring",   35},
  {"little", 36}
};

// I2C pins for MPU6050 / GY-521
constexpr uint8_t I2C_SDA_PIN = 21;
constexpr uint8_t I2C_SCL_PIN = 22;
constexpr uint32_t I2C_CLOCK_HZ = 100000;  // 100 kHz for reliable glove wiring

// MPU6050 I2C registers and configuration
constexpr uint8_t MPU6050_ADDR       = 0x68;
constexpr uint8_t MPU_REG_SMPLRT_DIV = 0x19;
constexpr uint8_t MPU_REG_CONFIG     = 0x1A;
constexpr uint8_t MPU_REG_GYRO_CFG   = 0x1B;
constexpr uint8_t MPU_REG_ACCEL_CFG  = 0x1C;
constexpr uint8_t MPU_REG_ACCEL_XOUT = 0x3B;
constexpr uint8_t MPU_REG_PWR_MGMT_1 = 0x6B;
constexpr uint8_t MPU_REG_WHO_AM_I   = 0x75;

// Streaming parameters (~50 Hz)
constexpr char BT_DEVICE_NAME[] = "GestureVocalizer";
constexpr uint32_t USB_BAUD_RATE = 115200;
constexpr unsigned long FRAME_INTERVAL_MS = 20;  // 50 Hz
constexpr unsigned long MPU_RETRY_INTERVAL_MS = 1000;

BluetoothSerial SerialBT;

unsigned long lastFrameMs = 0;
unsigned long lastMpuRetryMs = 0;
bool mpuReady = false;

// ============================================================================
// MPU6050 HELPERS (Direct Wire I2C)
// ============================================================================

bool writeMPURegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission(true) == 0;
}

bool initMPU6050() {
  // Wake MPU6050 from sleep
  if (!writeMPURegister(MPU_REG_PWR_MGMT_1, 0x00)) {
    return false;
  }
  delay(50);

  // Sample rate = 1 kHz / (1 + 19) = 50 Hz (with DLPF enabled)
  if (!writeMPURegister(MPU_REG_SMPLRT_DIV, 0x13)) {
    return false;
  }

  // DLPF config: ~44 Hz accel / ~42 Hz gyro bandwidth
  if (!writeMPURegister(MPU_REG_CONFIG, 0x03)) {
    return false;
  }

  // Gyroscope full-scale range: +/- 250 deg/s (FS_SEL = 0)
  if (!writeMPURegister(MPU_REG_GYRO_CFG, 0x00)) {
    return false;
  }

  // Accelerometer full-scale range: +/- 2g (AFS_SEL = 0)
  if (!writeMPURegister(MPU_REG_ACCEL_CFG, 0x00)) {
    return false;
  }

  // Verify device responds on WHO_AM_I register
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(MPU_REG_WHO_AM_I);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  uint8_t received = Wire.requestFrom(MPU6050_ADDR, (uint8_t)1, (uint8_t)true);
  if (received != 1) {
    return false;
  }
  (void)Wire.read();
  return true;
}

bool readMPU6050Raw(int16_t& ax, int16_t& ay, int16_t& az,
                    int16_t& gx, int16_t& gy, int16_t& gz) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(MPU_REG_ACCEL_XOUT);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  constexpr uint8_t BYTES_TO_READ = 14;
  uint8_t received = Wire.requestFrom(MPU6050_ADDR, BYTES_TO_READ, (uint8_t)true);
  if (received != BYTES_TO_READ) {
    return false;
  }

  uint8_t buf[BYTES_TO_READ];
  for (uint8_t i = 0; i < BYTES_TO_READ; i++) {
    if (!Wire.available()) {
      return false;
    }
    buf[i] = Wire.read();
  }

  ax = (int16_t)((buf[0] << 8) | buf[1]);
  ay = (int16_t)((buf[2] << 8) | buf[3]);
  az = (int16_t)((buf[4] << 8) | buf[5]);
  // Bytes 6..7 are temperature (unused)
  gx = (int16_t)((buf[8] << 8) | buf[9]);
  gy = (int16_t)((buf[10] << 8) | buf[11]);
  gz = (int16_t)((buf[12] << 8) | buf[13]);

  return true;
}

// ============================================================================
// ARDUINO SETUP & LOOP
// ============================================================================

void setup() {
  Serial.begin(USB_BAUD_RATE);

  // Configure 12-bit ADC1 resolution (0-4095) across full ~3.3V divider range
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);
  for (uint8_t i = 0; i < NUM_FINGERS; i++) {
    pinMode(FLEX_SENSORS[i].pin, INPUT);
  }

  // Initialize I2C and MPU6050
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(I2C_CLOCK_HZ);
  mpuReady = initMPU6050();

  // Start Bluetooth Classic SPP
  SerialBT.begin(BT_DEVICE_NAME);

  lastFrameMs = millis();
  lastMpuRetryMs = millis();
}

void loop() {
  const unsigned long now = millis();
  if (now - lastFrameMs < FRAME_INTERVAL_MS) {
    return;
  }
  lastFrameMs += FRAME_INTERVAL_MS;

  // Catch up cleanly if loop was delayed significantly
  if (now - lastFrameMs > FRAME_INTERVAL_MS * 4) {
    lastFrameMs = now;
  }

  // Read 5 raw flex ADC values (0-4095)
  uint16_t flexRaw[NUM_FINGERS];
  for (uint8_t i = 0; i < NUM_FINGERS; i++) {
    flexRaw[i] = analogRead(FLEX_SENSORS[i].pin);
  }

  // Read MPU6050 raw 6-axis values; attempt periodic recovery if disconnected
  int16_t ax = 0, ay = 0, az = 0, gx = 0, gy = 0, gz = 0;
  bool mpuOk = false;

  if (!mpuReady) {
    if (now - lastMpuRetryMs >= MPU_RETRY_INTERVAL_MS) {
      lastMpuRetryMs = now;
      mpuReady = initMPU6050();
    }
  }

  if (mpuReady) {
    mpuOk = readMPU6050Raw(ax, ay, az, gx, gy, gz);
    if (!mpuOk) {
      mpuReady = false;
      lastMpuRetryMs = now;
    }
  }

  // Format one CSV line per frame:
  // thumb,index,middle,ring,little,ax,ay,az,gx,gy,gz
  // On failed I2C read, stream nan for MPU axes so computer validation discards the frame.
  char lineBuf[96];
  if (mpuOk) {
    snprintf(lineBuf, sizeof(lineBuf),
             "%u,%u,%u,%u,%u,%d,%d,%d,%d,%d,%d",
             flexRaw[0], flexRaw[1], flexRaw[2], flexRaw[3], flexRaw[4],
             ax, ay, az, gx, gy, gz);
  } else {
    snprintf(lineBuf, sizeof(lineBuf),
             "%u,%u,%u,%u,%u,nan,nan,nan,nan,nan,nan",
             flexRaw[0], flexRaw[1], flexRaw[2], flexRaw[3], flexRaw[4]);
  }

  // Stream over Bluetooth Classic (and mirror to USB Serial for wired debugging)
  if (SerialBT.hasClient()) {
    SerialBT.println(lineBuf);
  }
  Serial.println(lineBuf);
}
