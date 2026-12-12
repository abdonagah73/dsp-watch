/*
 * Guardian — ESP32 + MPU6050 Wearable Sensor Firmware
 *
 * Streams 6-axis motion data over USB Serial at 50 Hz (20 ms interval) in CSV format:
 *   ax,ay,az,gx,gy,gz
 * Units match the Python ML training pipeline (UCI HAR + SisFall @ 50 Hz):
 *   - Accelerometer (ax, ay, az): g (earth gravity, range +/-8g)
 *   - Gyroscope     (gx, gy, gz): rad/s (range +/-1000 deg/s converted to rad/s)
 *
 * Wiring (ESP32 DevKit v1 -> GY-521 / MPU6050):
 *   3.3V   -> VCC
 *   GND    -> GND
 *   GPIO22 -> SCL
 *   GPIO21 -> SDA
 *   GND    -> AD0 (optional, sets I2C address 0x68; 3.3V sets 0x69)
 */

#include <Wire.h>

// Optional future Wi-Fi transport extension point (set to 1 and implement sendOverWifi)
#define ENABLE_WIFI 0

static const int PIN_SDA = 21;
static const int PIN_SCL = 22;
static const unsigned long SERIAL_BAUD = 115200;
static const unsigned long SAMPLE_INTERVAL_US = 20000UL; // 50 Hz exact

// MPU6050 Register Map
static const uint8_t REG_SMPLRT_DIV   = 0x19;
static const uint8_t REG_CONFIG       = 0x1A;
static const uint8_t REG_GYRO_CONFIG  = 0x1B;
static const uint8_t REG_ACCEL_CONFIG = 0x1C;
static const uint8_t REG_ACCEL_XOUT_H = 0x3B;
static const uint8_t REG_PWR_MGMT_1   = 0x6B;
static const uint8_t REG_WHO_AM_I     = 0x75;

// Scale factors matching configured +/-8g and +/-1000 deg/s ranges
static const float ACCEL_LSB_PER_G     = 4096.0f;
static const float GYRO_LSB_PER_DEG_S  = 32.8f;
static const float DEG_TO_RAD_FACTOR   = 0.017453292519943295f;

uint8_t mpuAddress = 0x68;
bool sensorReady = false;
unsigned long lastSampleUs = 0;
unsigned long lastErrPrintMs = 0;

bool writeRegister(uint8_t addr, uint8_t reg, uint8_t value) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(value);
  return (Wire.endTransmission() == 0);
}

bool readWhoAmI(uint8_t addr, uint8_t &whoAmI) {
  Wire.beginTransmission(addr);
  Wire.write(REG_WHO_AM_I);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  uint8_t received = Wire.requestFrom((int)addr, 1, (int)true);
  if (received != 1) {
    return false;
  }
  whoAmI = Wire.read();
  return true;
}

bool initMPU6050() {
  uint8_t candidates[2] = {0x68, 0x69};
  bool found = false;

  for (int i = 0; i < 2; i++) {
    uint8_t id = 0;
    if (readWhoAmI(candidates[i], id) && (id == 0x68 || id == 0x69 || id == 0x70)) {
      mpuAddress = candidates[i];
      found = true;
      break;
    }
  }

  if (!found) {
    return false;
  }

  // Wake up MPU6050 (clear sleep bit)
  if (!writeRegister(mpuAddress, REG_PWR_MGMT_1, 0x00)) return false;
  delay(50);

  // Digital Low-Pass Filter ~21 Hz (anti-aliasing for 50 Hz sampling)
  if (!writeRegister(mpuAddress, REG_CONFIG, 0x04)) return false;

  // Gyroscope full-scale range +/-1000 deg/s (FS_SEL = 2 -> 0x10)
  if (!writeRegister(mpuAddress, REG_GYRO_CONFIG, 0x10)) return false;

  // Accelerometer full-scale range +/-8g (AFS_SEL = 2 -> 0x10)
  if (!writeRegister(mpuAddress, REG_ACCEL_CONFIG, 0x10)) return false;

  // Internal 1 kHz / (1 + 19) = 50 Hz
  if (!writeRegister(mpuAddress, REG_SMPLRT_DIV, 19)) return false;

  return true;
}

bool readMPU6050(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  Wire.beginTransmission(mpuAddress);
  Wire.write(REG_ACCEL_XOUT_H);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  uint8_t count = Wire.requestFrom((int)mpuAddress, 14, (int)true);
  if (count != 14) {
    return false;
  }

  int16_t rawAx   = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawAy   = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawAz   = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawTemp = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawGx   = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawGy   = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rawGz   = (int16_t)((Wire.read() << 8) | Wire.read());
  (void)rawTemp;

  ax = (float)rawAx / ACCEL_LSB_PER_G;
  ay = (float)rawAy / ACCEL_LSB_PER_G;
  az = (float)rawAz / ACCEL_LSB_PER_G;

  gx = ((float)rawGx / GYRO_LSB_PER_DEG_S) * DEG_TO_RAD_FACTOR;
  gy = ((float)rawGy / GYRO_LSB_PER_DEG_S) * DEG_TO_RAD_FACTOR;
  gz = ((float)rawGz / GYRO_LSB_PER_DEG_S) * DEG_TO_RAD_FACTOR;

  return true;
}

void sendSensorReading(float ax, float ay, float az, float gx, float gy, float gz) {
  // Primary transport: USB Serial CSV
  Serial.print(ax, 4);
  Serial.print(',');
  Serial.print(ay, 4);
  Serial.print(',');
  Serial.print(az, 4);
  Serial.print(',');
  Serial.print(gx, 4);
  Serial.print(',');
  Serial.print(gy, 4);
  Serial.print(',');
  Serial.println(gz, 4);

#if ENABLE_WIFI
  // Future Wi-Fi HTTP POST / WebSocket frame hook:
  // postReadingOverWifi(ax, ay, az, gx, gy, gz);
#endif
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(300);

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);

  sensorReady = initMPU6050();
  if (sensorReady) {
    Serial.print("INFO,MPU6050_READY,ADDR=0x");
    Serial.println(mpuAddress, HEX);
    Serial.println("ax,ay,az,gx,gy,gz");
  } else {
    Serial.println("ERR,MPU6050_INIT_FAILED");
  }

  lastSampleUs = micros();
}

void loop() {
  unsigned long nowUs = micros();
  if ((unsigned long)(nowUs - lastSampleUs) < SAMPLE_INTERVAL_US) {
    return;
  }
  lastSampleUs += SAMPLE_INTERVAL_US;

  // Catch up cleanly if loop fell behind by > 5 intervals
  if ((unsigned long)(micros() - lastSampleUs) > SAMPLE_INTERVAL_US * 5UL) {
    lastSampleUs = micros();
  }

  if (!sensorReady) {
    unsigned long nowMs = millis();
    if (nowMs - lastErrPrintMs >= 1000UL) {
      lastErrPrintMs = nowMs;
      Serial.println("ERR,MPU6050_DISCONNECTED");
      sensorReady = initMPU6050();
      if (sensorReady) {
        Serial.print("INFO,MPU6050_RECOVERED,ADDR=0x");
        Serial.println(mpuAddress, HEX);
      }
    }
    return;
  }

  float ax, ay, az, gx, gy, gz;
  if (readMPU6050(ax, ay, az, gx, gy, gz)) {
    sendSensorReading(ax, ay, az, gx, gy, gz);
  } else {
    sensorReady = false;
    lastErrPrintMs = 0;
  }
}
