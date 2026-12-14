/*
 * HelpWord ESP32 Inference & Serial Bridge Firmware (Arduino / TensorFlow Lite Micro)
 *
 * Deployment Stage Status:
 *   - Source scaffold only; no physical board validation has been performed.
 *   - Serial commands can drive the local buzzer + status LED when flashed,
 *     but the firmware/bridge path has not been tested on hardware.
 *   - TFLite Micro setup currently allocates the model only. Audio buffering,
 *     matching MFCC extraction, inference invocation, and class decisions are
 *     not implemented. It is not standalone emergency detection.
 *
 * NOTE: Compile and flash verification requires a physical ESP32 board and
 * Arduino IDE / PlatformIO toolchain; do not assume hardware execution without
 * flashing and testing on the target board.
 */

#include <Arduino.h>
#include <driver/i2s.h>

// Uncomment when helpword_model_data.h and TFLite Micro library are installed in sketch:
// #define ENABLE_ON_DEVICE_TFLM
#ifdef ENABLE_ON_DEVICE_TFLM
#include "helpword_model_data.h"
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#endif

// Hardware pin configuration (adjust for your ESP32 wiring)
constexpr int PIN_BUZZER = 25;
constexpr int PIN_ALERT_LED = 2;
constexpr int PIN_RESET_BUTTON = 0;

// I2S Microphone pins (INMP441 example)
constexpr int I2S_WS = 15;
constexpr int I2S_SD = 32;
constexpr int I2S_SCK = 14;
constexpr i2s_port_t I2S_PORT = I2S_NUM_0;
constexpr int SAMPLE_RATE = 16000;
constexpr int WINDOW_SAMPLES = 16000;

bool emergencyActive = false;
unsigned long lastAlarmToggleMs = 0;
bool alarmPhase = false;
String serialBuffer = "";

#ifdef ENABLE_ON_DEVICE_TFLM
constexpr int kTensorArenaSize = 96 * 1024;
uint8_t tensorArena[kTensorArenaSize];
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* modelInput = nullptr;
TfLiteTensor* modelOutput = nullptr;
#endif

void triggerLocalAlarm(const char* source) {
  emergencyActive = true;
  digitalWrite(PIN_ALERT_LED, HIGH);
  Serial.print("{\"event\":\"ALARM_ACTIVE\",\"source\":\"");
  Serial.print(source);
  Serial.println("\"}");
}

void resetLocalAlarm() {
  emergencyActive = false;
  alarmPhase = false;
  noTone(PIN_BUZZER);
  digitalWrite(PIN_ALERT_LED, LOW);
  Serial.println("{\"event\":\"ALARM_RESET\"}");
}

void handleSerialCommand(const String& cmd) {
  String clean = cmd;
  clean.trim();
  if (clean.length() == 0) return;

  if (clean == "PING") {
    Serial.println("{\"event\":\"PONG\",\"device\":\"HELPWORD_ESP32\",\"status\":\"OK\"}");
  } else if (clean.startsWith("ALERT")) {
    triggerLocalAlarm("LAPTOP_SERIAL");
  } else if (clean == "TEST_ALARM") {
    triggerLocalAlarm("TEST_ALARM");
  } else if (clean == "RESET") {
    resetLocalAlarm();
  } else if (clean == "STATUS") {
    Serial.print("{\"event\":\"STATUS\",\"emergency_active\":");
    Serial.print(emergencyActive ? "true" : "false");
    Serial.println("}");
  } else {
    Serial.print("{\"event\":\"UNKNOWN_CMD\",\"cmd\":\"");
    Serial.print(clean);
    Serial.println("\"}");
  }
}

void setupI2SMicrophone() {
  const i2s_config_t i2s_config = {
      .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
      .sample_rate = SAMPLE_RATE,
      .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
      .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
      .communication_format = I2S_COMM_FORMAT_STAND_I2S,
      .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
      .dma_buf_count = 4,
      .dma_buf_len = 512,
      .use_apll = false,
      .tx_desc_auto_clear = false,
      .fixed_mclk = 0};

  const i2s_pin_config_t pin_config = {
      .bck_io_num = I2S_SCK,
      .ws_io_num = I2S_WS,
      .data_out_num = I2S_PIN_NO_CHANGE,
      .data_in_num = I2S_SD};

  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_ALERT_LED, OUTPUT);
  pinMode(PIN_RESET_BUTTON, INPUT_PULLUP);
  digitalWrite(PIN_ALERT_LED, LOW);

  setupI2SMicrophone();

#ifdef ENABLE_ON_DEVICE_TFLM
  static tflite::MicroErrorReporter microErrorReporter;
  const tflite::Model* model = tflite::GetModel(g_helpword_model_data);
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter staticInterpreter(
      model, resolver, tensorArena, kTensorArenaSize, &microErrorReporter);
  interpreter = &staticInterpreter;
  if (interpreter->AllocateTensors() == kTfLiteOk) {
    modelInput = interpreter->input(0);
    modelOutput = interpreter->output(0);
    Serial.println("{\"event\":\"TFLM_READY\"}");
  } else {
    Serial.println("{\"event\":\"TFLM_ALLOC_FAILED\"}");
  }
#endif

  Serial.println("{\"event\":\"BOOT_COMPLETE\",\"mode\":\"SERIAL_BRIDGE_READY\"}");
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      handleSerialCommand(serialBuffer);
      serialBuffer = "";
    } else if (c != '\r') {
      serialBuffer += c;
    }
  }

  // Hardware manual reset button (active LOW)
  if (digitalRead(PIN_RESET_BUTTON) == LOW && emergencyActive) {
    delay(40);
    if (digitalRead(PIN_RESET_BUTTON) == LOW) {
      resetLocalAlarm();
    }
  }

  // Non-blocking alternating alarm siren
  if (emergencyActive) {
    unsigned long now = millis();
    if (now - lastAlarmToggleMs >= 350) {
      lastAlarmToggleMs = now;
      alarmPhase = !alarmPhase;
      tone(PIN_BUZZER, alarmPhase ? 1800 : 1200);
    }
  }
}
