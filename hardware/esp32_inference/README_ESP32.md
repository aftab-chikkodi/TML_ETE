# HelpWord ESP32 Deployment Guide

This directory contains host-generated artifacts and an **unvalidated firmware scaffold**:

- `helpword_esp32.ino` — Arduino sketch scaffold for UART alarm commands, I2S setup, and optional TFLite Micro model allocation.
- `helpword_model_data.h` — Auto-generated C byte array of the INT8 quantized TFLite model (produced by `python -m src.tflite_export`).

**Hardware status:** Model conversion and operator inspection were run on the development PC. No ESP32 compile, flash, UART, microphone, latency, or on-device inference test has been completed. The TFLM section only allocates the model; audio buffering, the matching MFCC frontend, inference invocation, and three-class decisions remain unimplemented.

## Wiring (INMP441 I2S Microphone + Buzzer + Reset Button)

| Signal | ESP32 GPIO |
| :--- | :--- |
| INMP441 `WS` (LRCLK) | GPIO 15 |
| INMP441 `SCK` (BCLK) | GPIO 14 |
| INMP441 `SD` (DOUT) | GPIO 32 |
| INMP441 `VDD` / `GND` / `L/R` | 3.3V / GND / GND (Left channel) |
| Active/Passive Buzzer | GPIO 25 |
| Alert LED | GPIO 2 (on-board LED on most DevKitC boards) |
| Manual Reset Pushbutton | GPIO 0 (BOOT button, active LOW) |

## Deployment Stages

1. **Serial Bridge (not hardware-validated):**
   Compile and flash the sketch without `ENABLE_ON_DEVICE_TFLM`, then verify `PING`, `TEST_ALARM`, and `RESET` over USB using `hardware/serial_bridge.py` or the dashboard. The source path is present but has not been tested on a physical board. This uses laptop-side inference (if connected), not standalone ESP32 detection.

2. **Standalone inference (not implemented):**
   - Generate `helpword_model_data.h` via `python -m src.tflite_export` and choose a supported board/library.
   - Implement audio buffering and a fixed-point 40-coefficient MFCC frontend matching `config/settings.py` (`16 kHz`, `n_fft=512`, `win_length=400`, `hop_length=160`), then invoke the model and gate its class scores.
   - Measure tensor arena use and real-time latency on target silicon before describing this path as deployed.
