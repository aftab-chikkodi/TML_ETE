# HelpWord Architecture, Viva & Demonstration Guide

## 1. Module-by-Module Reference

| Module | Responsibility |
| :--- | :--- |
| [app.py](../app.py) | Unified HelpWord 2.0 entrypoint launching the mobile-responsive dashboard. |
| `core/` (`audio_processing`, `feature_extraction`, `inference`, `decision_engine`) | Canonical 16 kHz MFCC pipeline, Keras/TFLite inference, and temporal safety gatekeeper. |
| `devices/` (`laptop`, `mobile`, `esp32`, `compatibility`) | Device adapters + live compatibility matrix distinguishing local, host-inferred browser, and ESP32 readiness. |
| `services/` (`alarm`, `notifications`, `event_logger`) | Offline dual-tone siren, opt-in delivery-tracked alerts, and SQLite repository (`device_id` aware). |
| [config/settings.py](../config/settings.py) | Central dataclasses for paths, 16 kHz audio/MFCC settings, dataset splits, training hyperparameters, decision thresholds, and env-backed notification flags. |
| [src/audio_capture.py](../src/audio_capture.py) | `sounddevice` device discovery, validation, synchronous clip recording, non-blocking `AudioStreamCapture` queue, and WAV chunk simulator. |
| [src/preprocessing.py](../src/preprocessing.py) | Canonical waveform loader, mono/16 kHz standardization, DC removal, peak normalization, 40-coeff MFCC + CMVN, and waveform/MFCC/spectrogram plots. |
| [src/dataset_loader.py](../src/dataset_loader.py) | Public `mini_speech_commands` downloader, audio validation, SHA-256 deduplication, speaker-independent splitting, train-only augmentation, and summary generation. |
| [src/record_dataset.py](../src/record_dataset.py) | Interactive CLI utility for consenting speakers to record `BACHAAO`, `BACKGROUND`, and ambient `NOISE` clips. |
| [src/model.py](../src/model.py) | Lightweight 3-block 2D CNN (`HelpWordCNN`) and metadata serialization; host TFLite export exists, embedded inference is not implemented. |
| [src/train.py](../src/train.py) | Balanced class-weighted training with EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, and training plots. |
| [src/evaluate.py](../src/evaluate.py) | Held-out test accuracy, precision, recall, F1, confusion matrix, single-window latency, and scenario evaluation helper. |
| [src/decision_engine.py](../src/decision_engine.py) | Stateful temporal validator enforcing monitoring state, RMS energy gate, confidence threshold, class margin, consecutive hits, cooldown, and manual reset. |
| [src/emergency_response.py](../src/emergency_response.py) | Offline dual-tone siren generator (`LocalAlarmPlayer`) and async notification + SQLite coordinator. |
| [src/notifications.py](../src/notifications.py) | Opt-in adapters (`LaptopWebhookAdapter`, `ESP32WiFiAdapter`, `GSMSMSAdapter`) with dry-run mode, duplicate suppression, and honest delivery state tracking. |
| [src/database.py](../src/database.py) | Thread-safe SQLite repository storing emergency events, detection metadata, notification history, and persistent settings. |
| [src/inference.py](../src/inference.py) | `HelpWordPredictor` (Keras/TFLite) and `RealtimeInferencePipeline` sliding-window consumer thread. |
| [src/tflite_export.py](../src/tflite_export.py) | Float32 & INT8 quantization, TFLM op compatibility audit, agreement check, and `helpword_model_data.h` C header export. |
| [hardware/serial_bridge.py](../hardware/serial_bridge.py) | `pyserial` UART bridge between laptop pipeline and ESP32 firmware. |
| [hardware/esp32_inference/helpword_esp32.ino](../hardware/esp32_inference/helpword_esp32.ino) | Unvalidated Arduino/ESP32 scaffold; TFLite Micro model allocation exists, but MFCC extraction and inference invocation do not. |
| [dashboard/app.py](../dashboard/app.py) | Dark-mode Streamlit safety monitoring console. |

---

## 2. Live Demonstration Script (5-Minute Walkthrough)

1. **Privacy & Architecture Intro (45s):**
   - For local-only use, launch `.\run_dashboard.bat`. For a same-LAN phone, set `$env:HELPWORD_BIND_ADDRESS` to the laptop's private IPv4 address (from `ipconfig`) before launching; allow port 8501 only on the Windows Private firewall profile. The server has no authentication; do not bind to `0.0.0.0` or port-forward it. Browser microphone access requires HTTPS or localhost.
   - Point out the header statuses and explain that audio is only captured when explicitly started, and raw conversations are not stored.
2. **Dataset & Training Verification (60s):**
   - Open **Data and Training** and show validated originals: 20 `BACHAAO`, 100 `BACKGROUND`, and 100 `NOISE`. One additional silent BACHAAO WAV is excluded.
   - Open **Test Results** to show the confusion matrix, per-class results, false-activation check, training graphs, and host-generated INT8 TFLite footprint.
3. **Simulation & Decision Demo (90s):**
   - On **Live**, upload a `BACKGROUND` or `NOISE` clip and select **Check Sound**. Inspect the result; model predictions are imperfect.
   - Use **Test Alert** to demonstrate the local alarm and saved event. Do not promise that a Bachao recording will activate: current held-out Bachao recall is only 1/3.
   - Click **Manual Reset** to silence the alarm immediately and clear the active lock.
4. **Offline & Audit Trail Demo (45s):**
   - With internet unavailable, use **Test Alert** to show that the local alarm works without the message service.
   - Open **History** to inspect the saved alert, sound checks, and `SIMULATED_TEST` / `DISABLED` message records.
5. **ESP32 Edge Path (30s):**
   - Show `hardware/esp32_inference/helpword_esp32.ino` and `tflite_conversion_report.json`: INT8 conversion/operator inspection was host-side; physical ESP32 execution and standalone inference are pending.

---

## 3. Postgraduate Viva Q&A Preparation

- **Q1: Why use 40 MFCCs instead of raw waveforms?**
  Raw 16,000-sample waveforms have high dimensionality and phase sensitivity, requiring large models prone to overfitting small keyword datasets. 40 MFCCs across 101 frames (25 ms window, 10 ms hop) compress the spectral envelope onto a perceptually warped Mel scale. The CNN has 20,627 parameters; its small size does not establish ESP32 compatibility or reliable detection.
- **Q2: Why per-window CMVN instead of global dataset normalization?**
  Microphone gain and speaker distance vary dramatically in real emergencies. Per-window cepstral mean and variance normalization makes the MFCC spectral pattern invariant to gain scaling, while separate `compute_rms()` preserves true loudness information so the Decision Engine can still reject near-silence.
- **Q3: Why is `if prediction == "BACHAAO"` insufficient?**
  Single-window argmax triggers frequent false alarms on transient coughs, claps, or phonetic overlap. The Decision Engine enforces an energy gate, confidence threshold, runner-up class margin, consecutive-window temporal consistency, and cooldown locking.
- **Q4: Are softmax scores calibrated probabilities?**
  No. Neural network softmax outputs are uncalibrated heuristic confidence scores and can be overconfident on out-of-distribution sounds; therefore HelpWord treats them as heuristic thresholds requiring temporal confirmation.
- **Q5: How do you prevent data leakage?**
  `dataset_loader.py` hashes audio content with SHA-256 to eliminate duplicates, splits by speaker ID before augmentation, and applies noise/shift/pitch augmentations strictly inside the `train` split.
- **Q6: What is the difference between `SUBMITTED` and `CONFIRMED_DELIVERED`?**
  Accepting an HTTP POST (`2xx`) or GSM `AT+CMGS` command only proves the local transport/gateway accepted the request (`SUBMITTED`). `CONFIRMED_DELIVERED` is only recorded if the downstream provider returns explicit delivery confirmation.

---

## 4. Troubleshooting Guide

- **No microphone detected:** Verify Windows Privacy -> Microphone permissions allow desktop apps, and select the correct input index in the dashboard sidebar.
- **Model not trained warning:** Ensure all three folders (`dataset/raw/bachao`, `background`, `noise`) contain valid `.wav` files, run `python -m src.record_dataset build`, and then `python -m src.train`.
- **TFLite INT8 conversion error:** Ensure `dataset/processed/train/` is populated so the representative dataset calibrator has real MFCC samples.
- **ESP32 serial connection refused:** Close Arduino Serial Monitor before connecting from `hardware/serial_bridge.py` or the dashboard (only one process can hold a Windows COM port at a time).
