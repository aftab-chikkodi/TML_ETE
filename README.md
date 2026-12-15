# HelpWord — Intelligent Offline Voice-Triggered Emergency Detection and Response System

> **Academic & Engineering Safety Disclaimer:** HelpWord is an academic and engineering prototype, **not** a certified personal safety or life-safety device. It must never be relied upon as a guaranteed emergency detection or guaranteed emergency response mechanism. Missed detections can occur due to background noise, distance, muffled speech, or acoustic variation.

---

## Abstract

HelpWord is an offline-first, privacy-preserving voice-triggered emergency detection and response prototype designed to recognize the spoken Hindi distress keyword **"Bachao"** (*"Save me / Help"*). Addressing situations where a distressed person cannot physically unlock a phone or access cellular networks, HelpWord captures 16 kHz mono microphone audio locally (only when explicitly enabled), extracts gain-invariant 40-coefficient MFCC spectral features (`40 × 101 × 1`), and classifies 1-second audio windows across three classes (`BACHAAO`, `BACKGROUND`, `NOISE`) using a lightweight 20,627-parameter Convolutional Neural Network. Raw classifications are gated by a deterministic multi-stage Temporal Decision Engine (RMS energy floor, confidence threshold, runner-up class margin, consecutive-window hit requirement, and cooldown lock) before activating an offline dual-tone local siren, persisting structured audit metadata in SQLite, updating a real-time Streamlit safety dashboard, and preparing quantized INT8 TensorFlow Lite artifacts for future ESP32 edge deployment.

> **Current model limitation:** The active local demo model is an experimental CNN trained on 3,000 training windows (1,000 per class) with train-only augmentation. Its archive held-out set contains 59 clips and yielded 76.3% accuracy; `BACHAAO` recall was 69.0% (20/29), `BACKGROUND` recall 73.3% (11/15), and `NOISE` recall 93.3% (14/15). At the single-window 0.75 threshold, it missed 9/29 Bachao clips and falsely activated on 2/30 non-target clips. The 1,000 windows per class are not 1,000 independent recordings: Bachao training used 15 source recordings, and the held-out Bachao clips cover only three source groups. The default alert gate now requires four consecutive qualifying windows to reduce false activations. On the separate 33-clip original split, a local chunked simulation produced 0/30 non-target alerts but detected only 2/3 Bachao clips. This small simulation is not representative of real-world continuous use. The model is not sufficient for emergency reliance. Audio recordings and downloaded datasets are kept local and excluded from Git because they may be private or separately licensed. No physical ESP32 deployment is claimed.

---

## 1. Problem Statement

During acute personal safety emergencies, an individual may be physically unable to unlock a mobile phone, open an emergency application, or manually trigger an SOS alert. Cloud-based voice assistants further introduce privacy risks, network latency, and complete failure when cellular or Wi-Fi connectivity is unavailable. HelpWord addresses this gap by providing an **offline-first, privacy-preserving voice-triggered emergency detection prototype** centered on the spoken keyword **"Bachao"** (Hindi/Urdu for *"Save me / Help"*).

## 2. SDG 5 Relevance

HelpWord directly supports **UN Sustainable Development Goal 5 (Gender Equality)**—specifically Target 5.2 (eliminating all forms of violence against women and girls) and Target 5.B (enhancing the use of enabling technology to promote empowerment)—by exploring accessible, low-cost, offline edge-AI safety tooling that works without continuous internet access or cloud audio surveillance.

## 3. Project Objectives

1. Capture real-time microphone audio locally only when explicitly enabled by the user.
2. Standardize audio and extract identical MFCC features across training and inference.
3. Train a lightweight 3-class CNN (`BACHAAO`, `BACKGROUND`, `NOISE`) for laptop inference and future embedded integration; ESP32 MFCC/inference code is not yet implemented.
4. Suppress false activations using an explainable multi-stage **Temporal Decision Engine**.
5. Trigger an immediate offline local audible alarm and log structured metadata to SQLite.
6. Support optional, modular remote notifications (disabled by default) with explicit delivery state tracking.
7. Provide a real-time dark-mode Streamlit safety monitoring dashboard.
8. Prepare quantized INT8 TensorFlow Lite artifacts and firmware scaffolding for ESP32 deployment.

## 4. Proposed Solution

HelpWord separates acoustic sensing, feature extraction, neural classification, temporal decision logic, response execution, persistence, and UI presentation into decoupled Python modules (`src/`), alongside a host-exported TFLite model and pending ESP32 firmware scaffold (`hardware/`).

## 5. System Architecture

```text
AUDIO INPUT (Microphone / WAV Simulation)
    |
    v
Audio Acquisition (src/audio_capture.py — non-blocking queue)
    |
    v
Audio Preprocessing (src/preprocessing.py — 16 kHz mono, 1.0s window, DC removal, peak norm)
    |
    v
Feature Extraction (40 MFCCs x 101 frames + per-window CMVN)
    |
    v
Custom Lightweight CNN Classifier (src/model.py — TensorFlow/Keras & TFLite)
    |
    v
Heuristic Prediction Probabilities
    |
    v
Explainable Temporal Decision Engine (src/decision_engine.py)
    |  (Monitoring flag, RMS floor, confidence, margin, consecutive windows, cooldown)
    v
Emergency Response Coordinator (src/emergency_response.py)
    |
    +-------------------------------+
    |                               |
    v                               v
Local Audible Alarm          Remote Notification Manager (disabled by default)
    |                               |
    v                               v
SQLite Event Database        Delivery Status Audit Log
    |                               |
    +---------------+---------------+
                    |
                    v
         Responsive Streamlit Dashboard (dashboard/app.py)
```

### Data Flow Diagram (DFD — Level 1)

```text
[User / Environment]
   |--(1. Acoustic Signal, 16 kHz PCM)--> (P1: Capture & Ring Buffer)
   |--(2. Explicit Arm / Reset Command)---> (P4: Temporal Decision Engine)

(P1: Capture & Ring Buffer)
   |--(1.0s Float32 Audio Window)---------> (P2: Preprocessing & MFCC + CMVN)

(P2: Preprocessing & MFCC + CMVN)
   |--(40x101x1 Tensor + Raw RMS)---------> (P3: CNN / TFLite Classifier)

(P3: CNN / TFLite Classifier)
   |--(3-Class Softmax Scores + RMS)------> (P4: Temporal Decision Engine)

(P4: Temporal Decision Engine)
   |--(Detection Metadata)----------------> [D1: SQLite Event Log]
   |--(Confirmed Trigger Signal)----------> (P5: Emergency Response Coordinator)

(P5: Emergency Response Coordinator)
   |--(Audible Siren Output)--------------> [User / Local Speaker]
   |--(Optional Alert / UART Packet)------> [Webhook / ESP32 / GSM Adapter]
   |--(Event & Delivery Audit)------------> [D1: SQLite Event Log]

[D1: SQLite Event Log]
   |--(Read Events, Metrics, Status)------> (P6: Streamlit Monitoring Dashboard)
```

## 6. Dataset Methodology

HelpWord classifies 1-second audio windows into three categories (`220` verified original recordings in total; see [dataset/DATASET_README.md](dataset/DATASET_README.md) and [dataset/SOURCE_AND_LICENSE.md](dataset/SOURCE_AND_LICENSE.md)):

- **`BACHAAO` (`20` recordings):** Indian EmoSpeech Command Dataset (`RakshakTeam/emospeech-dataset-v1`, CC BY-NC-SA 4.0) across `calm/`, `fearful/`, `angry/`, and `different_backgrounds/`.
- **`BACKGROUND` (`100` recordings):** `80` Hindi speech clips from Google FLEURS (`hi_in`, CC BY 4.0, verified free of emergency keywords) + `20` general English speech clips from Google Speech Commands (`mini_speech_commands`, CC BY 4.0).
- **`NOISE` (`100` recordings):** Environmental sounds from `ESC-50` (CC BY-NC 3.0 / CC BY 3.0 for ESC-10) across `traffic/`, `household/`, `weather/`, `public_places/`, and `miscellaneous/`.

The currently active local demo model was trained separately using the uploaded 200-clip Bachao archive plus existing background/noise sources. The archive contains 21 source groups and is split into 142 train, 29 validation, and 29 test clips. The training split was expanded to 1,000 windows per class using label-preserving augmentation **on training data only** (985 generated Bachao windows; 930 each for background and noise). Validation and test clips were left unchanged. These generated windows are correlated variants, not new independent speakers; the uploaded archive and generated WAVs are local-only and are not included in Git.

`src/prepare_dataset.py` and `src/dataset_loader.py` enforce strict data hygiene:
- Validates file integrity, non-silence RMS floor, and SHA-256 uniqueness without modifying raw files.
- Performs **group-aware, speaker-independent splitting** across `train` (70%), `validation` (15%), and held-out `test` (15%), writing `dataset/splits/{train,validation,test}.csv` and `dataset/manifest.csv`.
- Applies label-preserving **train-only augmentation** (time shift ±80 ms, pitch shift ±1.2 semitones, background noise mixing at 10–22 dB SNR, gain 0.70–1.25x).

## 7. Audio Preprocessing

`src/preprocessing.py` defines the single canonical preprocessing path shared by training, evaluation, simulation, and live inference:
- **Sample rate:** `16,000 Hz`, mono `float32`.
- **Windowing:** `1.0 s` (`16,000` samples); streaming uses `0.25 s` hops (`4,000` samples).
- **MFCC parameters:** `n_mfcc=40`, `n_fft=512`, `win_length=400` (25 ms), `hop_length=160` (10 ms), `fmin=20 Hz`, `fmax=7600 Hz`, yielding tensor shape `(40, 101, 1)`.
- **Normalization:** Per-window cepstral mean and variance normalization (CMVN) for gain invariance, while preserving raw RMS energy separately for silence suppression.

## 8. CNN Architecture

`src/model.py` implements a compact 2D CNN (~20.6k parameters) exported to host-side TensorFlow Lite:
- `Conv2D(16, 3x3, same) -> BatchNorm -> ReLU -> MaxPool(2x2)`
- `Conv2D(32, 3x3, same) -> BatchNorm -> ReLU -> MaxPool(2x2)`
- `Conv2D(48, 3x3, same) -> BatchNorm -> ReLU -> GlobalAveragePooling2D`
- `Dropout(0.30) -> Dense(32, ReLU) -> Dropout(0.15) -> Dense(3, Softmax)`

All layers use standard TFLM-compatible primitives (`CONV_2D`, `MAX_POOL_2D`, `MEAN`, `FULLY_CONNECTED`, `SOFTMAX`) and quantize cleanly to full-integer `INT8`.

## 9. Training Methodology

`src/train.py`:
- Loads `dataset/processed/train` and `dataset/processed/validation` (never touching `test`).
- Computes balanced `class_weight` values to counter class imbalance.
- Trains with `Adam`, `sparse_categorical_crossentropy`, `ModelCheckpoint` (`models/helpword_cnn.keras`), `EarlyStopping`, and `ReduceLROnPlateau`.
- Saves `models/helpword_metadata.json` and plots `training_accuracy.png`, `training_loss.png`, `mfcc_examples.png`, and `spectrogram_examples.png`.

## 10. Intelligent Decision Engine

`src/decision_engine.py` rejects naive single-frame triggers. Every window passes through an ordered explainable gate:
1. **Monitoring Enabled Check** (`MONITORING_DISABLED`)
2. **RMS Energy Gate** (`SILENCE_SUPPRESSED` if below `min_audio_rms`)
3. **Target Class Check** (`NON_TARGET_CLASS` if top class != `BACHAAO`)
4. **Heuristic Confidence Threshold** (`LOW_CONFIDENCE` if score < `confidence_threshold`)
5. **Runner-up Class Margin** (`LOW_MARGIN` if margin < `0.15`)
6. **Cooldown / Active State Lock** (`COOLDOWN_SUPPRESSED` prevents repeated alarms)
7. **Consecutive-Window Confirmation** (`PENDING_CONFIRMATION` until N consecutive valid hits occur, default `2`)
8. **Confirmed Trigger** (`EMERGENCY_TRIGGERED`, generating a unique `event_uid`)

> **Important:** Softmax scores are heuristic model activations, not calibrated probabilities.

## 11. Emergency Response System

`src/emergency_response.py` & `src/notifications.py`:
- **Local Response (Offline-First):** Synthesizes a dual-tone siren via `sounddevice` (with Windows `winsound` fallback), updates emergency UI state, logs to SQLite, and stops cleanly on manual reset.
- **Remote Notification (Modular & Opt-In):**
  - Disabled by default (`HELPWORD_REMOTE_NOTIFICATIONS_ENABLED=false`).
  - Supports `LaptopWebhookAdapter`, `ESP32WiFiAdapter`, and `GSMSMSAdapter` (`pyserial` AT commands).
  - Strictly distinguishes `DISABLED`, `REQUESTED`, `SIMULATED_TEST`, `SUBMITTED`, `CONFIRMED_DELIVERED`, `SKIPPED_DUPLICATE`, and `FAILED`.

## 12. Dashboard & HelpWord 2.0 Modular Layout

`app.py` (delegating to `dashboard/app.py`) provides a laptop- and mobile-responsive Streamlit console backed by three top-level architectural packages (`core/`, `devices/`, `services/`):
- **Live:** What the app hears, the alert state, sound graph, phone recording, and saved sound test.
- **History:** Saved alerts, sound checks, and message delivery records.
- **Test Results:** Held-out accuracy, easy per-class results, false-activation check, and model graphs.
- **Data and Training:** Add a sound sample, prepare the data, inspect the active model's expanded-set results, reload the active model before microphone testing, train, test, and export.
- **Devices:** Laptop, phone browser, and ESP32 support and limits.
- **Settings:** Alert timing, message settings, internet status, and privacy.

### Device Compatibility Matrix

| Platform | Mic Capture | Model Inference | Local Alarm | Offline Support | Current Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Laptop (Windows/Linux/macOS)** | `sounddevice` InputStream (16 kHz mono) | Local Python (Keras / TFLite) | Offline dual-tone speaker siren | 100% offline | **Verified local** |
| **Mobile Browser (Responsive Web)** | Browser `st.audio_input` / WAV upload (user permission) | HelpWord Host Server (Python CNN) | Host speaker + mobile alert banner | LAN offline (needs Wi-Fi/hotspot to host) | **Responsive web UI; microphone requires HTTPS; host inference, not native app** |
| **ESP32 / ESP32-S3** | I2S MEMS mic (`INMP441`) scaffold | TFLite Micro model-allocation scaffold; MFCC and inference invocation not implemented | GPIO buzzer / LED source scaffold | Target design is offline; not validated | **Host export inspected; firmware and hardware pending** |

## 13. Offline Operation

Laptop audio acquisition, MFCC extraction, Keras/TFLite inference, decision logic, local siren playback, and SQLite logging do not require internet access. Remote notifications require network connectivity and configuration; local alarm execution is independent of notification delivery. The active demo model is experimental, has missed held-out Bachao examples, and is not a reliable or certified safety detector.

## 14. ESP32 Deployment

Staged deployment artifacts live in `src/tflite_export.py`, `hardware/esp32_inference/helpword_esp32.ino`, and `hardware/serial_bridge.py`:
- **Float32 & INT8 TFLite Conversion:** Generates quantized `.tflite` flatbuffers, verifies TFLM operator compatibility, and emits C byte array `helpword_model_data.h`.
- **Serial Bridge:** Source supports laptop-to-ESP32 UART commands (`PING`, `ALERT`, `TEST_ALARM`, `RESET`); no physical hardware test has been completed.
- **Important Honesty Distinction:** Host-side TFLite conversion and operator inspection do not validate ESP32 execution. The firmware's TFLM path only allocates the model; microphone buffering, MFCC extraction, and inference invocation are not implemented. Physical compile/flash, I2S capture, on-chip SRAM profiling, and latency are pending.

## 15. Installation & Execution Instructions

```powershell
# 1. Activate the Python 3.11 virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (If setting up fresh) Install pinned dependencies
pip install -r requirements.txt

# 3. Copy environment template if configuring optional remote alerts
copy .env.example .env

# 4. Validate, standardize, and split the 3-class dataset (manifest, splits, MFCC checks, plots)
python -m src.prepare_dataset

# 5. (Optional) Record additional consenting speaker samples into dataset/raw/bachao/
python -m src.record_dataset record --label BACHAAO --speaker spk01 --count 20

# 6. Train the CNN classifier (only after reviewing dataset summary & splits)
python -m src.train --epochs 45

# 8. Evaluate on the held-out test set
python -m src.evaluate

# 9. Export Float32 & INT8 TFLite + ESP32 C header
python -m src.tflite_export

# 10. Launch for laptop and same-LAN browser access
.\run_dashboard.bat
# For same-LAN phone access, set HELPWORD_BIND_ADDRESS to the laptop's private IPv4
# address from `ipconfig`, then launch (in the same PowerShell window):
$env:HELPWORD_BIND_ADDRESS = "192.168.x.x"
.\run_dashboard.bat
# Open http://<laptop-LAN-IP>:8501 on a trusted private network; allow the port
# only on the Windows Private firewall profile. The default launcher binds localhost.
# Plain HTTP supports WAV upload; browser microphone capture needs HTTPS or localhost.
# The development server has no authentication. Do not bind to 0.0.0.0 or expose it publicly.
```

## 16. Running Quality Assurance Tests

```powershell
python -m pytest -v tests/
```

## 17. Limitations & Future Improvements

- **Measured active demo model:** Held-out set contains 59 clips (29 `BACHAAO`, 15 `BACKGROUND`, 15 `NOISE`); accuracy is 76.3%, `BACHAAO` recall is 20/29, and the single-window check produced 2 false activations on 30 non-target clips. Results are not a continuous-stream evaluation and are too limited to claim reliable emergency detection.
- **Future Improvements:** Collect more consenting, speaker-diverse Bachao recordings; improve and reevaluate the model on a larger untouched holdout; calibrate scores; and only then implement and validate the on-device MFCC/inference path.
