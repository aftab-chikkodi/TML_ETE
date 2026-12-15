# HELPWORD

## Intelligent Cross-Platform Emergency Voice Detection and Response System

HELPWORD is an offline-first prototype for detecting the Hindi distress word
**"Bachao"** ("Help" / "Save me"). It combines audio capture, a three-class
convolutional neural network (CNN), a temporal decision gate, a local alarm,
optional remote-notification adapters, and a Streamlit monitoring dashboard.

> **Safety notice:** HELPWORD is an academic engineering prototype, not a
> certified safety or emergency-response device. It can miss Bachao and can
> mistake ordinary speech for Bachao. Do not rely on it for personal safety or
> as a replacement for emergency services.

## Current implementation status

| Target | Implemented | Not yet implemented or validated |
|---|---|---|
| Laptop | Local Python/Keras inference, microphone capture, WAV simulation, SQLite event logging, and local alarm. | The experimental model is not reliable enough for real-world emergency use. |
| Mobile browser | Responsive dashboard; browser recording and WAV upload are processed by the connected HELPWORD host. | Not a native Android/iOS app; inference is not performed on the phone. Browser microphone access generally requires HTTPS or localhost. |
| ESP32 / ESP32-S3 | Host-side Float32/INT8 TFLite export, model header, Arduino scaffold, and serial-bridge source. | Standalone audio buffering, matching MFCC extraction, model invocation, physical compilation/flashing, and hardware validation are pending. |

Laptop detection, the local alarm, and SQLite logging do not require internet.
Remote notifications require a configured channel and connectivity. There is no
cloud event synchronization in the current implementation.

## How it works

```text
Laptop microphone / browser recording / WAV
                    |
                    v
          Audio acquisition adapter
                    |
                    v
     Mono 16 kHz, one-second audio window
                    |
                    v
      40 x 101 MFCC features + raw RMS
                    |
                    v
        CNN: BACHAAO / BACKGROUND / NOISE
                    |
                    v
 Explainable temporal decision engine (4 windows)
                    |
                    v
 Local alarm + SQLite event + optional notification
                    |
                    v
            Streamlit dashboard
```

### Audio and model

- Audio is standardized to **16 kHz, mono, float32**.
- The model input is a **one-second window** represented by **40 MFCC
  coefficients across 101 frames**, with per-window cepstral mean/variance
  normalization.
- The compact CNN has **20,627 parameters** and returns heuristic scores for
  `BACHAAO`, `BACKGROUND`, and `NOISE`. These softmax scores are **not calibrated
  probabilities**.
- Training and inference share the same preprocessing implementation to avoid
  feature mismatches.

Relevant implementation: [src/audio_capture.py](src/audio_capture.py),
[src/preprocessing.py](src/preprocessing.py), [src/model.py](src/model.py),
and [src/inference.py](src/inference.py).

### Emergency decision gate

The current defaults are:

- Bachao score at least **0.75**.
- At least **0.15** separation from the strongest other class.
- Audio RMS at least **0.005**.
- **Four consecutive qualifying windows**.
- **15-second cooldown** after an activation.

The four-window default is a conservative false-alert mitigation, not proof
that only Bachao can ever trigger an alert. In a local chunked simulation of
the separate 33-clip original test split, it produced no alerts on 30
non-target clips but detected only 2 of 3 Bachao clips. The sample is too small
to estimate real-world performance. A confident false classification repeated
across enough windows can still activate the alarm.

See [src/decision_engine.py](src/decision_engine.py) and
[config/settings.py](config/settings.py). The number of required windows can be
changed in the dashboard or with `HELPWORD_CONSECUTIVE_WINDOWS`; lowering it
can increase false alerts.

### Response, persistence, and privacy

- A confirmed event starts an offline dual-tone local alarm. Manual reset stops
  the alarm and clears the active state.
- The notification manager supports webhook, ESP32 Wi-Fi, and GSM/SMS adapters.
  Remote notifications are disabled by default; test/dry-run mode simulates
  delivery rather than sending a real message.
- Notification states distinguish `REQUESTED`, `SUBMITTED`,
  `CONFIRMED_DELIVERED`, `SIMULATED_TEST`, `DISABLED`, `FAILED`, and duplicate
  suppression. A submitted message is not necessarily delivered.
- SQLite stores event, detection, notification, and settings metadata. It does
  not store raw microphone conversations. Audio is processed only after a user
  explicitly starts monitoring or recording.
- Phone-browser audio is sent to the HELPWORD host for inference; it is not
  inferred locally on the phone.

Relevant implementation: [src/emergency_response.py](src/emergency_response.py),
[src/notifications.py](src/notifications.py), and
[src/database.py](src/database.py).

## Data and evaluation

### Dataset lineage

There are two distinct dataset references in this project; do not treat them as
the same evaluation:

1. The repository's documented original dataset has **220 validated
   recordings**: 20 `BACHAAO`, 100 `BACKGROUND`, and 100 `NOISE`. One silent
   Bachao file is excluded. See [dataset/DATASET_README.md](dataset/DATASET_README.md)
   and [dataset/SOURCE_AND_LICENSE.md](dataset/SOURCE_AND_LICENSE.md).
2. The active experimental model metadata records an uploaded archive and
   existing negative-class sources. Its training set contains **3,000 windows
   (1,000 per class)**, including training-only augmentations. These are not
   3,000 independent recordings or speakers. The model metadata records 15
   Bachao source recordings and 985 generated Bachao training variants.

Raw recordings, downloaded source datasets, and processed WAV files are kept
local and excluded from Git because they may be private or separately licensed.
Review the source licenses before redistributing any dataset material.

### Active model results and caveats

The archive held-out report in
[outputs/test_results/evaluation_report.json](outputs/test_results/evaluation_report.json)
contains **59 fixed clips**: 29 Bachao, 15 background, and 15 noise.

| Class | Precision | Recall | F1 | Test clips |
|---|---:|---:|---:|---:|
| `BACHAAO` | 90.9% | 69.0% | 78.4% | 29 |
| `BACKGROUND` | 91.7% | 73.3% | 81.5% | 15 |
| `NOISE` | 56.0% | 93.3% | 70.0% | 15 |

Overall accuracy is **76.3%**. At the single-window 0.75 target-score check,
the report records 9 missed Bachao clips and 2 false activations on 30
non-target clips. This fixed-clip metric is not a continuous-stream false
alarm rate. Separately, the current four-window local simulation on the
original split found 0/30 non-target activations and 2/3 Bachao detections.
Neither result validates the user's specific "hello" recording or establishes
emergency reliability.

The active model is marked experimental in
[models/helpword_metadata.json](models/helpword_metadata.json). Collecting more
consenting, speaker-diverse Bachao examples and hard-negative ordinary speech
(including the false-triggering voice and microphone) is necessary before
retraining and evaluating a stronger model on a new untouched holdout.

## Dashboard

Run the app to access these sections:

- **Live:** microphone selection, listening/model state, predicted class,
  Bachao score, input level, decision reason, waveform, manual test/reset,
  phone recording, WAV upload, and recent alerts.
- **History:** emergency events, sound-check detections, and message attempts.
- **Test Results:** held-out metrics, per-class results, confusion matrix,
  false-activation analysis, plots, and TFLite export details.
- **Data and Training:** dataset counts, sample recording, dataset building,
  model training, evaluation, export, and model reload.
- **Devices:** laptop, browser, and ESP32 readiness.
- **Settings:** thresholds, cooldown, optional notification configuration,
  internet status, privacy, and safety notes.

`Test alert` verifies the response path manually. It does **not** show that the
model heard Bachao, and its notification is simulated in test mode.

## Repository layout

| Path | Purpose |
|---|---|
| [app.py](app.py) and [dashboard/](dashboard/) | Streamlit entry point and user interface. |
| [src/](src/) | Audio capture/preprocessing, CNN inference/training/evaluation, decision engine, notifications, response, and SQLite implementation. |
| [core/](core/) | Public interfaces that re-export the shared audio, inference, and decision modules. |
| [devices/](devices/) | Laptop, mobile-browser, ESP32 adapters, and capability reporting. |
| [services/](services/) | Interfaces for alarms, notifications, and event logging. |
| [config/settings.py](config/settings.py) | Audio, model, decision, notification, and path configuration. |
| [dataset/](dataset/) | Dataset documentation, manifests, splits, and local-only audio locations. |
| [models/](models/) and [outputs/](outputs/) | Active model metadata, exported artifacts, plots, and evaluation reports. |
| [hardware/](hardware/) | ESP32 scaffold, model header, and serial bridge. |
| [tests/](tests/) | Unit, integration, and dashboard tests. |
| [docs/VIVA_AND_DEMO_GUIDE.md](docs/VIVA_AND_DEMO_GUIDE.md) | Demonstration script, viva topics, and troubleshooting. |

## Setup and run

Requirements: Python 3.11 or newer. From PowerShell:

```powershell
# Activate the included environment
.\.venv\Scripts\Activate.ps1

# For a fresh environment only
python -m pip install -r requirements.txt

# Start the dashboard (defaults to localhost:8501)
.\run_dashboard.bat
```

Open `http://127.0.0.1:8501`. For phone access over a private LAN, configure
`HELPWORD_BIND_ADDRESS` to the host's private IP before launching. The
development server has no authentication; do not expose it publicly or
port-forward it. Browser microphone access requires HTTPS or localhost; WAV
upload works over local HTTP.

## Dataset, training, evaluation, and export

Only run these steps after reviewing the data source and split summaries.
Training can replace the active local model.

```powershell
# Build processed train/validation/test files from dataset/raw/
python -m src.record_dataset build

# Train the CNN using train and validation splits
python -m src.train --epochs 45

# Evaluate the held-out test split
python -m src.evaluate

# Export Float32/INT8 TFLite and the ESP32 C header
python -m src.tflite_export
```

To collect consenting samples, use
`python -m src.record_dataset record --label BACHAAO --speaker spk01 --count 20`.
The supported labels are `BACHAAO`, `BACKGROUND`, and `NOISE`. Use speaker IDs
and preserve source/license information.

## ESP32 status

The host-generated INT8 model and operator inspection are documented in
[outputs/test_results/tflite_conversion_report.json](outputs/test_results/tflite_conversion_report.json).
They do not prove on-device execution. The firmware in
[hardware/esp32_inference/helpword_esp32.ino](hardware/esp32_inference/helpword_esp32.ino)
contains serial/alarm scaffolding and optional TFLite Micro model allocation;
audio buffering, MFCC extraction, and inference invocation are not implemented.
No physical ESP32 compile, flash, microphone, latency, or inference test is
claimed. See [hardware/esp32_inference/README_ESP32.md](hardware/esp32_inference/README_ESP32.md).

## Tests

```powershell
python -m pytest -v tests/
```

End-to-end tests use isolated synthetic fixtures to verify software plumbing.
They are not model-accuracy tests and do not establish performance on real
voices.
