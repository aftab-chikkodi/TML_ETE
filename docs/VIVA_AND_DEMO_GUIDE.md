# HELPWORD Demonstration and Viva Guide

## Project summary

HELPWORD is an offline-first prototype for recognizing the Hindi distress word
"Bachao" and starting a local response. It combines audio acquisition, shared
16 kHz preprocessing, a three-class CNN, an explainable temporal decision
engine, an offline alarm, SQLite audit metadata, and a Streamlit dashboard.

**Safety statement:** This is an experimental academic prototype, not a
certified safety device. It can miss Bachao and can mistake ordinary speech for
Bachao. Do not describe it as reliable or guaranteed.

## Architecture and source map

| Area | What it does | Main source |
|---|---|---|
| Application | Starts the Streamlit dashboard and composes runtime services. | [`app.py`](../app.py), [`dashboard/app.py`](../dashboard/app.py) |
| Configuration | Defines audio format, model paths, thresholds, training settings, and optional notification configuration. | [`config/settings.py`](../config/settings.py) |
| Laptop capture | Finds microphones and captures mono audio as bounded 250 ms chunks. | [`src/audio_capture.py`](../src/audio_capture.py) |
| Browser/WAV input | Decodes recordings and routes them into the shared host pipeline. | [`devices/mobile/adapter.py`](../devices/mobile/adapter.py), [`src/preprocessing.py`](../src/preprocessing.py) |
| Preprocessing | Resamples to 16 kHz mono, standardizes one-second windows, computes RMS and extracts 40 x 101 MFCC features with CMVN. | [`src/preprocessing.py`](../src/preprocessing.py) |
| Classification | Compact CNN produces `BACHAAO`, `BACKGROUND`, and `NOISE` scores. | [`src/model.py`](../src/model.py), [`src/inference.py`](../src/inference.py) |
| Decision gate | Checks monitoring state, RMS, target score, class margin, consecutive windows, and cooldown. | [`src/decision_engine.py`](../src/decision_engine.py) |
| Response | Starts/stops the local alarm and dispatches optional notifications asynchronously. | [`src/emergency_response.py`](../src/emergency_response.py), [`src/notifications.py`](../src/notifications.py) |
| Event history | Stores detection/alert/notification metadata and settings in SQLite, not raw conversation audio. | [`src/database.py`](../src/database.py) |
| Device support | Provides laptop/browser/ESP32 adapters and a readiness matrix. | [`devices/`](../devices/) |
| ESP32 scaffold | Contains host-generated model bytes, an Arduino scaffold, and a serial bridge; standalone inference is not implemented. | [`hardware/esp32_inference/README_ESP32.md`](../hardware/esp32_inference/README_ESP32.md), [`hardware/serial_bridge.py`](../hardware/serial_bridge.py) |

`core/` and `services/` expose organized interfaces to shared implementations
in `src/`; they are not independent duplicate inference pipelines.

## Five-minute demo script

### 0:00-0:40 — Introduce HELPWORD

Say:

> "HELPWORD is an offline-first prototype that explores detecting the Hindi
> distress word Bachao. It processes audio locally on the laptop, classifies
> sounds into Bachao, ordinary speech, and noise, and uses additional temporal
> checks before starting a local alarm."

Point out the safety disclaimer. Explain that audio capture begins only after
the user starts monitoring or recording.

### 0:40-1:25 — Show the Live page

Point out the selected microphone, listening state, model status, **Heard**,
**Bachao score**, sound level, decision reason, waveform, and prediction
latency.

Explain that **Heard** is the model's top class, while **Bachao score** is the
score for the target class. The scores are not calibrated probabilities.

### 1:25-2:10 — Try a WAV or browser recording

Use **Check Sound** with a WAV sample, or record in the browser and press
**Analyze Browser Recording**. The browser sends the recording to the HELPWORD
host; inference does not run on the phone.

If a Bachao clip does not activate the alert, report that honestly. Do not
repeat it until it happens or claim perfect detection.

### 2:10-2:55 — Demonstrate the response path

Press **Test alert**, show the active alarm state, then press **Reset alert**.
Say:

> "This is a manual response-path test. It demonstrates the alarm and event
> logging; it does not mean the model recognized Bachao. A notification shown
> as simulated was not sent to a real recipient."

### 2:55-3:35 — Show History

Open **History** and point out emergency events, sound-check results, and
notification attempts. Explain that SQLite stores metadata such as scores,
decisions, device, and status—not raw conversation recordings.

### 3:35-4:25 — Show Test Results

The active archive held-out report contains 59 fixed clips and reports 76.3%
accuracy. Bachao recall is 20/29 (69.0%); the single-window analysis reports 9
misses and 2 false activations among 30 non-target clips.

The default decision gate now requires four consecutive qualifying windows.
In a separate local chunked simulation on the available 33-clip original
split, it produced 0/30 non-target alerts and detected 2/3 Bachao clips. These
are separate small evaluations; neither establishes real-world reliability.

### 4:25-5:00 — Explain device status and close

Say:

> "Laptop inference and the local alarm are implemented. The mobile interface
> is a browser UI that sends audio to the host for inference. ESP32 model export
> and firmware scaffolding exist, but standalone inference and physical board
> validation are still pending."

## Model, data, and limitations to know

- The model input is 16 kHz mono, one-second audio transformed to a 40 x 101
  MFCC tensor. A 20,627-parameter CNN produces the three class scores.
- The default gate uses a 0.75 Bachao score, 0.15 margin over the next class,
  0.005 RMS floor, four consecutive windows, and a 15-second cooldown.
- Four windows reduce false alerts on the small local simulation but can also
  miss a real Bachao. Do not lower the confirmation count during the demo.
- The repository documents 220 validated original recordings (20 Bachao, 100
  background, 100 noise; one silent target clip excluded).
- The active experimental model has separate archive lineage. Its 3,000
  training windows include augmentation and are not 3,000 independent voices.
- A false-triggering "hello" recording is not stored by the application. More
  consenting, speaker-diverse Bachao examples and hard-negative ordinary
  speech—including the actual false-triggering voice/microphone—are needed to
  retrain and evaluate a stronger model on an untouched holdout.
- The TFLite INT8 artifact was exported and inspected on the host. This does
  not demonstrate ESP32 inference. The embedded MFCC frontend and model
  invocation are unimplemented.

## Common viva questions

**Why use MFCCs?**
MFCCs provide a compact representation of the audio spectrum. The 40
coefficients across 101 frames are smaller than a raw one-second waveform and
are used consistently in training and inference.

**Why three classes?**
`BACKGROUND` represents ordinary speech; `NOISE` represents environmental
non-speech sounds. Separating them makes the output more informative than a
single positive/negative label.

**Why not trigger on one CNN prediction?**
A single window can be mistaken. The decision engine also checks audio energy,
target score, class margin, repeated qualifying windows, and cooldown.
Temporal confirmation reduces but does not eliminate false alerts.

**Are the CNN scores probabilities?**
No. They are softmax scores and are not calibrated probabilities. A model can
be overconfident on speech it has not seen during training.

**How do you prevent data leakage?**
The dataset tooling hashes audio to identify duplicates, groups speakers or
sources where possible, and applies augmentation only to the training split.
Some source datasets do not provide speaker IDs, which is documented as a
limitation.

**What does `SUBMITTED` mean?**
The transport accepted the notification request. `CONFIRMED_DELIVERED` is only
used when the downstream service explicitly confirms delivery.

**Does mobile run inference locally?**
No. The browser captures audio; the connected Python host performs decoding,
preprocessing, CNN inference, and decision logic.

**Is ESP32 detection working?**
No. Host-side TFLite conversion and an embedded scaffold exist, but the
on-device audio feature pipeline and inference invocation have not been
implemented or physically tested.

## Troubleshooting

- **No microphone:** check operating-system microphone permissions, select the
  intended input device, and refresh the device list.
- **Very quiet input:** inspect the Live page's sound meter and select the
  microphone you are actually speaking into.
- **Browser recording unavailable:** browser microphone access requires
  HTTPS or localhost. WAV upload works over local HTTP.
- **Model not loaded:** ensure the active model file exists, then use the
  Data and Training page's reload action.
- **TFLite export fails:** verify processed training data exists for INT8
  representative calibration.
- **No ESP32 serial port:** connect the board, install the serial driver, and
  close other software that may own the COM port. Physical support is still
  unverified.

## Running the project

```powershell
.\.venv\Scripts\Activate.ps1
.\run_dashboard.bat
```

The launcher binds to localhost by default. It has no authentication; keep it
on a trusted private network and do not expose it publicly.
