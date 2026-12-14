# HelpWord Complete 3-Class Audio Dataset

## 1. Overview & Folder Layout

HelpWord classifies 1-second 16 kHz mono audio windows into three classes: **`BACHAAO`**, **`BACKGROUND`**, and **`NOISE`**.

```text
dataset/
├── manifest.csv                    # Complete 16+ column metadata & review status
├── DATASET_README.md               # This dataset overview
├── SOURCE_AND_LICENSE.md           # Full upstream licenses & citations
├── splits/
│   ├── train.csv                   # Group-aware training split (original recordings)
│   ├── validation.csv              # Group-aware validation split (original recordings)
│   └── test.csv                    # Group-aware held-out test split (original recordings)
├── raw/                            # Unmodified original recordings (NEVER overwritten)
│   ├── bachao/
│   │   ├── calm/                   # 5 calm Bachao utterances
│   │   ├── fearful/                # 5 fearful Bachao utterances
│   │   ├── angry/                  # 5 angry Bachao utterances
│   │   └── different_backgrounds/  # 5 Bachao utterances from varied locations
│   ├── background/
│   │   ├── hindi/                  # 80 Hindi speech recordings (Google FLEURS hi_in)
│   │   └── other_speech/           # 20 general English command clips (20 speakers)
│   └── noise/
│       ├── traffic/                # 20 clips (car_horn, engine, train, airplane, helicopter)
│       ├── household/              # 20 clips (vacuum, washer, clock, door knock, keyboard)
│       ├── weather/                # 20 clips (rain, wind, thunderstorm, sea_waves, water_drops)
│       ├── public_places/          # 20 clips (footsteps, clapping, bells, birds, crickets)
│       └── miscellaneous/          # 20 clips (pouring_water, can_opening, creaks, click, fire)
└── processed/                      # Standardized 16 kHz mono 1.0s WAV copies + train-only augs
    ├── train/
    ├── validation/
    └── test/
```

## 2. Original Recording Counts & Split Distribution

- **Total Valid Original Recordings:** `220` (`BACHAAO`: `20`, `BACKGROUND`: `100`, `NOISE`: `100`)
- **Excluded / Rejected Root Files:** `1` (specifically `dataset/raw/bachao/spk01_1797088472_001.wav`, excluded due to muted near-zero RMS=`1.5e-05` and unverified provenance)

| Split | BACHAAO (orig) | BACKGROUND (orig) | NOISE (orig) | Total Orig | Processed WAVs (incl. train-only augs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **train** | 14 | 70 | 70 | 154 | 364 |
| **validation** | 3 | 15 | 15 | 33 | 33 |
| **test** | 3 | 15 | 15 | 33 | 33 |

## 3. Data Leakage Prevention & Limitations

- **Zero Group / Speaker Overlap:** `BACHAAO` known speakers (`15` hashes) never span multiple splits, and the `5` `unknown_user` outdoor clips are confined together inside `train`. `BACKGROUND` clips are grouped by speaker hash (Speech Commands) or unique recording/sentence ID (FLEURS). `NOISE` clips are grouped by Freesound `src_file` ID (`100` unique source files).
- **Train-Only Augmentation:** Augmentation (time shift, moderate pitch shift, gain variation, and train-split ESC-50 noise mixing) is applied **only** to `train` (`dataset/processed/train/`). Validation and test clips are never augmented.
- **Important Limitations:**
  1. Only **20 valid `BACHAAO` recordings** exist in this prototype (`14` train, `3` validation, `3` test), which is insufficient for certified real-world safety reliability.
  2. Google FLEURS `hi_in` does not provide speaker IDs; therefore, while zero sentences or recordings overlap across splits, speaker reuse across FLEURS sentences cannot be ruled out.
  3. One `BACHAAO` clip (`Railway`, energy contrast `1.20`) is flagged `REVIEW_RECOMMENDED_LOW_CONTRAST` for manual boundary confirmation.

## 4. Reproducing Preparation & Validation

```powershell
python -m src.prepare_dataset
```
