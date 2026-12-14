"""
Complete Dataset Preparation, Standardization, Leak-Free Splitting,
and Validation Pipeline for HelpWord (`python -m src.prepare_dataset`).

Responsibilities:
1. Inspect all raw audio across BACHAAO, BACKGROUND, and NOISE without
   modifying raw files.
2. Separately audit root-level unknown/pre-existing files (e.g., spk01_*.wav)
   and reject muted/silent recordings honestly.
3. Merge verified upstream metadata (EmoSpeech, Google FLEURS Hindi,
   Mini Speech Commands, ESC-50) without inventing missing speaker IDs.
4. Standardize valid clips to 16 kHz mono 1.0s WAV copies in dataset/processed/
   (plus clearly labeled train-only augmentations).
5. Enforce strict group-aware, speaker-independent train/validation/test splits
   (70% / 15% / 15%) and emit dataset/splits/{train,validation,test}.csv.
6. Verify MFCC extraction ((40, 101, 1)) across all three classes.
7. Generate dataset/manifest.csv, dataset/DATASET_README.md,
   dataset/SOURCE_AND_LICENSE.md, outputs/dataset_validation_summary.json,
   and visualizations in outputs/plots/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import soundfile as sf

from config.settings import AUDIO_CONFIG, DATASET_CONFIG, PATHS
from src.dataset_loader import _augment_waveform, _plot_class_distribution
from src.preprocessing import (
    compute_rms,
    extract_mfcc_features,
    load_audio,
    pad_or_crop_window,
    plot_class_examples,
    remove_dc_and_normalize,
)

UNKNOWN_EMOSPEECH_HASH = "d14a028c2a3a2bc9476102bb288234c415a2b01f828ea62ac5b3e42f"


@dataclass
class DatasetEntry:
    filename: str
    local_file_path: str
    original_dataset: str
    original_source_path: str
    class_label: str
    speaker_id: str
    emotion_label: str
    environmental_category: str
    original_sample_rate: int
    processed_sample_rate: int
    num_channels: int
    duration_sec: float
    sha256_hash: str
    license_attribution: str
    processing_status: str
    review_status: str
    group_id: str
    rms_energy: float
    peak_window_start_sec: Optional[float] = None
    peak_window_end_sec: Optional[float] = None
    energy_contrast_ratio: Optional[float] = None
    split: str = "excluded"
    processed_file_path: str = ""
    mfcc_shape: str = ""


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_upstream_lookups() -> Dict[str, Any]:
    """Load real metadata tables saved alongside downloaded external sources."""
    fleurs_map: Dict[str, Dict[str, Any]] = {}
    fleurs_csv = PATHS.dataset_dir / "external" / "fleurs_hi_in" / "selected_fleurs_hi.csv"
    if fleurs_csv.exists():
        fdf = pd.read_csv(fleurs_csv)
        for _, r in fdf.iterrows():
            fname = f"fleurs_hi_{r['sentence_id']}_{str(r['gender']).lower()}_{r['filename']}"
            fleurs_map[fname] = {
                "sentence_id": str(r["sentence_id"]),
                "orig_filename": str(r["filename"]),
                "gender": str(r["gender"]),
            }

    msc_map: Dict[str, Dict[str, Any]] = {}
    msc_csv = PATHS.dataset_dir / "external" / "fleurs_hi_in" / "selected_msc.csv"
    if msc_csv.exists():
        mdf = pd.read_csv(msc_csv)
        for _, r in mdf.iterrows():
            msc_map[str(r["filename"])] = {
                "word": str(r["word"]),
                "original_path": str(r["original_path"]),
                "speaker_id": str(r["speaker_id"]),
            }

    esc_map: Dict[str, Dict[str, Any]] = {}
    esc_csv = PATHS.dataset_dir / "external" / "esc50" / "selected_esc50.csv"
    if esc_csv.exists():
        edf = pd.read_csv(esc_csv)
        for _, r in edf.iterrows():
            fname = f"{r['category']}_{r['filename']}"
            esc_map[fname] = {
                "orig_filename": str(r["filename"]),
                "category": str(r["category"]),
                "subcategory": str(r["helpword_subcategory"]),
                "src_file": str(r["src_file"]),
                "fold": int(r["fold"]),
                "esc10": bool(r["esc10"]),
            }

    return {"fleurs": fleurs_map, "msc": msc_map, "esc50": esc_map}


def _inspect_audio_metadata(wav_path: Path) -> Tuple[int, int, float, float, np.ndarray]:
    info = sf.info(str(wav_path))
    orig_sr = int(info.samplerate)
    channels = int(info.channels)
    wave_16k, _ = load_audio(wav_path, target_sr=AUDIO_CONFIG.sample_rate)
    rms = compute_rms(wave_16k)
    return orig_sr, channels, float(info.duration), rms, wave_16k


def _compute_peak_window_bounds(wave_16k: np.ndarray, sr: int = 16000) -> Tuple[float, float, float]:
    """Return peak 1.0s window start/end seconds and window-to-clip RMS contrast ratio."""
    target = sr
    if len(wave_16k) <= target:
        return 0.0, round(len(wave_16k) / sr, 3), 1.0
    abs_arr = np.abs(wave_16k)
    k = np.ones(min(len(wave_16k), target // 4), dtype=np.float32)
    energy = np.convolve(abs_arr, k, mode="same")
    peak_center = int(np.argmax(energy))
    start = max(0, min(peak_center - target // 2, len(wave_16k) - target))
    win = wave_16k[start : start + target]
    full_rms = compute_rms(wave_16k)
    win_rms = compute_rms(win)
    ratio = win_rms / max(full_rms, 1e-8)
    return round(start / sr, 3), round((start + target) / sr, 3), round(ratio, 3)


def _collect_entries(lookups: Dict[str, Any]) -> Tuple[List[DatasetEntry], List[DatasetEntry]]:
    """
    Scan dataset/raw/{bachao,background,noise} and separate valid entries from
    rejected/excluded entries (such as muted spk01_1797088472_001.wav).
    """
    valid_entries: List[DatasetEntry] = []
    rejected_entries: List[DatasetEntry] = []
    seen_file_hashes: Set[str] = set()
    seen_pcm_hashes: Set[str] = set()

    for cls_name, folder_name in DATASET_CONFIG.raw_folder_map.items():
        cls_dir = PATHS.raw_dir / folder_name
        if not cls_dir.exists():
            continue

        for wav_path in sorted(cls_dir.rglob("*.wav")):
            rel_path = str(wav_path.relative_to(PATHS.base_dir)).replace("\\", "/")
            fhash = _file_sha256(wav_path)

            try:
                orig_sr, channels, dur, rms, wave_16k = _inspect_audio_metadata(wav_path)
            except Exception as exc:
                rejected_entries.append(
                    DatasetEntry(
                        filename=wav_path.name,
                        local_file_path=rel_path,
                        original_dataset="Unreadable / Unknown",
                        original_source_path=rel_path,
                        class_label=cls_name,
                        speaker_id="",
                        emotion_label="",
                        environmental_category="",
                        original_sample_rate=0,
                        processed_sample_rate=AUDIO_CONFIG.sample_rate,
                        num_channels=0,
                        duration_sec=0.0,
                        sha256_hash=fhash,
                        license_attribution="Unknown",
                        processing_status="EXCLUDED_UNREADABLE",
                        review_status=f"REJECTED_UNREADABLE: {exc}",
                        group_id=f"rejected_{wav_path.stem}",
                        rms_energy=0.0,
                    )
                )
                continue

            pcm_hash = hashlib.sha256(wave_16k.astype(np.float32).tobytes()).hexdigest()

            # Check root-level or muted silent recordings honestly
            if rms < AUDIO_CONFIG.min_rms_energy:
                rejected_entries.append(
                    DatasetEntry(
                        filename=wav_path.name,
                        local_file_path=rel_path,
                        original_dataset="Local Microphone Capture (Muted/Silent)",
                        original_source_path=rel_path,
                        class_label=cls_name,
                        speaker_id="",
                        emotion_label="",
                        environmental_category="",
                        original_sample_rate=orig_sr,
                        processed_sample_rate=AUDIO_CONFIG.sample_rate,
                        num_channels=channels,
                        duration_sec=round(dur, 4),
                        sha256_hash=fhash,
                        license_attribution="Local test capture (excluded)",
                        processing_status="EXCLUDED_SILENT",
                        review_status="REJECTED_MUTED_SILENCE (RMS below speech/audio floor)",
                        group_id=f"rejected_{wav_path.stem}",
                        rms_energy=round(rms, 6),
                    )
                )
                continue

            if fhash in seen_file_hashes or pcm_hash in seen_pcm_hashes:
                rejected_entries.append(
                    DatasetEntry(
                        filename=wav_path.name,
                        local_file_path=rel_path,
                        original_dataset="Duplicate",
                        original_source_path=rel_path,
                        class_label=cls_name,
                        speaker_id="",
                        emotion_label="",
                        environmental_category="",
                        original_sample_rate=orig_sr,
                        processed_sample_rate=AUDIO_CONFIG.sample_rate,
                        num_channels=channels,
                        duration_sec=round(dur, 4),
                        sha256_hash=fhash,
                        license_attribution="Duplicate",
                        processing_status="EXCLUDED_DUPLICATE",
                        review_status="REJECTED_DUPLICATE_HASH",
                        group_id=f"dup_{wav_path.stem}",
                        rms_energy=round(rms, 6),
                    )
                )
                continue

            seen_file_hashes.add(fhash)
            seen_pcm_hashes.add(pcm_hash)

            # Build authentic source metadata per class
            if cls_name == "BACHAAO":
                # Parse EmoSpeech schema: <kw>-<env>-<emotion>-<ts>-<speaker_hash>.wav
                subcat = wav_path.parent.name
                tokens = wav_path.stem.split("-")
                if len(tokens) >= 5 and tokens[0].lower() in {"bacho", "bachao"}:
                    env_tag = tokens[1]
                    emo = tokens[2]
                    spk_raw = tokens[4]
                    is_unknown = spk_raw == UNKNOWN_EMOSPEECH_HASH
                    spk_id = "unknown_user" if is_unknown else spk_raw
                    group_id = (
                        "emospeech_unknown_user_group"
                        if is_unknown
                        else f"emospeech_spk_{spk_raw[:16]}"
                    )
                    # Determine original repo location folder
                    orig_loc_map = {
                        "20190710134652": "Railway",
                        "20190710143645": "Near Lake",
                        "20190708165335": "Roads",
                        "20190709085906": "House",
                        "20190622153608": "Misc",
                    }
                    loc_label = orig_loc_map.get(tokens[3], "webservice")
                    orig_src = f"{loc_label}/{wav_path.name}"
                    w_start, w_end, ratio = _compute_peak_window_bounds(wave_16k)
                    review = (
                        "REVIEW_RECOMMENDED_LOW_CONTRAST"
                        if ratio < 1.30
                        else "VERIFIED_PEAK_WINDOW"
                    )
                    valid_entries.append(
                        DatasetEntry(
                            filename=wav_path.name,
                            local_file_path=rel_path,
                            original_dataset="Indian EmoSpeech Command Dataset v0.1 (RakshakTeam)",
                            original_source_path=orig_src,
                            class_label="BACHAAO",
                            speaker_id=spk_id,
                            emotion_label=emo,
                            environmental_category=f"{loc_label} ({env_tag}; folder={subcat})",
                            original_sample_rate=orig_sr,
                            processed_sample_rate=AUDIO_CONFIG.sample_rate,
                            num_channels=channels,
                            duration_sec=round(dur, 4),
                            sha256_hash=fhash,
                            license_attribution="CC BY-NC-SA 4.0 (Banga et al., 2019; Non-Commercial)",
                            processing_status="PENDING",
                            review_status=review,
                            group_id=group_id,
                            rms_energy=round(rms, 6),
                            peak_window_start_sec=w_start,
                            peak_window_end_sec=w_end,
                            energy_contrast_ratio=ratio,
                        )
                    )
                else:
                    # Non-EmoSpeech file inside bachao/ without verified positive provenance
                    rejected_entries.append(
                        DatasetEntry(
                            filename=wav_path.name,
                            local_file_path=rel_path,
                            original_dataset="Unverified Local Recording",
                            original_source_path=rel_path,
                            class_label="BACHAAO",
                            speaker_id="",
                            emotion_label="",
                            environmental_category="",
                            original_sample_rate=orig_sr,
                            processed_sample_rate=AUDIO_CONFIG.sample_rate,
                            num_channels=channels,
                            duration_sec=round(dur, 4),
                            sha256_hash=fhash,
                            license_attribution="Local recording",
                            processing_status="EXCLUDED_UNVERIFIED",
                            review_status="NEEDS_MANUAL_REVIEW (unverified positive provenance)",
                            group_id=f"unverified_{wav_path.stem}",
                            rms_energy=round(rms, 6),
                        )
                    )

            elif cls_name == "BACKGROUND":
                if wav_path.name in lookups["fleurs"]:
                    meta = lookups["fleurs"][wav_path.name]
                    # FLEURS does not provide speaker IDs; group by unique recording/sentence
                    group_id = f"fleurs_rec_{meta['sentence_id']}_{Path(meta['orig_filename']).stem}"
                    valid_entries.append(
                        DatasetEntry(
                            filename=wav_path.name,
                            local_file_path=rel_path,
                            original_dataset="Google FLEURS (hi_in/dev)",
                            original_source_path=f"data/hi_in/audio/dev/{meta['orig_filename']} (sentence_id={meta['sentence_id']})",
                            class_label="BACKGROUND",
                            speaker_id="",  # Unavailable in FLEURS; do not invent
                            emotion_label="neutral_read_speech",
                            environmental_category=f"hindi_speech (gender={meta['gender']})",
                            original_sample_rate=orig_sr,
                            processed_sample_rate=AUDIO_CONFIG.sample_rate,
                            num_channels=channels,
                            duration_sec=round(dur, 4),
                            sha256_hash=fhash,
                            license_attribution="CC BY 4.0 (Conneau et al., Google FLEURS)",
                            processing_status="PENDING",
                            review_status="VERIFIED_TRANSCRIPT_NO_KEYWORD",
                            group_id=group_id,
                            rms_energy=round(rms, 6),
                        )
                    )
                elif wav_path.name in lookups["msc"]:
                    meta = lookups["msc"][wav_path.name]
                    spk_id = meta["speaker_id"]
                    valid_entries.append(
                        DatasetEntry(
                            filename=wav_path.name,
                            local_file_path=rel_path,
                            original_dataset="Google Speech Commands (mini_speech_commands)",
                            original_source_path=meta["original_path"],
                            class_label="BACKGROUND",
                            speaker_id=spk_id,
                            emotion_label="neutral_command_speech",
                            environmental_category=f"english_command (word={meta['word']})",
                            original_sample_rate=orig_sr,
                            processed_sample_rate=AUDIO_CONFIG.sample_rate,
                            num_channels=channels,
                            duration_sec=round(dur, 4),
                            sha256_hash=fhash,
                            license_attribution="CC BY 4.0 (Warden, Google Speech Commands)",
                            processing_status="PENDING",
                            review_status="VERIFIED_NON_EMERGENCY_WORD",
                            group_id=f"msc_spk_{spk_id}",
                            rms_energy=round(rms, 6),
                        )
                    )

            elif cls_name == "NOISE":
                if wav_path.name in lookups["esc50"]:
                    meta = lookups["esc50"][wav_path.name]
                    lic = (
                        "CC BY 3.0 (ESC-10 subset; Piczak, ESC-50)"
                        if meta["esc10"]
                        else "CC BY-NC 3.0 (Piczak, ESC-50; Non-Commercial)"
                    )
                    valid_entries.append(
                        DatasetEntry(
                            filename=wav_path.name,
                            local_file_path=rel_path,
                            original_dataset="ESC-50 Environmental Sound Classification",
                            original_source_path=f"audio/{meta['orig_filename']} (src_file={meta['src_file']}, fold={meta['fold']})",
                            class_label="NOISE",
                            speaker_id="",
                            emotion_label="non_speech",
                            environmental_category=f"{meta['subcategory']} / {meta['category']}",
                            original_sample_rate=orig_sr,
                            processed_sample_rate=AUDIO_CONFIG.sample_rate,
                            num_channels=channels,
                            duration_sec=round(dur, 4),
                            sha256_hash=fhash,
                            license_attribution=lic,
                            processing_status="PENDING",
                            review_status="VERIFIED_NON_SPEECH_NOISE",
                            group_id=f"esc50_src_{meta['src_file']}",
                            rms_energy=round(rms, 6),
                        )
                    )

    return valid_entries, rejected_entries


def _assign_group_splits(entries: List[DatasetEntry], seed: int = 42) -> Dict[str, List[DatasetEntry]]:
    """
    Enforce strict group-aware train (70%) / validation (15%) / test (15%) splits.
    - All clips sharing a group_id stay strictly in ONE split.
    - Unknown-speaker group in BACHAAO is confined to train so val/test hold
      exclusively distinct known speakers.
    """
    rng = np.random.default_rng(seed)
    splits: Dict[str, List[DatasetEntry]] = {"train": [], "validation": [], "test": []}

    by_class: Dict[str, List[DatasetEntry]] = defaultdict(list)
    for e in entries:
        by_class[e.class_label].append(e)

    # 1. BACHAAO: deterministic speaker-independent split across emotions
    bachao_items = by_class.get("BACHAAO", [])
    unknown_group = [e for e in bachao_items if e.group_id == "emospeech_unknown_user_group"]
    known_bachao = [e for e in bachao_items if e.group_id != "emospeech_unknown_user_group"]

    # Keep entire unknown_user group together in train
    for e in unknown_group:
        e.split = "train"
        e.processing_status = "PROCESSED_TRAIN"
        splits["train"].append(e)

    # Stratify validation (3) and test (3) across calm, fearful, angry known speakers
    by_emo: Dict[str, List[DatasetEntry]] = defaultdict(list)
    for e in known_bachao:
        by_emo[e.emotion_label].append(e)

    assigned_ids: Set[str] = set()
    for emo in ("calm", "fearful", "angry"):
        emo_pool = sorted(by_emo.get(emo, []), key=lambda x: x.group_id)
        idx_perm = rng.permutation(len(emo_pool))
        emo_shuffled = [emo_pool[i] for i in idx_perm]
        if len(emo_shuffled) >= 2:
            val_e = emo_shuffled[0]
            test_e = emo_shuffled[1]
            val_e.split = "validation"
            val_e.processing_status = "PROCESSED_VALIDATION"
            splits["validation"].append(val_e)
            assigned_ids.add(val_e.sha256_hash)

            test_e.split = "test"
            test_e.processing_status = "PROCESSED_TEST"
            splits["test"].append(test_e)
            assigned_ids.add(test_e.sha256_hash)

    for e in known_bachao:
        if e.sha256_hash not in assigned_ids:
            e.split = "train"
            e.processing_status = "PROCESSED_TRAIN"
            splits["train"].append(e)

    # 2. BACKGROUND & NOISE: group-aware stratified split (~70/15/15)
    for cls_name in ("BACKGROUND", "NOISE"):
        cls_items = by_class.get(cls_name, [])
        # Stratify by broad subgroup (e.g., hindi vs english, or noise subcategory)
        subgroups: Dict[str, List[DatasetEntry]] = defaultdict(list)
        for e in cls_items:
            subkey = e.environmental_category.split("/")[0].split("(")[0].strip()
            subgroups[subkey].append(e)

        for _, sub_items in sorted(subgroups.items()):
            grp_map: Dict[str, List[DatasetEntry]] = defaultdict(list)
            for e in sub_items:
                grp_map[e.group_id].append(e)
            grp_keys = sorted(grp_map.keys())
            perm = rng.permutation(len(grp_keys))
            grp_keys = [grp_keys[i] for i in perm]

            n_total = len(sub_items)
            target_val = max(1, int(round(n_total * 0.15)))
            target_test = max(1, int(round(n_total * 0.15)))
            val_cnt = 0
            test_cnt = 0

            for idx, gkey in enumerate(grp_keys):
                members = grp_map[gkey]
                remaining_groups = len(grp_keys) - idx
                if test_cnt < target_test and remaining_groups > 2:
                    target_split = "test"
                    test_cnt += len(members)
                elif val_cnt < target_val and remaining_groups > 1:
                    target_split = "validation"
                    val_cnt += len(members)
                else:
                    target_split = "train"

                for m in members:
                    m.split = target_split
                    m.processing_status = f"PROCESSED_{target_split.upper()}"
                    splits[target_split].append(m)

    return splits


def _write_split_csvs(splits: Dict[str, List[DatasetEntry]]) -> None:
    splits_dir = PATHS.dataset_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    cols = [
        "filename",
        "local_file_path",
        "processed_file_path",
        "class_label",
        "group_id",
        "speaker_id",
        "original_dataset",
        "original_source_path",
        "emotion_label",
        "environmental_category",
        "duration_sec",
        "original_sample_rate",
        "processed_sample_rate",
        "sha256_hash",
        "review_status",
    ]
    for split_name, items in splits.items():
        out_csv = splits_dir / f"{split_name}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            for e in items:
                writer.writerow(
                    {
                        "filename": e.filename,
                        "local_file_path": e.local_file_path,
                        "processed_file_path": e.processed_file_path,
                        "class_label": e.class_label,
                        "group_id": e.group_id,
                        "speaker_id": e.speaker_id,
                        "original_dataset": e.original_dataset,
                        "original_source_path": e.original_source_path,
                        "emotion_label": e.emotion_label,
                        "environmental_category": e.environmental_category,
                        "duration_sec": e.duration_sec,
                        "original_sample_rate": e.original_sample_rate,
                        "processed_sample_rate": e.processed_sample_rate,
                        "sha256_hash": e.sha256_hash,
                        "review_status": e.review_status,
                    }
                )


def _write_manifest(all_entries: List[DatasetEntry]) -> None:
    manifest_path = PATHS.dataset_dir / "manifest.csv"
    cols = [
        "filename",
        "local_file_path",
        "original_dataset",
        "original_source_path",
        "class_label",
        "speaker_id",
        "emotion_label",
        "environmental_category",
        "original_sample_rate",
        "processed_sample_rate",
        "num_channels",
        "duration_sec",
        "sha256_hash",
        "license_attribution",
        "processing_status",
        "review_status",
        "group_id",
        "split",
        "processed_file_path",
        "mfcc_shape",
        "rms_energy",
        "peak_window_start_sec",
        "peak_window_end_sec",
        "energy_contrast_ratio",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for e in all_entries:
            writer.writerow(e.__dict__)


def _write_docs(summary: Dict[str, Any], valid_entries: List[DatasetEntry], rejected_entries: List[DatasetEntry]) -> None:
    # 1. SOURCE_AND_LICENSE.md
    lic_doc = """# Dataset Sources, Licenses, and Attribution

Every audio sample in HelpWord retains its authentic upstream license and attribution. No commercial rights are assumed where upstream licenses restrict commercial usage.

---

## 1. BACHAAO Class — Indian EmoSpeech Command Dataset (v0.1)

- **Repository:** https://github.com/RakshakTeam/emospeech-dataset-v1
- **License:** **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**
- **Commercial Use:** **PROHIBITED** (Non-Commercial restriction). Any derivative models or datasets built with these recordings must retain CC BY-NC-SA 4.0 and credit the original authors.
- **Selected Samples:** 20 recordings (`calm`: 5, `fearful`: 5, `angry`: 5, `different_backgrounds`: 5).
- **Citation:**
  ```bibtex
  @misc{1910.13801,
    Author = {Subham Banga and Ujjwal Upadhyay and Piyush Agarwal and Aniket Sharma and Prerana Mukherjee},
    Title  = {Indian EmoSpeech Command Dataset: A dataset for emotion based speech recognition in the wild},
    Year   = {2019},
    Eprint = {arXiv:1910.13801}
  }
  ```

---

## 2. BACKGROUND Class (Hindi Speech) — Google FLEURS (`hi_in`)

- **Repository:** https://huggingface.co/datasets/google/fleurs (`data/hi_in/dev.tsv`, `data/hi_in/audio/dev.tar.gz`)
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Commercial Use:** Permitted under CC BY 4.0 provided appropriate attribution is preserved.
- **Selected Samples:** 80 Hindi recordings (40 `FEMALE`, 40 `MALE`, 80 distinct sentences), verified by transcript exclusion not to contain `बचाओ`, `बचो`, `मदद`, `bachao`, `bacho`, or `help`.
- **Citation:**
  ```bibtex
  @inproceedings{conneau2023fleurs,
    title     = {FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech},
    author    = {Conneau, Alexis and Ma, Min and Khanuja, Simran and Zhang, Yu and Axelrod, Vera and Dalmia, Siddharth and Riesa, Jason and Rivera, Clara and Bapna, Ankur},
    booktitle = {2022 IEEE Spoken Language Technology Workshop (SLT)},
    year      = {2023}
  }
  ```

---

## 3. BACKGROUND Class (General Speech) — Google Speech Commands (`mini_speech_commands`)

- **Source:** http://download.tensorflow.org/data/mini_speech_commands.zip
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Selected Samples:** 20 non-emergency single-word utterances (`down`, `go`, `left`, `right`, `up`, `yes`) across 20 unique speaker hashes.
- **Citation:** Warden, P. (2018). *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*. arXiv:1804.03209.

---

## 4. NOISE Class — ESC-50: Dataset for Environmental Sound Classification

- **Repository:** https://github.com/karolpiczak/ESC-50
- **License:** **Creative Commons Attribution-NonCommercial 3.0 Unported (CC BY-NC 3.0)** for the full ESC-50 dataset; clips belonging to the **ESC-10** subset are additionally available under **CC BY 3.0**.
- **Commercial Use:** **PROHIBITED** for the full ESC-50 subset due to CC BY-NC 3.0.
- **Selected Samples:** 100 environmental noise clips across 5 subcategories (`traffic`: 20, `household`: 20, `weather`: 20, `public_places`: 20, `miscellaneous`: 20), spanning 100 distinct Freesound `src_file` IDs. Upstream Freesound clip credits are preserved in `dataset/external/esc50/LICENSE`.
- **Citation:**
  ```bibtex
  @inproceedings{piczak2015esc,
    title     = {ESC: Dataset for Environmental Sound Classification},
    author    = {Piczak, Karol J.},
    booktitle = {Proceedings of the 23rd Annual ACM Conference on Multimedia},
    year      = {2015}
  }
  ```
"""
    (PATHS.dataset_dir / "SOURCE_AND_LICENSE.md").write_text(lic_doc, encoding="utf-8")

    # 2. DATASET_README.md
    split_dist = summary["original_split_distribution"]
    proc_dist = summary["processed_split_distribution"]
    readme = f"""# HelpWord Complete 3-Class Audio Dataset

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

- **Total Valid Original Recordings:** `{summary['total_valid_original_recordings']}` (`BACHAAO`: `{summary['original_class_counts']['BACHAAO']}`, `BACKGROUND`: `{summary['original_class_counts']['BACKGROUND']}`, `NOISE`: `{summary['original_class_counts']['NOISE']}`)
- **Excluded / Rejected Root Files:** `{summary['total_excluded_files']}` (specifically `dataset/raw/bachao/spk01_1797088472_001.wav`, excluded due to muted near-zero RMS=`1.5e-05` and unverified provenance)

| Split | BACHAAO (orig) | BACKGROUND (orig) | NOISE (orig) | Total Orig | Processed WAVs (incl. train-only augs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **train** | {split_dist['train']['BACHAAO']} | {split_dist['train']['BACKGROUND']} | {split_dist['train']['NOISE']} | {sum(split_dist['train'].values())} | {sum(proc_dist['train'].values())} |
| **validation** | {split_dist['validation']['BACHAAO']} | {split_dist['validation']['BACKGROUND']} | {split_dist['validation']['NOISE']} | {sum(split_dist['validation'].values())} | {sum(proc_dist['validation'].values())} |
| **test** | {split_dist['test']['BACHAAO']} | {split_dist['test']['BACKGROUND']} | {split_dist['test']['NOISE']} | {sum(split_dist['test'].values())} | {sum(proc_dist['test'].values())} |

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
"""
    (PATHS.dataset_dir / "DATASET_README.md").write_text(readme, encoding="utf-8")


def prepare_and_validate_dataset() -> Dict[str, Any]:
    """Run the complete end-to-end dataset standardization, splitting, MFCC check, and validation."""
    lookups = _load_upstream_lookups()
    valid_entries, rejected_entries = _collect_entries(lookups)

    # Check required classes exist
    counts_by_cls = Counter(e.class_label for e in valid_entries)
    if any(counts_by_cls[c] == 0 for c in DATASET_CONFIG.class_names):
        raise RuntimeError(f"Missing required class data: {dict(counts_by_cls)}")

    # Group-aware split assignment
    splits = _assign_group_splits(valid_entries, seed=DATASET_CONFIG.random_seed)

    # Verify zero group overlap and zero known-speaker overlap across splits
    split_groups = {
        s: {e.group_id for e in items} for s, items in splits.items()
    }
    split_known_speakers = {
        s: {e.speaker_id for e in items if e.speaker_id and e.speaker_id != "unknown_user"}
        for s, items in splits.items()
    }
    split_sources = {
        s: {e.original_source_path for e in items} for s, items in splits.items()
    }
    group_overlap = (
        (split_groups["train"] & split_groups["validation"])
        | (split_groups["train"] & split_groups["test"])
        | (split_groups["validation"] & split_groups["test"])
    )
    speaker_overlap = (
        (split_known_speakers["train"] & split_known_speakers["validation"])
        | (split_known_speakers["train"] & split_known_speakers["test"])
        | (split_known_speakers["validation"] & split_known_speakers["test"])
    )
    source_overlap = (
        (split_sources["train"] & split_sources["validation"])
        | (split_sources["train"] & split_sources["test"])
        | (split_sources["validation"] & split_sources["test"])
    )
    if group_overlap or speaker_overlap or source_overlap:
        raise AssertionError(
            f"Leakage detected! group={group_overlap}, spk={speaker_overlap}, src={source_overlap}"
        )

    # Regenerate standardized processed copies under dataset/processed/
    proc_root = PATHS.processed_dir
    if proc_root.exists():
        shutil.rmtree(proc_root)
    for split_name in ("train", "validation", "test"):
        for cls_name in DATASET_CONFIG.class_names:
            (proc_root / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    # Build train-only NOISE waveform pool for optional training augmentation
    train_noise_pool: List[np.ndarray] = []
    for e in splits["train"]:
        if e.class_label == "NOISE":
            w, _ = load_audio(PATHS.base_dir / e.local_file_path, target_sr=AUDIO_CONFIG.sample_rate)
            train_noise_pool.append(
                remove_dc_and_normalize(pad_or_crop_window(w, AUDIO_CONFIG.target_num_samples))
            )

    rng = np.random.default_rng(DATASET_CONFIG.random_seed)
    proc_counts: Dict[str, Dict[str, int]] = {
        s: {c: 0 for c in DATASET_CONFIG.class_names} for s in ("train", "validation", "test")
    }
    mfcc_shapes_seen: Set[str] = set()
    mfcc_failures: List[str] = []
    example_waves: Dict[str, np.ndarray] = {}

    for split_name, items in splits.items():
        for idx, e in enumerate(items):
            raw_path = PATHS.base_dir / e.local_file_path
            wave_16k, _ = load_audio(raw_path, target_sr=AUDIO_CONFIG.sample_rate)
            clipped = remove_dc_and_normalize(
                pad_or_crop_window(wave_16k, AUDIO_CONFIG.target_num_samples),
                min_rms_energy=AUDIO_CONFIG.min_rms_energy,
            )

            if e.class_label not in example_waves and split_name == "train":
                example_waves[e.class_label] = clipped

            out_name = f"{e.class_label.lower()}_{idx:04d}_{raw_path.stem}.wav"
            out_path = proc_root / split_name / e.class_label / out_name
            sf.write(str(out_path), clipped, AUDIO_CONFIG.sample_rate, subtype="PCM_16")
            e.processed_file_path = str(out_path.relative_to(PATHS.base_dir)).replace("\\", "/")
            proc_counts[split_name][e.class_label] += 1

            # Verify canonical MFCC extraction on standardized copy
            try:
                mfcc = extract_mfcc_features(clipped, config=AUDIO_CONFIG, already_preprocessed=True)
                shape_str = str(tuple(mfcc.shape))
                e.mfcc_shape = shape_str
                mfcc_shapes_seen.add(shape_str)
                if not np.all(np.isfinite(mfcc)):
                    mfcc_failures.append(e.local_file_path)
            except Exception as exc:
                mfcc_failures.append(f"{e.local_file_path}: {exc}")

            # Train-only augmentation (more augmentations on small BACHAAO train split)
            if split_name == "train" and DATASET_CONFIG.augment_train:
                n_augs = 5 if e.class_label == "BACHAAO" else 1
                for aug_i in range(n_augs):
                    aug_wave = _augment_waveform(
                        clipped,
                        rng=rng,
                        sample_rate=AUDIO_CONFIG.sample_rate,
                        noise_pool=train_noise_pool,
                    )
                    aug_name = f"{e.class_label.lower()}_{idx:04d}_aug{aug_i}_{raw_path.stem}.wav"
                    aug_path = proc_root / "train" / e.class_label / aug_name
                    sf.write(str(aug_path), aug_wave, AUDIO_CONFIG.sample_rate, subtype="PCM_16")
                    proc_counts["train"][e.class_label] += 1

    # Generate visual artifacts (class distribution + MFCC & spectrogram comparisons)
    orig_split_counts = {
        s: {c: sum(1 for e in items if e.class_label == c) for c in DATASET_CONFIG.class_names}
        for s, items in splits.items()
    }
    _plot_class_distribution(
        dict(counts_by_cls),
        proc_counts,
        PATHS.plots_dir / "class_distribution.png",
    )
    if len(example_waves) == 3:
        plot_class_examples(
            example_waves,
            mfcc_output_path=PATHS.plots_dir / "mfcc_examples.png",
            spectrogram_output_path=PATHS.plots_dir / "spectrogram_examples.png",
        )

    all_entries = valid_entries + rejected_entries
    _write_manifest(all_entries)
    _write_split_csvs(splits)

    durations = [e.duration_sec for e in valid_entries]
    orig_srs = Counter(e.original_sample_rate for e in valid_entries)
    source_counts = Counter(e.original_dataset for e in valid_entries)
    review_items = [
        {
            "filename": e.filename,
            "local_file_path": e.local_file_path,
            "class_label": e.class_label,
            "review_status": e.review_status,
            "processing_status": e.processing_status,
            "rms_energy": e.rms_energy,
        }
        for e in all_entries
        if e.review_status.startswith(("REVIEW_", "REJECTED_", "NEEDS_"))
    ]

    expected_mfcc_shape = str((AUDIO_CONFIG.n_mfcc, AUDIO_CONFIG.expected_num_frames, 1))
    validation_passed = (
        len(mfcc_failures) == 0
        and mfcc_shapes_seen == {expected_mfcc_shape}
        and len(group_overlap) == 0
        and len(speaker_overlap) == 0
        and len(source_overlap) == 0
        and all(counts_by_cls[c] > 0 for c in DATASET_CONFIG.class_names)
    )

    summary: Dict[str, Any] = {
        "validation_passed": validation_passed,
        "total_valid_original_recordings": len(valid_entries),
        "total_excluded_files": len(rejected_entries),
        "original_class_counts": {c: counts_by_cls[c] for c in DATASET_CONFIG.class_names},
        "original_split_distribution": orig_split_counts,
        "processed_split_distribution": proc_counts,
        "speakers_per_split": {
            s: len({e.speaker_id for e in items if e.speaker_id})
            for s, items in splits.items()
        },
        "groups_per_split": {s: len(g) for s, g in split_groups.items()},
        "known_speaker_overlap_count": len(speaker_overlap),
        "group_overlap_count": len(group_overlap),
        "source_overlap_count": len(source_overlap),
        "zero_leakage_confirmed": (len(group_overlap) == 0 and len(speaker_overlap) == 0 and len(source_overlap) == 0),
        "source_distribution": dict(source_counts),
        "original_sample_rate_distribution_hz": {str(k): v for k, v in sorted(orig_srs.items())},
        "standardized_sample_rate_hz": AUDIO_CONFIG.sample_rate,
        "duration_stats_sec": {
            "min": round(min(durations), 4),
            "max": round(max(durations), 4),
            "mean": round(float(np.mean(durations)), 4),
        },
        "mfcc_expected_shape": expected_mfcc_shape,
        "mfcc_shapes_verified": sorted(mfcc_shapes_seen),
        "mfcc_failures": mfcc_failures,
        "files_requiring_review_or_excluded": review_items,
        "limitations": [
            "Only 20 verified BACHAAO recordings are available (14 train, 3 validation, 3 test).",
            "All 5 unknown_user EmoSpeech recordings are kept together in train to prevent unknown-speaker leakage.",
            "Google FLEURS hi_in does not provide speaker IDs; splits are grouped by unique sentence/recording ID.",
            "EmoSpeech (CC BY-NC-SA 4.0) and ESC-50 (CC BY-NC 3.0) prohibit unrestricted commercial use.",
        ],
    }

    PATHS.outputs_dir.mkdir(parents=True, exist_ok=True)
    (PATHS.outputs_dir / "dataset_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    # Keep dataset_summary.json synchronized as well
    (PATHS.outputs_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _write_docs(summary, valid_entries, rejected_entries)
    return summary


def main() -> None:
    summary = prepare_and_validate_dataset()
    print(json.dumps(summary, indent=2))
    if not summary["validation_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
