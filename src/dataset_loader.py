"""
Reproducible Dataset Engineering Pipeline for HelpWord.

Responsibilities:
- Optional download of Google Speech Commands (mini_speech_commands.zip) for
  legitimate general speech (BACKGROUND) examples.
- Validation and removal of corrupted, silent, or invalid WAV files.
- SHA-256 deduplication so identical clips never leak across splits.
- Speaker-independent train / validation / test splitting.
- Train-only acoustic data augmentation (noise mixing, time shift, gain,
  limited pitch shift) that preserves keyword intelligibility.
- Standardized 16 kHz mono 1-second WAV export under dataset/processed/.
- Dataset summary JSON and class distribution plot generation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config.settings import AUDIO_CONFIG, DATASET_CONFIG, PATHS, AudioConfig, DatasetConfig
from src.preprocessing import compute_rms, load_audio, pad_or_crop_window, remove_dc_and_normalize

logger = logging.getLogger(__name__)

MINI_SPEECH_COMMANDS_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
)


@dataclass
class AudioFileRecord:
    path: Path
    label: str
    speaker_id: str
    content_hash: str
    duration_sec: float
    original_sr: int
    rms_energy: float


def infer_speaker_id(file_path: Path) -> str:
    """
    Infer speaker identifier from filename convention:
    - Speech Commands: '<speaker_hash>_nohash_<idx>.wav' -> '<speaker_hash>'
    - EmoSpeech: '<kw>-<env>-<emotion>-<timestamp>-<speaker_hash>.wav' -> '<speaker_hash>'
    - HelpWord self-recorder: '<speaker>_<timestamp>_<idx>.wav' -> '<speaker>'
    """
    stem = file_path.stem
    if "_nohash_" in stem:
        return stem.split("_nohash_")[0]
    hyphen_parts = stem.split("-")
    if len(hyphen_parts) >= 5 and len(hyphen_parts[-1]) >= 16:
        return hyphen_parts[-1]
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0]:
        return parts[0]
    return stem


def _hash_audio_array(audio: np.ndarray) -> str:
    arr = np.asarray(audio, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def download_mini_speech_commands(
    target_root: Optional[Path] = None,
    max_background_clips: int = 300,
) -> Dict[str, Any]:
    """
    Download and extract Google mini_speech_commands.zip into dataset/external/,
    then copy up to `max_background_clips` real human speech clips into
    dataset/raw/background/ as legitimate general speech negative examples.
    """
    external_dir = (target_root or PATHS.dataset_dir) / "external"
    external_dir.mkdir(parents=True, exist_ok=True)
    zip_path = external_dir / "mini_speech_commands.zip"
    extract_dir = external_dir / "mini_speech_commands"

    if not extract_dir.exists():
        if not zip_path.exists():
            logger.info("Downloading mini_speech_commands.zip from %s", MINI_SPEECH_COMMANDS_URL)
            urllib.request.urlretrieve(MINI_SPEECH_COMMANDS_URL, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(str(external_dir))

    bg_raw_dir = PATHS.raw_dir / DATASET_CONFIG.raw_folder_map["BACKGROUND"]
    bg_raw_dir.mkdir(parents=True, exist_ok=True)

    speech_folders = [
        p for p in extract_dir.iterdir() if p.is_dir() and not p.name.startswith("_")
    ]
    copied = 0
    per_word_limit = max(1, max_background_clips // max(1, len(speech_folders)))

    for folder in sorted(speech_folders):
        wavs = sorted(folder.glob("*.wav"))[:per_word_limit]
        for wav in wavs:
            dest_name = f"{folder.name}_{wav.name}"
            dest_path = bg_raw_dir / dest_name
            if not dest_path.exists():
                shutil.copy2(wav, dest_path)
                copied += 1
            if copied >= max_background_clips:
                break
        if copied >= max_background_clips:
            break

    return {
        "source": MINI_SPEECH_COMMANDS_URL,
        "extract_dir": str(extract_dir),
        "copied_background_clips": copied,
        "target_dir": str(bg_raw_dir),
    }


def _augment_waveform(
    audio: np.ndarray,
    rng: np.random.Generator,
    sample_rate: int,
    noise_pool: List[np.ndarray],
) -> np.ndarray:
    """
    Apply label-preserving acoustic augmentations to a training clip:
    - Moderate background noise addition
    - Small time shift (±80 ms)
    - Volume scaling (0.70 to 1.25)
    - Optional mild pitch shift (±1.2 semitones)
    """
    augmented = audio.copy()

    # 1. Small time shift
    max_shift = int(0.08 * sample_rate)
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift > 0:
        augmented = np.pad(augmented, (shift, 0), mode="constant")[: len(audio)]
    elif shift < 0:
        augmented = np.pad(augmented, (0, -shift), mode="constant")[-shift:]

    # 2. Limited pitch shift (50% probability so we keep compute brisk)
    if rng.random() < 0.5:
        n_steps = float(rng.uniform(-1.2, 1.2))
        augmented = librosa.effects.pitch_shift(
            augmented.astype(np.float32), sr=sample_rate, n_steps=n_steps
        )
        augmented = pad_or_crop_window(augmented, len(audio))

    # 3. Moderate background noise mixing
    if noise_pool and rng.random() < 0.75:
        noise = noise_pool[int(rng.integers(0, len(noise_pool)))]
        noise = pad_or_crop_window(noise, len(audio))
        sig_rms = compute_rms(augmented)
        noise_rms = compute_rms(noise)
        if sig_rms > 1e-5 and noise_rms > 1e-5:
            snr_db = float(rng.uniform(10.0, 22.0))
            target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            augmented = augmented + noise * (target_noise_rms / noise_rms)

    # 4. Volume variation
    gain = float(rng.uniform(0.70, 1.25))
    augmented = augmented * gain
    return np.clip(augmented, -1.0, 1.0).astype(np.float32)


def _split_records_speaker_independent(
    records: List[AudioFileRecord],
    split_ratios: Tuple[float, float, float],
    seed: int,
) -> Tuple[Dict[str, List[AudioFileRecord]], Dict[str, Any]]:
    """
    Split records per class into train/validation/test trying to keep each
    speaker_id confined to a single split.
    """
    rng = np.random.default_rng(seed)
    splits: Dict[str, List[AudioFileRecord]] = {"train": [], "validation": [], "test": []}
    speaker_notes: Dict[str, Any] = {}

    by_class: Dict[str, List[AudioFileRecord]] = defaultdict(list)
    for rec in records:
        by_class[rec.label].append(rec)

    train_r, val_r, test_r = split_ratios
    for cls_name, cls_records in by_class.items():
        by_speaker: Dict[str, List[AudioFileRecord]] = defaultdict(list)
        for rec in cls_records:
            by_speaker[rec.speaker_id].append(rec)

        speakers = list(by_speaker.keys())
        rng.shuffle(speakers)

        if len(speakers) >= 3:
            # Group-level speaker-independent split
            total = len(cls_records)
            target_val = max(1, int(round(total * val_r)))
            target_test = max(1, int(round(total * test_r)))

            # Sort speakers deterministically after shuffle, assign smallest groups to val/test first
            val_count = 0
            test_count = 0
            for idx, spk in enumerate(speakers):
                grp = by_speaker[spk]
                remaining_speakers = len(speakers) - idx
                if test_count < target_test and remaining_speakers > 2:
                    splits["test"].extend(grp)
                    test_count += len(grp)
                elif val_count < target_val and remaining_speakers > 1:
                    splits["validation"].extend(grp)
                    val_count += len(grp)
                else:
                    splits["train"].extend(grp)

            speaker_notes[cls_name] = {
                "unique_speakers": len(speakers),
                "speaker_independent": True,
            }
        else:
            # Fewer than 3 speakers: fall back to clip-level split and warn honestly
            shuffled = list(cls_records)
            rng.shuffle(shuffled)
            n = len(shuffled)
            n_test = max(1, int(round(n * test_r))) if n >= 3 else 0
            n_val = max(1, int(round(n * val_r))) if n >= 4 else 0
            n_train = max(0, n - n_val - n_test)
            splits["train"].extend(shuffled[:n_train])
            splits["validation"].extend(shuffled[n_train : n_train + n_val])
            splits["test"].extend(shuffled[n_train + n_val :])
            speaker_notes[cls_name] = {
                "unique_speakers": len(speakers),
                "speaker_independent": False,
                "note": "Fewer than 3 unique speakers; clip-level split used.",
            }

    return splits, speaker_notes


def build_processed_dataset(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    audio_config: AudioConfig = AUDIO_CONFIG,
    dataset_config: DatasetConfig = DATASET_CONFIG,
    summary_output_path: Optional[Path] = None,
    plot_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Validate raw audio, deduplicate, split into train/validation/test,
    standardize all clips to 16 kHz mono 1-second WAVs, augment train split,
    and write dataset summary + distribution plot.
    """
    raw_root = Path(raw_dir) if raw_dir is not None else PATHS.raw_dir
    proc_root = Path(processed_dir) if processed_dir is not None else PATHS.processed_dir
    summary_path = summary_output_path or (PATHS.outputs_dir / "dataset_summary.json")
    dist_plot_path = plot_output_path or (PATHS.plots_dir / "class_distribution.png")

    # Clean processed output directories before regenerating to avoid stale files
    if proc_root.exists():
        shutil.rmtree(proc_root)
    for split_name in ("train", "validation", "test"):
        for cls_name in dataset_config.class_names:
            (proc_root / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    valid_records: List[AudioFileRecord] = []
    rejected_files: List[Dict[str, str]] = []
    seen_hashes: set[str] = set()
    durations: List[float] = []
    sample_rates_seen: set[int] = set()

    for cls_name in dataset_config.class_names:
        folder_name = dataset_config.raw_folder_map[cls_name]
        cls_raw_dir = raw_root / folder_name
        if not cls_raw_dir.exists():
            cls_raw_dir.mkdir(parents=True, exist_ok=True)
            continue

        for wav_path in sorted(cls_raw_dir.rglob("*.wav")):
            try:
                info = sf.info(str(wav_path))
                orig_sr = int(info.samplerate)
                wave, sr = load_audio(wav_path, target_sr=audio_config.sample_rate)
                duration_sec = float(len(wave) / sr)
                rms = compute_rms(wave)
                if duration_sec < 0.25:
                    raise ValueError(f"Clip too short ({duration_sec:.2f}s < 0.25s)")
                # Allow low-energy clips in NOISE (quiet ambient room noise) but reject dead-zero files
                if rms < 1e-6:
                    raise ValueError("Audio is completely silent / dead-zero")
                if cls_name != "NOISE" and rms < audio_config.min_rms_energy:
                    raise ValueError(f"Speech clip RMS ({rms:.6f}) below minimum floor")

                standardized = pad_or_crop_window(wave, audio_config.target_num_samples)
                content_hash = _hash_audio_array(standardized)
                if content_hash in seen_hashes:
                    rejected_files.append(
                        {"file": str(wav_path), "reason": "Duplicate audio content hash"}
                    )
                    continue
                seen_hashes.add(content_hash)

                durations.append(duration_sec)
                sample_rates_seen.add(orig_sr)
                valid_records.append(
                    AudioFileRecord(
                        path=wav_path,
                        label=cls_name,
                        speaker_id=infer_speaker_id(wav_path),
                        content_hash=content_hash,
                        duration_sec=duration_sec,
                        original_sr=orig_sr,
                        rms_energy=rms,
                    )
                )
            except Exception as exc:
                rejected_files.append({"file": str(wav_path), "reason": str(exc)})

    splits, speaker_notes = _split_records_speaker_independent(
        valid_records,
        split_ratios=dataset_config.split_ratios,
        seed=dataset_config.random_seed,
    )

    # Build a pool of NOISE waveforms strictly from the TRAIN split for augmentation
    train_noise_pool: List[np.ndarray] = []
    for rec in splits["train"]:
        if rec.label == "NOISE":
            w, _ = load_audio(rec.path, target_sr=audio_config.sample_rate)
            train_noise_pool.append(
                remove_dc_and_normalize(pad_or_crop_window(w, audio_config.target_num_samples))
            )

    rng = np.random.default_rng(dataset_config.random_seed)
    split_counts: Dict[str, Dict[str, int]] = {
        "train": {c: 0 for c in dataset_config.class_names},
        "validation": {c: 0 for c in dataset_config.class_names},
        "test": {c: 0 for c in dataset_config.class_names},
    }

    for split_name, recs in splits.items():
        for idx, rec in enumerate(recs):
            wave, _ = load_audio(rec.path, target_sr=audio_config.sample_rate)
            clipped = remove_dc_and_normalize(
                pad_or_crop_window(wave, audio_config.target_num_samples),
                min_rms_energy=audio_config.min_rms_energy,
            )
            out_name = f"{rec.label.lower()}_{idx:04d}_{rec.path.stem}.wav"
            out_path = proc_root / split_name / rec.label / out_name
            sf.write(str(out_path), clipped, audio_config.sample_rate, subtype="PCM_16")
            split_counts[split_name][rec.label] += 1

            if (
                split_name == "train"
                and dataset_config.augment_train
                and dataset_config.augmentations_per_train_sample > 0
            ):
                for aug_i in range(dataset_config.augmentations_per_train_sample):
                    aug_wave = _augment_waveform(
                        clipped,
                        rng=rng,
                        sample_rate=audio_config.sample_rate,
                        noise_pool=train_noise_pool,
                    )
                    aug_name = f"{rec.label.lower()}_{idx:04d}_aug{aug_i}_{rec.path.stem}.wav"
                    aug_path = proc_root / "train" / rec.label / aug_name
                    sf.write(str(aug_path), aug_wave, audio_config.sample_rate, subtype="PCM_16")
                    split_counts["train"][rec.label] += 1

    raw_class_counts = {c: 0 for c in dataset_config.class_names}
    for rec in valid_records:
        raw_class_counts[rec.label] += 1

    summary: Dict[str, Any] = {
        "total_valid_raw_files": len(valid_records),
        "total_rejected_or_duplicate_files": len(rejected_files),
        "raw_samples_per_class": raw_class_counts,
        "processed_split_distribution": split_counts,
        "duration_stats_sec": {
            "min": round(float(np.min(durations)), 3) if durations else 0.0,
            "max": round(float(np.max(durations)), 3) if durations else 0.0,
            "mean": round(float(np.mean(durations)), 3) if durations else 0.0,
        },
        "original_sample_rates_hz": sorted(sample_rates_seen),
        "standardized_sample_rate_hz": audio_config.sample_rate,
        "standardized_clip_duration_sec": audio_config.clip_duration_sec,
        "speaker_independence": speaker_notes,
        "rejected_files": rejected_files[:50],
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _plot_class_distribution(raw_class_counts, split_counts, dist_plot_path)
    return summary


def _plot_class_distribution(
    raw_counts: Dict[str, int],
    split_counts: Dict[str, Dict[str, int]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    classes = list(raw_counts.keys())
    x = np.arange(len(classes))
    width = 0.25

    train_vals = [split_counts["train"].get(c, 0) for c in classes]
    val_vals = [split_counts["validation"].get(c, 0) for c in classes]
    test_vals = [split_counts["test"].get(c, 0) for c in classes]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - width, train_vals, width, label="Train (incl. augmented)", color="#0ea5e9")
    ax.bar(x, val_vals, width, label="Validation", color="#f59e0b")
    ax.bar(x + width, test_vals, width, label="Test (held-out)", color="#10b981")

    ax.set_title("HelpWord Dataset Split & Class Distribution", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Number of 1s Audio Clips")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    for bars in ax.containers:
        ax.bar_label(bars, padding=2, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def load_processed_splits(
    processed_dir: Optional[Path] = None,
    dataset_config: DatasetConfig = DATASET_CONFIG,
) -> Dict[str, List[Tuple[Path, int]]]:
    """Return file path + integer label lists for train, validation, and test."""
    proc_root = Path(processed_dir) if processed_dir is not None else PATHS.processed_dir
    class_to_idx = {name: idx for idx, name in enumerate(dataset_config.class_names)}
    out: Dict[str, List[Tuple[Path, int]]] = {}
    for split_name in ("train", "validation", "test"):
        items: List[Tuple[Path, int]] = []
        for cls_name, idx in class_to_idx.items():
            cls_dir = proc_root / split_name / cls_name
            if cls_dir.exists():
                for wav in sorted(cls_dir.glob("*.wav")):
                    items.append((wav, idx))
        out[split_name] = items
    return out
