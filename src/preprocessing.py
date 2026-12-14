"""
Audio Preprocessing and MFCC Feature Extraction Module for HelpWord.

CRITICAL INVARIANT:
Both training and live/batch inference call the exact same functions here
(`preprocess_audio`, `extract_mfcc_features`) to guarantee zero training/inference
preprocessing mismatch.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import librosa.display
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config.settings import AUDIO_CONFIG, PATHS, AudioConfig


def compute_rms(audio: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a 1D float audio array."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def _standardize_decoded_audio(
    data: np.ndarray,
    sr: int,
    target_sr: int,
    source_desc: str,
) -> Tuple[np.ndarray, int]:
    """Convert multi-channel/non-16kHz decoded samples to mono float32 at target_sr."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.size == 0:
        raise ValueError(f"Decoded zero samples from {source_desc}")

    if arr.ndim > 1:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=1)

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in audio: {source_desc}")

    if int(sr) != int(target_sr):
        arr = librosa.resample(arr, orig_sr=int(sr), target_sr=int(target_sr))

    return arr.astype(np.float32), int(target_sr)


def load_audio(
    file_path: Path,
    target_sr: int = AUDIO_CONFIG.sample_rate,
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file, convert to mono float32, and resample to target_sr.
    Raises ValueError on corrupted or empty files.
    """
    path = Path(file_path)
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError(f"Audio file missing or empty: {path}")

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        data, sr = librosa.load(str(path), sr=None, mono=False)

    return _standardize_decoded_audio(data, int(sr), target_sr, str(path))


def load_audio_bytes(
    raw_bytes: bytes,
    target_sr: int = AUDIO_CONFIG.sample_rate,
    source_name: str = "in_memory_wav",
) -> Tuple[np.ndarray, int]:
    """Decode WAV/audio bytes (e.g., from browser mic input) to mono float32 at target_sr."""
    if not raw_bytes:
        raise ValueError(f"Received empty audio bytes from {source_name}")
    bio = io.BytesIO(raw_bytes)
    try:
        data, sr = sf.read(bio, dtype="float32", always_2d=False)
    except Exception:
        bio.seek(0)
        data, sr = librosa.load(bio, sr=None, mono=False)
    return _standardize_decoded_audio(data, int(sr), target_sr, source_name)


def remove_dc_and_normalize(
    audio: np.ndarray,
    min_rms_energy: float = AUDIO_CONFIG.min_rms_energy,
) -> np.ndarray:
    """
    Remove DC offset and apply consistent peak normalization.
    Near-silence signals are returned zero-centered without amplifying quantization noise.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    arr = arr - float(np.mean(arr))
    rms = compute_rms(arr)
    if rms < min_rms_energy:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-6:
        arr = arr / peak
    return arr.astype(np.float32)


def pad_or_crop_window(
    audio: np.ndarray,
    target_samples: int = AUDIO_CONFIG.target_num_samples,
) -> np.ndarray:
    """
    Standardize a clip to exact length `target_samples`.
    - Shorter clips are centered and zero-padded symmetrically.
    - Longer clips are centered around peak energy (or midpoint) and cropped.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = len(arr)
    if n == target_samples:
        return arr
    if n < target_samples:
        pad_total = target_samples - n
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(arr, (pad_left, pad_right), mode="constant").astype(np.float32)

    # Longer than target_samples: center around highest-energy region
    abs_arr = np.abs(arr)
    window = np.ones(min(n, target_samples // 4), dtype=np.float32)
    energy = np.convolve(abs_arr, window, mode="same")
    peak_center = int(np.argmax(energy))
    start = max(0, min(peak_center - target_samples // 2, n - target_samples))
    return arr[start : start + target_samples].astype(np.float32)


def slice_audio_windows(
    audio: np.ndarray,
    window_samples: int = AUDIO_CONFIG.target_num_samples,
    hop_samples: int = AUDIO_CONFIG.hop_num_samples,
    pad_incomplete: bool = True,
) -> List[np.ndarray]:
    """
    Slice an arbitrary-length signal into fixed-size windows, handling incomplete tails.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return []
    if len(arr) <= window_samples:
        if not pad_incomplete and len(arr) < window_samples:
            return []
        return [pad_or_crop_window(arr, window_samples)]

    windows: List[np.ndarray] = []
    pos = 0
    while pos + window_samples <= len(arr):
        windows.append(arr[pos : pos + window_samples].astype(np.float32))
        pos += hop_samples

    if pad_incomplete and pos < len(arr):
        tail = arr[pos:]
        if len(tail) >= window_samples // 4:
            padded = np.pad(tail, (0, window_samples - len(tail)), mode="constant")
            windows.append(padded.astype(np.float32))
    return windows


def preprocess_audio(
    audio: np.ndarray,
    config: AudioConfig = AUDIO_CONFIG,
) -> np.ndarray:
    """
    Canonical waveform preprocessing used by both training and inference.
    """
    standardized = pad_or_crop_window(audio, config.target_num_samples)
    return remove_dc_and_normalize(standardized, min_rms_energy=config.min_rms_energy)


def extract_mfcc_features(
    audio: np.ndarray,
    config: AudioConfig = AUDIO_CONFIG,
    already_preprocessed: bool = False,
) -> np.ndarray:
    """
    Extract normalized MFCC tensor of shape (n_mfcc, num_frames, 1) for CNN input.
    """
    wave = audio if already_preprocessed else preprocess_audio(audio, config=config)
    mfcc = librosa.feature.mfcc(
        y=wave,
        sr=config.sample_rate,
        n_mfcc=config.n_mfcc,
        n_fft=config.n_fft,
        win_length=config.win_length,
        hop_length=config.hop_length,
        fmin=config.fmin,
        fmax=config.fmax,
        center=True,
    )

    expected_frames = config.expected_num_frames
    if mfcc.shape[1] < expected_frames:
        mfcc = np.pad(mfcc, ((0, 0), (0, expected_frames - mfcc.shape[1])), mode="edge")
    elif mfcc.shape[1] > expected_frames:
        mfcc = mfcc[:, :expected_frames]

    # Per-window cepstral mean and variance normalization for gain robustness
    mean = float(np.mean(mfcc))
    std = float(np.std(mfcc))
    if std > 1e-6:
        mfcc = (mfcc - mean) / std
    else:
        mfcc = mfcc - mean

    return mfcc[..., np.newaxis].astype(np.float32)


def extract_mfcc_from_file(
    file_path: Path,
    config: AudioConfig = AUDIO_CONFIG,
) -> np.ndarray:
    """Load a WAV file and return its CNN-ready MFCC feature tensor."""
    wave, _ = load_audio(file_path, target_sr=config.sample_rate)
    return extract_mfcc_features(wave, config=config, already_preprocessed=False)


def compute_log_spectrogram(
    audio: np.ndarray,
    config: AudioConfig = AUDIO_CONFIG,
) -> np.ndarray:
    """Compute log-power STFT spectrogram (dB) for visualization."""
    wave = preprocess_audio(audio, config=config)
    stft = librosa.stft(
        wave,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
    )
    return librosa.amplitude_to_db(np.abs(stft), ref=np.max)


def plot_class_examples(
    class_audio_samples: Dict[str, np.ndarray],
    mfcc_output_path: Optional[Path] = None,
    spectrogram_output_path: Optional[Path] = None,
    config: AudioConfig = AUDIO_CONFIG,
) -> Tuple[Path, Path]:
    """
    Generate side-by-side waveform + MFCC and spectrogram comparison plots
    across classes and save to outputs/plots/.
    """
    mfcc_path = mfcc_output_path or (PATHS.plots_dir / "mfcc_examples.png")
    spec_path = spectrogram_output_path or (PATHS.plots_dir / "spectrogram_examples.png")
    mfcc_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.parent.mkdir(parents=True, exist_ok=True)

    classes = list(class_audio_samples.keys())
    n_cls = max(1, len(classes))

    # 1. Raw Waveform + MFCC Heatmap comparison
    fig, axes = plt.subplots(2, n_cls, figsize=(5 * n_cls, 7), squeeze=False)
    for idx, cls_name in enumerate(classes):
        wave = preprocess_audio(class_audio_samples[cls_name], config=config)
        mfcc = extract_mfcc_features(wave, config=config, already_preprocessed=True)[:, :, 0]
        times = np.linspace(0.0, config.clip_duration_sec, num=len(wave))

        axes[0, idx].plot(times, wave, color="#38bdf8", linewidth=0.9)
        axes[0, idx].set_title(f"{cls_name} — Waveform")
        axes[0, idx].set_xlabel("Time (s)")
        axes[0, idx].set_ylabel("Normalized Amplitude")
        axes[0, idx].set_ylim(-1.1, 1.1)
        axes[0, idx].grid(alpha=0.25)

        img = librosa.display.specshow(
            mfcc,
            sr=config.sample_rate,
            hop_length=config.hop_length,
            x_axis="time",
            ax=axes[1, idx],
            cmap="magma",
        )
        axes[1, idx].set_title(f"{cls_name} — 40-Coeff MFCC")
        axes[1, idx].set_ylabel("MFCC Coefficient")
        fig.colorbar(img, ax=axes[1, idx], format="%+2.1f")

    fig.suptitle("HelpWord Audio Preprocessing: Waveforms & MFCCs", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(mfcc_path, dpi=150)
    plt.close(fig)

    # 2. STFT Spectrogram comparison
    fig2, axes2 = plt.subplots(1, n_cls, figsize=(5 * n_cls, 4), squeeze=False)
    for idx, cls_name in enumerate(classes):
        spec_db = compute_log_spectrogram(class_audio_samples[cls_name], config=config)
        img2 = librosa.display.specshow(
            spec_db,
            sr=config.sample_rate,
            hop_length=config.hop_length,
            x_axis="time",
            y_axis="hz",
            ax=axes2[0, idx],
            cmap="viridis",
        )
        axes2[0, idx].set_title(f"{cls_name} — Spectrogram (dB)")
        fig2.colorbar(img2, ax=axes2[0, idx], format="%+2.0f dB")

    fig2.suptitle("HelpWord STFT Spectrogram Comparison", fontsize=13, fontweight="bold")
    fig2.tight_layout()
    fig2.savefig(spec_path, dpi=150)
    plt.close(fig2)

    return mfcc_path, spec_path
