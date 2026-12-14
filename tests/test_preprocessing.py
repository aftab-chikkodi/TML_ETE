"""Unit tests for audio preprocessing and MFCC feature extraction."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from config.settings import AUDIO_CONFIG
from src.preprocessing import (
    compute_rms,
    extract_mfcc_features,
    extract_mfcc_from_file,
    load_audio,
    pad_or_crop_window,
    plot_class_examples,
    preprocess_audio,
    slice_audio_windows,
)


def test_mfcc_shape_and_determinism():
    t = np.linspace(0, 1.0, AUDIO_CONFIG.sample_rate, endpoint=False, dtype=np.float32)
    wave = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    feat1 = extract_mfcc_features(wave)
    feat2 = extract_mfcc_features(wave)

    assert feat1.shape == (AUDIO_CONFIG.n_mfcc, AUDIO_CONFIG.expected_num_frames, 1)
    assert feat1.dtype == np.float32
    np.testing.assert_allclose(feat1, feat2, atol=1e-6)
    assert abs(float(np.mean(feat1))) < 1e-4
    assert abs(float(np.std(feat1)) - 1.0) < 1e-2


def test_stereo_resampling_and_file_loading(tmp_path: Path):
    sr_orig = 22050
    t = np.linspace(0, 0.8, int(sr_orig * 0.8), endpoint=False, dtype=np.float32)
    left = 0.5 * np.sin(2 * np.pi * 300.0 * t)
    right = 0.3 * np.sin(2 * np.pi * 600.0 * t)
    stereo = np.stack([left, right], axis=1)

    wav_path = tmp_path / "stereo_22k.wav"
    sf.write(str(wav_path), stereo, sr_orig)

    mono, sr_out = load_audio(wav_path, target_sr=AUDIO_CONFIG.sample_rate)
    assert sr_out == AUDIO_CONFIG.sample_rate
    assert mono.ndim == 1
    assert abs(len(mono) - int(0.8 * AUDIO_CONFIG.sample_rate)) <= 2

    mfcc = extract_mfcc_from_file(wav_path)
    assert mfcc.shape == (AUDIO_CONFIG.n_mfcc, AUDIO_CONFIG.expected_num_frames, 1)


def test_corrupted_and_missing_file_raise(tmp_path: Path):
    missing = tmp_path / "does_not_exist.wav"
    with pytest.raises(ValueError):
        load_audio(missing)

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        load_audio(empty)


def test_pad_crop_and_incomplete_window_slicing():
    short = np.ones(4000, dtype=np.float32) * 0.2
    padded = pad_or_crop_window(short, target_samples=16000)
    assert len(padded) == 16000

    long_sig = np.random.default_rng(0).normal(0, 0.1, size=24000).astype(np.float32)
    windows = slice_audio_windows(long_sig, window_samples=16000, hop_samples=4000, pad_incomplete=True)
    assert len(windows) >= 3
    assert all(len(w) == 16000 for w in windows)


def test_silence_not_amplified_and_plots_generated(tmp_path: Path):
    silence = np.zeros(16000, dtype=np.float32)
    processed = preprocess_audio(silence)
    assert compute_rms(processed) == 0.0

    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    samples = {
        "BACHAAO": 0.4 * np.sin(2 * np.pi * 500 * t),
        "BACKGROUND": 0.3 * np.sin(2 * np.pi * 250 * t),
        "NOISE": 0.05 * np.random.default_rng(1).normal(0, 1, size=16000).astype(np.float32),
    }
    mfcc_plot, spec_plot = plot_class_examples(
        samples,
        mfcc_output_path=tmp_path / "mfcc.png",
        spectrogram_output_path=tmp_path / "spec.png",
    )
    assert mfcc_plot.exists() and mfcc_plot.stat().st_size > 1000
    assert spec_plot.exists() and spec_plot.stat().st_size > 1000
