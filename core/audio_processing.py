"""
Canonical Audio Processing interface for HelpWord 2.0.

All device sources (laptop mic, mobile browser audio, WAV simulation, ESP32 host
bridge) convert to mono 16 kHz float32 through this single code path.
"""

from src.preprocessing import (
    compute_rms,
    load_audio,
    load_audio_bytes,
    pad_or_crop_window,
    preprocess_audio,
    remove_dc_and_normalize,
)

__all__ = [
    "compute_rms",
    "load_audio",
    "load_audio_bytes",
    "pad_or_crop_window",
    "preprocess_audio",
    "remove_dc_and_normalize",
]
