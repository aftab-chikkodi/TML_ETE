"""
Audio Capture and Streaming Module for HelpWord.

Provides:
- Input device discovery and validation
- Single-clip recording utility for dataset collection
- Thread-safe producer-consumer live audio stream (sounddevice.InputStream)
  that keeps the real-time audio callback ultra-lightweight (no ML inference
  inside the callback)
- Sample-file streaming simulator for deterministic demonstrations
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf

from config.settings import AUDIO_CONFIG

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata describing an available audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate: float
    hostapi_name: str


def list_input_devices() -> List[AudioDeviceInfo]:
    """Return available audio input devices without crashing if audio subsystem is absent."""
    devices: List[AudioDeviceInfo] = []
    try:
        raw_devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception as exc:
        logger.warning("Failed to query audio devices: %s", exc)
        return devices

    for idx, dev in enumerate(raw_devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        host_idx = int(dev.get("hostapi", 0))
        host_name = (
            str(hostapis[host_idx].get("name", "Unknown"))
            if 0 <= host_idx < len(hostapis)
            else "Unknown"
        )
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                max_input_channels=max_in,
                default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                hostapi_name=host_name,
            )
        )
    return devices


def get_default_input_device_index() -> Optional[int]:
    """Return the default input device index if available, else None."""
    try:
        default_in = sd.default.device[0]
        if default_in is not None and int(default_in) >= 0:
            return int(default_in)
    except Exception:
        pass
    devices = list_input_devices()
    return devices[0].index if devices else None


def validate_input_device(device_index: Optional[int], sample_rate: int = AUDIO_CONFIG.sample_rate) -> int:
    """Validate that an input device exists and supports mono capture."""
    devices = list_input_devices()
    if not devices:
        raise RuntimeError("No audio input microphone devices were detected.")

    if device_index is None:
        resolved = get_default_input_device_index()
        if resolved is None:
            resolved = devices[0].index
    else:
        resolved = int(device_index)

    matching = [d for d in devices if d.index == resolved]
    if not matching:
        raise ValueError(f"Invalid audio input device index: {resolved}")

    sd.check_input_settings(device=resolved, channels=1, samplerate=sample_rate, dtype="float32")
    return resolved


def record_clip(
    duration_sec: float = AUDIO_CONFIG.clip_duration_sec,
    sample_rate: int = AUDIO_CONFIG.sample_rate,
    device_index: Optional[int] = None,
    output_path: Optional[Path] = None,
) -> np.ndarray:
    """
    Record a single mono audio clip synchronously and optionally save as WAV.
    """
    resolved_device = validate_input_device(device_index, sample_rate=sample_rate)
    num_samples = int(round(duration_sec * sample_rate))
    recording = sd.rec(
        frames=num_samples,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=resolved_device,
    )
    sd.wait()
    mono = np.asarray(recording, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        raise RuntimeError("Captured empty audio recording.")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), mono, sample_rate, subtype="PCM_16")
    return mono


class AudioStreamCapture:
    """
    Producer-consumer real-time microphone capture.

    The PortAudio callback ONLY copies incoming float32 samples into a bounded queue.
    Consumer threads read fixed-duration chunks without blocking the audio hardware.
    """

    def __init__(
        self,
        sample_rate: int = AUDIO_CONFIG.sample_rate,
        chunk_duration_sec: float = AUDIO_CONFIG.chunk_duration_sec,
        device_index: Optional[int] = None,
        max_queue_chunks: int = 32,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.chunk_duration_sec = float(chunk_duration_sec)
        self.chunk_samples = int(round(self.sample_rate * self.chunk_duration_sec))
        self.device_index = device_index
        self.chunk_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_chunks)
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self.overflow_count = 0
        self.last_error: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._running

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        if status.input_overflow:
            self.overflow_count += 1
        chunk = np.copy(indata[:, 0]).astype(np.float32)
        try:
            self.chunk_queue.put_nowait(chunk)
        except queue.Full:
            # Drop oldest chunk to keep real-time latency bounded
            try:
                self.chunk_queue.get_nowait()
                self.chunk_queue.put_nowait(chunk)
            except queue.Empty:
                pass

    def start(self) -> None:
        """Open and start the sounddevice InputStream."""
        with self._lock:
            if self._running:
                return
            self.last_error = None
            self.overflow_count = 0
            while not self.chunk_queue.empty():
                try:
                    self.chunk_queue.get_nowait()
                except queue.Empty:
                    break

            resolved = validate_input_device(self.device_index, sample_rate=self.sample_rate)
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.chunk_samples,
                device=resolved,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
            self._running = True
            logger.info(
                "Started live audio capture on device=%s (sr=%d, chunk=%d)",
                resolved,
                self.sample_rate,
                self.chunk_samples,
            )

    def read_chunk(self, timeout_sec: float = 0.5) -> Optional[np.ndarray]:
        """Read the next captured audio chunk, returning None on timeout."""
        if not self._running:
            return None
        try:
            return self.chunk_queue.get(timeout=timeout_sec)
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Stop and close the audio stream cleanly, releasing the microphone."""
        with self._lock:
            self._running = False
            if self._stream is not None:
                try:
                    self._stream.stop()
                except Exception as exc:
                    logger.debug("Error stopping InputStream: %s", exc)
                try:
                    self._stream.close()
                except Exception as exc:
                    logger.debug("Error closing InputStream: %s", exc)
                self._stream = None


def load_wav_chunks_for_simulation(
    wav_path: Path,
    sample_rate: int = AUDIO_CONFIG.sample_rate,
    chunk_duration_sec: float = AUDIO_CONFIG.chunk_duration_sec,
) -> List[np.ndarray]:
    """
    Load a WAV file and slice it into fixed-size chunks for offline simulation mode.
    """
    from src.preprocessing import load_audio

    audio, _ = load_audio(wav_path, target_sr=sample_rate)
    chunk_samples = int(round(sample_rate * chunk_duration_sec))
    if audio.size == 0:
        return []
    chunks: List[np.ndarray] = []
    for start in range(0, len(audio), chunk_samples):
        piece = audio[start : start + chunk_samples]
        if len(piece) < chunk_samples:
            piece = np.pad(piece, (0, chunk_samples - len(piece)), mode="constant")
        chunks.append(piece.astype(np.float32))
    return chunks
