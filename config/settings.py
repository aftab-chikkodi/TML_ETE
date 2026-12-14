"""
Central configuration module for HelpWord.

All audio, feature extraction, model training, decision-engine,
database, and notification settings are defined here and optionally
overridden via environment variables (loaded from .env if present).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv

# Project root directory
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Load .env if present without overriding existing process environment variables
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


@dataclass(frozen=True)
class PathConfig:
    base_dir: Path = BASE_DIR
    dataset_dir: Path = BASE_DIR / "dataset"
    raw_dir: Path = BASE_DIR / "dataset" / "raw"
    processed_dir: Path = BASE_DIR / "dataset" / "processed"
    models_dir: Path = BASE_DIR / "models"
    outputs_dir: Path = BASE_DIR / "outputs"
    plots_dir: Path = BASE_DIR / "outputs" / "plots"
    test_results_dir: Path = BASE_DIR / "outputs" / "test_results"
    data_dir: Path = BASE_DIR / "data"
    hardware_dir: Path = BASE_DIR / "hardware"
    keras_model_path: Path = BASE_DIR / "models" / "helpword_cnn.keras"
    model_metadata_path: Path = BASE_DIR / "models" / "helpword_metadata.json"
    tflite_float_path: Path = BASE_DIR / "models" / "helpword_cnn_float32.tflite"
    tflite_int8_path: Path = BASE_DIR / "models" / "helpword_cnn_int8.tflite"
    db_path: Path = field(
        default_factory=lambda: BASE_DIR / os.getenv("HELPWORD_DB_PATH", "data/helpword.db")
    )


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = field(default_factory=lambda: _env_int("HELPWORD_SAMPLE_RATE", 16000))
    channels: int = 1
    clip_duration_sec: float = field(
        default_factory=lambda: _env_float("HELPWORD_CLIP_DURATION_SEC", 1.0)
    )
    chunk_duration_sec: float = 0.25  # 250 ms capture chunks for streaming
    hop_duration_sec: float = 0.25    # Sliding window inference step (250 ms)
    n_mfcc: int = 40
    n_fft: int = 512                  # 32 ms window at 16 kHz
    win_length: int = 400             # 25 ms frame length at 16 kHz
    hop_length: int = 160             # 10 ms hop length at 16 kHz
    fmin: float = 20.0
    fmax: float = 7600.0
    min_rms_energy: float = 1e-4      # Below this is treated as near-silence

    @property
    def target_num_samples(self) -> int:
        return int(round(self.sample_rate * self.clip_duration_sec))

    @property
    def chunk_num_samples(self) -> int:
        return int(round(self.sample_rate * self.chunk_duration_sec))

    @property
    def hop_num_samples(self) -> int:
        return int(round(self.sample_rate * self.hop_duration_sec))

    @property
    def expected_num_frames(self) -> int:
        # librosa.feature.mfcc with center=True outputs 1 + floor(N / hop_length) frames
        return 1 + (self.target_num_samples // self.hop_length)


@dataclass(frozen=True)
class DatasetConfig:
    class_names: Tuple[str, ...] = ("BACHAAO", "BACKGROUND", "NOISE")
    raw_folder_map: Dict[str, str] = field(
        default_factory=lambda: {
            "BACHAAO": "bachao",
            "BACKGROUND": "background",
            "NOISE": "noise",
        }
    )
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15)  # train, val, test
    random_seed: int = 42
    augment_train: bool = True
    augmentations_per_train_sample: int = 3


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 45
    learning_rate: float = 1e-3
    early_stopping_patience: int = 8
    reduce_lr_patience: int = 4
    dropout_rate: float = 0.30
    l2_weight_decay: float = 1e-4
    random_seed: int = 42


@dataclass(frozen=True)
class DecisionConfig:
    target_class: str = "BACHAAO"
    confidence_threshold: float = field(
        default_factory=lambda: _env_float("HELPWORD_CONFIDENCE_THRESHOLD", 0.75)
    )
    consecutive_windows_required: int = field(
        default_factory=lambda: _env_int("HELPWORD_CONSECUTIVE_WINDOWS", 2)
    )
    history_window_size: int = 4
    min_positive_in_history: int = 2
    cooldown_seconds: float = field(
        default_factory=lambda: _env_float("HELPWORD_COOLDOWN_SEC", 15.0)
    )
    min_margin_over_next_class: float = 0.15
    min_audio_rms: float = 0.005


@dataclass(frozen=True)
class NotificationConfig:
    enabled: bool = field(
        default_factory=lambda: _env_bool("HELPWORD_REMOTE_NOTIFICATIONS_ENABLED", False)
    )
    dry_run: bool = field(
        default_factory=lambda: _env_bool("HELPWORD_NOTIFICATION_DRY_RUN", True)
    )
    trusted_recipient_name: str = field(
        default_factory=lambda: os.getenv("HELPWORD_TRUSTED_RECIPIENT_NAME", "").strip()
    )
    trusted_recipient_contact: str = field(
        default_factory=lambda: os.getenv("HELPWORD_TRUSTED_RECIPIENT_CONTACT", "").strip()
    )
    webhook_url: str = field(
        default_factory=lambda: os.getenv("HELPWORD_WEBHOOK_URL", "").strip()
    )
    webhook_auth_token: str = field(
        default_factory=lambda: os.getenv("HELPWORD_WEBHOOK_AUTH_TOKEN", "").strip()
    )
    esp32_wifi_endpoint: str = field(
        default_factory=lambda: os.getenv("HELPWORD_ESP32_WIFI_ENDPOINT", "").strip()
    )
    esp32_api_key: str = field(
        default_factory=lambda: os.getenv("HELPWORD_ESP32_API_KEY", "").strip()
    )
    gsm_serial_port: str = field(
        default_factory=lambda: os.getenv("HELPWORD_GSM_SERIAL_PORT", "").strip()
    )
    gsm_baud_rate: int = field(
        default_factory=lambda: _env_int("HELPWORD_GSM_BAUD_RATE", 115200)
    )
    gsm_recipient_number: str = field(
        default_factory=lambda: os.getenv("HELPWORD_GSM_RECIPIENT_NUMBER", "").strip()
    )
    max_retries: int = 2
    retry_delay_sec: float = 1.0
    duplicate_window_sec: float = 20.0


PATHS = PathConfig()
AUDIO_CONFIG = AudioConfig()
DATASET_CONFIG = DatasetConfig()
TRAINING_CONFIG = TrainingConfig()
DECISION_CONFIG = DecisionConfig()
NOTIFICATION_CONFIG = NotificationConfig()


def ensure_project_directories() -> List[Path]:
    """Create required project directories if they do not exist."""
    required = [
        PATHS.raw_dir / "bachao",
        PATHS.raw_dir / "background",
        PATHS.raw_dir / "noise",
        PATHS.processed_dir / "train",
        PATHS.processed_dir / "validation",
        PATHS.processed_dir / "test",
        PATHS.models_dir,
        PATHS.outputs_dir,
        PATHS.plots_dir,
        PATHS.test_results_dir,
        PATHS.data_dir,
        PATHS.hardware_dir / "esp32_inference",
    ]
    for directory in required:
        directory.mkdir(parents=True, exist_ok=True)
    return required
