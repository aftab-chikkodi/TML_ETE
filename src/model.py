"""
Lightweight CNN Keyword-Spotting Model for HelpWord.

Architecture is intentionally compact and uses operators present in the
exported Float32 and INT8 TFLite model. ESP32 inference is not implemented:
the embedded MFCC frontend, input buffering, and interpreter invocation remain
pending.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from config.settings import AUDIO_CONFIG, DATASET_CONFIG, DECISION_CONFIG, PATHS, TRAINING_CONFIG


def build_helpword_cnn(
    input_shape: Optional[Tuple[int, int, int]] = None,
    num_classes: int = len(DATASET_CONFIG.class_names),
    dropout_rate: float = TRAINING_CONFIG.dropout_rate,
    l2_weight_decay: float = TRAINING_CONFIG.l2_weight_decay,
    learning_rate: float = TRAINING_CONFIG.learning_rate,
) -> keras.Model:
    """Build and compile the lightweight 2D CNN keyword classifier."""
    resolved_shape = input_shape or (
        AUDIO_CONFIG.n_mfcc,
        AUDIO_CONFIG.expected_num_frames,
        1,
    )
    reg = regularizers.l2(l2_weight_decay) if l2_weight_decay > 0 else None

    inputs = keras.Input(shape=resolved_shape, name="mfcc_input")

    x = layers.Conv2D(
        16, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="conv1"
    )(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    x = layers.Conv2D(
        32, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="conv2"
    )(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    x = layers.Conv2D(
        48, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="conv3"
    )(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("relu", name="relu3")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    x = layers.Dropout(dropout_rate, name="dropout1")(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=reg, name="dense1")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="dropout2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="HelpWordCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_metadata(
    input_shape: Tuple[int, int, int],
    class_names: Tuple[str, ...] | List[str],
    dataset_info: Dict[str, Any],
    param_count: int,
    confidence_threshold: float = DECISION_CONFIG.confidence_threshold,
) -> Dict[str, Any]:
    """Construct complete model metadata dictionary for inference and auditing."""
    return {
        "model_name": "HelpWordCNN",
        "input_shape": list(input_shape),
        "class_names": list(class_names),
        "sample_rate": AUDIO_CONFIG.sample_rate,
        "clip_duration_sec": AUDIO_CONFIG.clip_duration_sec,
        "mfcc_config": {
            "n_mfcc": AUDIO_CONFIG.n_mfcc,
            "n_fft": AUDIO_CONFIG.n_fft,
            "win_length": AUDIO_CONFIG.win_length,
            "hop_length": AUDIO_CONFIG.hop_length,
            "fmin": AUDIO_CONFIG.fmin,
            "fmax": AUDIO_CONFIG.fmax,
            "expected_num_frames": AUDIO_CONFIG.expected_num_frames,
            "normalization": "per_window_cmvn",
        },
        "confidence_threshold": float(confidence_threshold),
        "consecutive_windows_required": DECISION_CONFIG.consecutive_windows_required,
        "parameter_count": int(param_count),
        "training_dataset_info": dataset_info,
        "calibration_note": (
            "Softmax outputs are heuristic confidence scores, not calibrated probabilities."
        ),
    }


def save_model_metadata(
    metadata: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> Path:
    path = Path(output_path) if output_path is not None else PATHS.model_metadata_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_model_metadata(metadata_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(metadata_path) if metadata_path is not None else PATHS.model_metadata_path
    if not path.exists():
        raise FileNotFoundError(f"Model metadata not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))
