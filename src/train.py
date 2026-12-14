"""
Model Training Pipeline for HelpWord CNN.

Trains strictly on dataset/processed/train with validation monitoring on
dataset/processed/validation. Held-out test data is never touched here.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config.settings import (
    AUDIO_CONFIG,
    DATASET_CONFIG,
    PATHS,
    TRAINING_CONFIG,
    TrainingConfig,
)
from src.dataset_loader import load_processed_splits
from src.model import build_helpword_cnn, build_model_metadata, save_model_metadata
from src.preprocessing import extract_mfcc_from_file, load_audio, plot_class_examples

logger = logging.getLogger(__name__)


def _extract_split_arrays(
    items: List[Tuple[Path, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    features: List[np.ndarray] = []
    labels: List[int] = []
    for wav_path, label_idx in items:
        mfcc = extract_mfcc_from_file(wav_path, config=AUDIO_CONFIG)
        features.append(mfcc)
        labels.append(label_idx)
    if not features:
        return np.empty((0, AUDIO_CONFIG.n_mfcc, AUDIO_CONFIG.expected_num_frames, 1), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return np.stack(features, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int32)


def _plot_training_curves(
    history_dict: Dict[str, List[float]],
    plots_dir: Path,
) -> Tuple[Path, Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    acc_path = plots_dir / "training_accuracy.png"
    loss_path = plots_dir / "training_loss.png"
    epochs = range(1, len(history_dict.get("loss", [])) + 1)

    fig_acc, ax_acc = plt.subplots(figsize=(7, 4.5))
    ax_acc.plot(epochs, history_dict.get("accuracy", []), label="Train Accuracy", marker="o", markersize=3)
    if "val_accuracy" in history_dict:
        ax_acc.plot(epochs, history_dict["val_accuracy"], label="Validation Accuracy", marker="s", markersize=3)
    ax_acc.set_title("HelpWord CNN Training & Validation Accuracy", fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.grid(alpha=0.25)
    ax_acc.legend()
    fig_acc.tight_layout()
    fig_acc.savefig(acc_path, dpi=150)
    plt.close(fig_acc)

    fig_loss, ax_loss = plt.subplots(figsize=(7, 4.5))
    ax_loss.plot(epochs, history_dict.get("loss", []), label="Train Loss", marker="o", markersize=3)
    if "val_loss" in history_dict:
        ax_loss.plot(epochs, history_dict["val_loss"], label="Validation Loss", marker="s", markersize=3)
    ax_loss.set_title("HelpWord CNN Training & Validation Loss", fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Sparse Categorical Cross-Entropy")
    ax_loss.grid(alpha=0.25)
    ax_loss.legend()
    fig_loss.tight_layout()
    fig_loss.savefig(loss_path, dpi=150)
    plt.close(fig_loss)

    return acc_path, loss_path


def train_model(
    processed_dir: Optional[Path] = None,
    model_output_path: Optional[Path] = None,
    metadata_output_path: Optional[Path] = None,
    plots_dir: Optional[Path] = None,
    outputs_dir: Optional[Path] = None,
    config: TrainingConfig = TRAINING_CONFIG,
) -> Dict[str, Any]:
    """
    Train the HelpWord CNN on processed train/validation splits and save artifacts.
    """
    tf.keras.utils.set_random_seed(config.random_seed)

    proc_root = Path(processed_dir) if processed_dir is not None else PATHS.processed_dir
    model_path = Path(model_output_path) if model_output_path is not None else PATHS.keras_model_path
    meta_path = Path(metadata_output_path) if metadata_output_path is not None else PATHS.model_metadata_path
    plots_root = Path(plots_dir) if plots_dir is not None else PATHS.plots_dir
    out_root = Path(outputs_dir) if outputs_dir is not None else PATHS.outputs_dir

    splits = load_processed_splits(processed_dir=proc_root)
    train_items = splits["train"]
    val_items = splits["validation"]

    if not train_items or not val_items:
        raise RuntimeError(
            "Processed train and validation splits must both be non-empty before training. "
            "Record real samples (including BACHAAO) and run `python -m src.record_dataset build`."
        )

    X_train, y_train = _extract_split_arrays(train_items)
    X_val, y_val = _extract_split_arrays(val_items)

    unique_train_classes = set(np.unique(y_train).tolist())
    expected_classes = set(range(len(DATASET_CONFIG.class_names)))
    missing_classes = [
        DATASET_CONFIG.class_names[idx] for idx in sorted(expected_classes - unique_train_classes)
    ]
    if missing_classes:
        raise RuntimeError(
            f"Cannot train 3-class classifier; missing training samples for class(es): {missing_classes}. "
            "Please collect real recordings for all classes first."
        )

    # Generate example MFCC and spectrogram plots from one representative sample per class
    example_waves: Dict[str, np.ndarray] = {}
    for idx, cls_name in enumerate(DATASET_CONFIG.class_names):
        cls_files = [p for p, lbl in train_items if lbl == idx]
        if cls_files:
            w, _ = load_audio(cls_files[0], target_sr=AUDIO_CONFIG.sample_rate)
            example_waves[cls_name] = w
    if example_waves:
        plot_class_examples(
            example_waves,
            mfcc_output_path=plots_root / "mfcc_examples.png",
            spectrogram_output_path=plots_root / "spectrogram_examples.png",
        )

    classes_present = np.unique(y_train)
    weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=classes_present,
        y=y_train,
    )
    class_weight = {int(c): float(w) for c, w in zip(classes_present, weights_arr)}

    input_shape = tuple(X_train.shape[1:])
    model = build_helpword_cnn(
        input_shape=input_shape,
        num_classes=len(DATASET_CONFIG.class_names),
        dropout_rate=config.dropout_rate,
        l2_weight_decay=config.l2_weight_decay,
        learning_rate=config.learning_rate,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=config.reduce_lr_patience,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=min(config.batch_size, max(1, len(X_train))),
        epochs=config.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    # Ensure best restored weights are saved to model_path
    model.save(str(model_path))

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "training_history.json").write_text(
        json.dumps(history_dict, indent=2), encoding="utf-8"
    )
    acc_plot, loss_plot = _plot_training_curves(history_dict, plots_root)

    train_counts = {
        DATASET_CONFIG.class_names[i]: int(np.sum(y_train == i))
        for i in range(len(DATASET_CONFIG.class_names))
    }
    val_counts = {
        DATASET_CONFIG.class_names[i]: int(np.sum(y_val == i))
        for i in range(len(DATASET_CONFIG.class_names))
    }

    dataset_info = {
        "train_samples": int(len(X_train)),
        "validation_samples": int(len(X_val)),
        "train_class_counts": train_counts,
        "validation_class_counts": val_counts,
        "small_dataset_warning": len(X_train) < 150,
    }
    metadata = build_model_metadata(
        input_shape=input_shape,
        class_names=DATASET_CONFIG.class_names,
        dataset_info=dataset_info,
        param_count=model.count_params(),
    )
    save_model_metadata(metadata, output_path=meta_path)

    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
    return {
        "model_path": str(model_path),
        "metadata_path": str(meta_path),
        "epochs_ran": len(history_dict.get("loss", [])),
        "best_epoch": best_epoch,
        "best_val_loss": float(min(history_dict["val_loss"])),
        "best_val_accuracy": float(history_dict["val_accuracy"][best_epoch - 1]),
        "final_train_accuracy": float(history_dict["accuracy"][best_epoch - 1]),
        "accuracy_plot": str(acc_plot),
        "loss_plot": str(loss_plot),
        "dataset_info": dataset_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HelpWord CNN model")
    parser.add_argument("--epochs", type=int, default=TRAINING_CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=TRAINING_CONFIG.batch_size)
    args = parser.parse_args()

    cfg = TrainingConfig(epochs=args.epochs, batch_size=args.batch_size)
    result = train_model(config=cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
