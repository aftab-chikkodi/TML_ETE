"""
Model Evaluation Module for HelpWord.

Evaluates the trained CNN strictly on the held-out test split and optional
real-world scenario directories (ordinary conversation, environmental noise,
similar-sounding words, different speakers, different volumes).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow import keras

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config.settings import AUDIO_CONFIG, DATASET_CONFIG, DECISION_CONFIG, PATHS
from src.dataset_loader import load_processed_splits
from src.model import load_model_metadata
from src.preprocessing import compute_rms, extract_mfcc_from_file, load_audio


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("HelpWord Held-Out Test Confusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_model(
    model_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    plots_dir: Optional[Path] = None,
    report_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluate the saved Keras model on dataset/processed/test/.
    Computes accuracy, precision, recall, F1, confusion matrix, and latency.
    """
    m_path = Path(model_path) if model_path is not None else PATHS.keras_model_path
    meta_path = Path(metadata_path) if metadata_path is not None else PATHS.model_metadata_path
    proc_root = Path(processed_dir) if processed_dir is not None else PATHS.processed_dir
    plots_root = Path(plots_dir) if plots_dir is not None else PATHS.plots_dir
    rep_path = report_output_path or (PATHS.test_results_dir / "evaluation_report.json")

    if not m_path.exists():
        raise FileNotFoundError(f"Trained model not found at {m_path}")

    model = keras.models.load_model(str(m_path))
    metadata = (
        load_model_metadata(meta_path)
        if meta_path.exists()
        else {"class_names": list(DATASET_CONFIG.class_names)}
    )
    class_names: List[str] = list(metadata.get("class_names", DATASET_CONFIG.class_names))

    splits = load_processed_splits(processed_dir=proc_root)
    test_items = splits["test"]
    if not test_items:
        raise RuntimeError(
            "Held-out test split is empty. Build the dataset before running evaluation."
        )

    X_test_list: List[np.ndarray] = []
    y_true: List[int] = []
    for wav_path, label_idx in test_items:
        X_test_list.append(extract_mfcc_from_file(wav_path, config=AUDIO_CONFIG))
        y_true.append(label_idx)

    X_test = np.stack(X_test_list, axis=0).astype(np.float32)
    y_true_arr = np.asarray(y_true, dtype=np.int32)

    # Warm up graph once before timing single-window inference latency
    _ = model.predict(X_test[:1], verbose=0)

    latencies_ms: List[float] = []
    prob_rows: List[np.ndarray] = []
    for i in range(len(X_test)):
        t0 = time.perf_counter()
        probs = model.predict(X_test[i : i + 1], verbose=0)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        prob_rows.append(probs)

    y_probs = np.vstack(prob_rows)
    y_pred = np.argmax(y_probs, axis=1)

    labels_idx = list(range(len(class_names)))
    acc = float(accuracy_score(y_true_arr, y_pred))
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true_arr, y_pred, labels=labels_idx, average="weighted", zero_division=0
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true_arr, y_pred, labels=labels_idx, average="macro", zero_division=0
    )
    cls_report = classification_report(
        y_true_arr,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred, labels=labels_idx)
    cm_plot_path = _plot_confusion_matrix(cm, class_names, plots_root / "confusion_matrix.png")

    # False positive & false negative counts specifically for BACHAAO
    target_idx = class_names.index(DECISION_CONFIG.target_class)
    threshold = float(metadata.get("confidence_threshold", DECISION_CONFIG.confidence_threshold))
    target_probs = y_probs[:, target_idx]
    positive_preds = (y_pred == target_idx) & (target_probs >= threshold)
    is_target_true = y_true_arr == target_idx
    false_activations = int(np.sum(positive_preds & (~is_target_true)))
    missed_detections = int(np.sum((~positive_preds) & is_target_true))
    neg_total = int(np.sum(~is_target_true))
    fp_by_true_class: Dict[str, int] = {}
    for cls_idx, cls_name in enumerate(class_names):
        if cls_idx == target_idx:
            continue
        fp_by_true_class[cls_name] = int(np.sum(positive_preds & (y_true_arr == cls_idx)))

    report: Dict[str, Any] = {
        "test_samples": int(len(y_true_arr)),
        "accuracy": round(acc, 4),
        "weighted_precision": round(float(prec_w), 4),
        "weighted_recall": round(float(rec_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "macro_precision": round(float(prec_m), 4),
        "macro_recall": round(float(rec_m), 4),
        "macro_f1": round(float(f1_m), 4),
        "classification_report": cls_report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": str(cm_plot_path),
        "class_names": class_names,
        "inference_latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 3),
            "p95": round(float(np.percentile(latencies_ms, 95)), 3),
            "max": round(float(np.max(latencies_ms)), 3),
        },
        "single_window_target_analysis": {
            "target_class": DECISION_CONFIG.target_class,
            "confidence_threshold": threshold,
            "single_window_false_activations": false_activations,
            "single_window_missed_detections": missed_detections,
            "false_positive_rate": round(false_activations / max(1, neg_total), 4),
            "false_positives_by_true_class": fp_by_true_class,
        },
        "reliability_disclaimer": (
            "Held-out clip classification accuracy measures fixed 1-second test clips only. "
            "Real-world emergency reliability depends additionally on continuous streaming "
            "alignment, background noise levels, speaker volume, temporal confirmation, and "
            "must never be treated as guaranteed detection."
        ),
    }

    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_scenario_directory(
    scenario_dir: Path,
    expected_is_emergency: bool,
    model_path: Optional[Path] = None,
    confidence_threshold: float = DECISION_CONFIG.confidence_threshold,
) -> Dict[str, Any]:
    """
    Evaluate a folder of WAV recordings for scenario stress testing
    (e.g., ordinary conversation, noise, similar-sounding words, soft/loud speech).
    """
    m_path = Path(model_path) if model_path is not None else PATHS.keras_model_path
    model = keras.models.load_model(str(m_path))
    class_names = list(DATASET_CONFIG.class_names)
    target_idx = class_names.index(DECISION_CONFIG.target_class)

    wavs = sorted(Path(scenario_dir).glob("*.wav"))
    results: List[Dict[str, Any]] = []
    false_activations = 0
    missed_detections = 0

    for wav in wavs:
        wave, _ = load_audio(wav, target_sr=AUDIO_CONFIG.sample_rate)
        rms = compute_rms(wave)
        mfcc = extract_mfcc_from_file(wav, config=AUDIO_CONFIG)
        probs = model.predict(mfcc[np.newaxis, ...], verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_cls = class_names[pred_idx]
        target_conf = float(probs[target_idx])
        triggered_window = (
            pred_cls == DECISION_CONFIG.target_class
            and target_conf >= confidence_threshold
            and rms >= DECISION_CONFIG.min_audio_rms
        )
        if not expected_is_emergency and triggered_window:
            false_activations += 1
        elif expected_is_emergency and not triggered_window:
            missed_detections += 1

        results.append(
            {
                "file": wav.name,
                "predicted_class": pred_cls,
                "target_confidence": round(target_conf, 4),
                "rms": round(rms, 5),
                "window_triggered": triggered_window,
            }
        )

    return {
        "scenario_dir": str(scenario_dir),
        "expected_is_emergency": expected_is_emergency,
        "total_clips": len(wavs),
        "false_activations": false_activations,
        "missed_detections": missed_detections,
        "clips": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HelpWord CNN on held-out test split")
    parser.add_argument("--model", type=Path, default=PATHS.keras_model_path)
    args = parser.parse_args()
    report = evaluate_model(model_path=args.model)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
