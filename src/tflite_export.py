"""
TensorFlow Lite Conversion, INT8 Quantization, Compatibility Inspection,
and C-Array Header Export for ESP32 / TensorFlow Lite Micro.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras

from config.settings import AUDIO_CONFIG, DATASET_CONFIG, PATHS
from src.dataset_loader import load_processed_splits
from src.preprocessing import extract_mfcc_from_file


def _inspect_tflite_model(tflite_bytes: bytes) -> Dict[str, Any]:
    interpreter = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    tensor_details = interpreter.get_tensor_details()

    # Rough arena estimate from non-constant activation tensors
    activation_bytes = 0
    for td in tensor_details:
        shape = td.get("shape", [])
        dtype = td.get("dtype", np.float32)
        itemsize = np.dtype(dtype).itemsize
        n_elems = int(np.prod(shape)) if len(shape) > 0 else 0
        # Constant weights usually have quantization / buffer > 0; include all tensors as conservative upper bound
        activation_bytes += n_elems * itemsize

    ops_list: List[str] = []
    try:
        ops_details = interpreter._get_ops_details()  # noqa: SLF001
        ops_list = sorted({str(op.get("op_name", "UNKNOWN")) for op in ops_details})
    except Exception:
        ops_list = ["Inspectable only via TF Lite runtime schema"]

    tflm_supported_ops = {
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "MAX_POOL_2D",
        "AVERAGE_POOL_2D",
        "MEAN",
        "FULLY_CONNECTED",
        "SOFTMAX",
        "RESHAPE",
        "QUANTIZE",
        "DEQUANTIZE",
        "ADD",
        "MUL",
        "RELU",
    }
    unsupported = [op for op in ops_list if op not in tflm_supported_ops and "Inspectable" not in op]

    return {
        "size_bytes": len(tflite_bytes),
        "size_kb": round(len(tflite_bytes) / 1024.0, 2),
        "input_shape": input_details[0]["shape"].tolist(),
        "input_dtype": str(input_details[0]["dtype"]),
        "output_shape": output_details[0]["shape"].tolist(),
        "output_dtype": str(output_details[0]["dtype"]),
        "tensor_count": len(tensor_details),
        "conservative_total_tensor_kb": round(activation_bytes / 1024.0, 2),
        "operators": ops_list,
        "unsupported_tflm_ops": unsupported,
        "tflm_compatible": len(unsupported) == 0,
    }


def export_c_header(
    tflite_bytes: bytes,
    header_path: Optional[Path] = None,
    array_name: str = "g_helpword_model_data",
) -> Path:
    """Write a C header file containing the TFLite flatbuffer byte array for ESP32."""
    out_path = Path(header_path) if header_path is not None else (
        PATHS.hardware_dir / "esp32_inference" / "helpword_model_data.h"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hex_lines: List[str] = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = tflite_bytes[i : i + 12]
        hex_lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk))

    content = (
        "#ifndef HELPWORD_MODEL_DATA_H_\n"
        "#define HELPWORD_MODEL_DATA_H_\n\n"
        "#include <cstdint>\n\n"
        f"alignas(8) const unsigned char {array_name}[] = {{\n"
        + ",\n".join(hex_lines)
        + "\n};\n"
        f"const unsigned int {array_name}_len = {len(tflite_bytes)};\n\n"
        "#endif  // HELPWORD_MODEL_DATA_H_\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path


def convert_and_evaluate_tflite(
    keras_model_path: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    float_output_path: Optional[Path] = None,
    int8_output_path: Optional[Path] = None,
    c_header_path: Optional[Path] = None,
    report_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Convert the saved Keras model to Float32 TFLite and INT8 quantized TFLite,
    inspect TFLM operator compatibility, evaluate quantization agreement on
    available validation/test samples, and emit ESP32 C header.
    """
    k_path = Path(keras_model_path) if keras_model_path is not None else PATHS.keras_model_path
    if not k_path.exists():
        raise FileNotFoundError(f"Keras model not found at {k_path}")

    proc_root = Path(processed_dir) if processed_dir is not None else PATHS.processed_dir
    f_path = Path(float_output_path) if float_output_path is not None else PATHS.tflite_float_path
    i_path = Path(int8_output_path) if int8_output_path is not None else PATHS.tflite_int8_path
    rep_path = report_output_path or (PATHS.test_results_dir / "tflite_conversion_report.json")

    model = keras.models.load_model(str(k_path))
    splits = load_processed_splits(processed_dir=proc_root)
    rep_items = splits["train"][:60] or splits["validation"][:60]
    eval_items = splits["test"] or splits["validation"]

    # 1. Float32 TFLite conversion
    converter_f32 = tf.lite.TFLiteConverter.from_keras_model(model)
    float_bytes = converter_f32.convert()
    f_path.parent.mkdir(parents=True, exist_ok=True)
    f_path.write_bytes(float_bytes)
    float_info = _inspect_tflite_model(float_bytes)

    # 2. Full-integer INT8 quantization
    rep_samples: List[np.ndarray] = []
    for wav_path, _ in rep_items:
        rep_samples.append(extract_mfcc_from_file(wav_path, config=AUDIO_CONFIG))

    def representative_dataset():
        if not rep_samples:
            # Fallback zero-mean unit-var calibration sample only if processed dir absent
            yield [
                np.zeros(
                    (1, AUDIO_CONFIG.n_mfcc, AUDIO_CONFIG.expected_num_frames, 1),
                    dtype=np.float32,
                )
            ]
        else:
            for sample in rep_samples:
                yield [sample[np.newaxis, ...].astype(np.float32)]

    converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_int8.representative_dataset = representative_dataset
    converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_int8.inference_input_type = tf.int8
    converter_int8.inference_output_type = tf.int8
    int8_bytes = converter_int8.convert()
    i_path.write_bytes(int8_bytes)
    int8_info = _inspect_tflite_model(int8_bytes)

    header_out = export_c_header(int8_bytes, header_path=c_header_path)

    # 3. Compare Keras vs Float32 TFLite vs INT8 TFLite on held-out samples
    comparison: Dict[str, Any] = {"evaluated_samples": 0}
    if eval_items:
        X_eval = np.stack(
            [extract_mfcc_from_file(p, config=AUDIO_CONFIG) for p, _ in eval_items],
            axis=0,
        ).astype(np.float32)
        y_eval = np.asarray([lbl for _, lbl in eval_items], dtype=np.int32)

        keras_preds = np.argmax(model.predict(X_eval, verbose=0), axis=1)

        f32_preds, f32_lat = _run_tflite_batch(float_bytes, X_eval)
        i8_preds, i8_lat = _run_tflite_batch(int8_bytes, X_eval)

        comparison = {
            "evaluated_samples": int(len(X_eval)),
            "keras_accuracy": round(float(np.mean(keras_preds == y_eval)), 4),
            "tflite_float32_accuracy": round(float(np.mean(f32_preds == y_eval)), 4),
            "tflite_int8_accuracy": round(float(np.mean(i8_preds == y_eval)), 4),
            "int8_vs_keras_agreement": round(float(np.mean(i8_preds == keras_preds)), 4),
            "tflite_float32_mean_latency_ms": round(f32_lat, 3),
            "tflite_int8_mean_latency_ms": round(i8_lat, 3),
        }

    report: Dict[str, Any] = {
        "keras_model_path": str(k_path),
        "float32_tflite_path": str(f_path),
        "int8_tflite_path": str(i_path),
        "c_header_path": str(header_out),
        "float32_inspection": float_info,
        "int8_inspection": int8_info,
        "evaluation_comparison": comparison,
        "hardware_status_note": (
            "Model conversion and INT8 quantization were executed on the development machine. "
            "On-device ESP32 execution requires flashing onto physical ESP32 hardware with "
            "an I2S/ADC microphone and verifying real-time MFCC feature extraction memory."
        ),
    }
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _run_tflite_batch(tflite_bytes: bytes, X: np.ndarray) -> tuple[np.ndarray, float]:
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    preds: List[int] = []
    latencies: List[float] = []
    for i in range(len(X)):
        sample = X[i : i + 1]
        if inp["dtype"] == np.int8:
            scale, zp = inp["quantization"]
            sample = np.clip(np.round(sample / scale + zp), -128, 127).astype(np.int8)
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], sample)
        interp.invoke()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        res = interp.get_tensor(out["index"])[0]
        preds.append(int(np.argmax(res)))
    return np.asarray(preds, dtype=np.int32), float(np.mean(latencies))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HelpWord CNN to Float32 & INT8 TFLite")
    parser.add_argument("--model", type=Path, default=PATHS.keras_model_path)
    args = parser.parse_args()
    report = convert_and_evaluate_tflite(keras_model_path=args.model)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
