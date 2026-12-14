"""
Real-Time and Simulated Audio Inference Pipeline for HelpWord.

Architecture separation:
- AudioStreamCapture produces 250 ms chunks on a lightweight callback thread.
- RealtimeInferencePipeline runs a separate consumer thread that maintains a
  1.0-second sliding ring buffer, runs preprocessing + CNN inference, passes
  probabilities to EmergencyDecisionEngine, and forwards outcomes to
  EmergencyResponseCoordinator.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras

from config.settings import AUDIO_CONFIG, DATASET_CONFIG, PATHS
from src.audio_capture import AudioStreamCapture, load_wav_chunks_for_simulation
from src.decision_engine import DecisionOutcome, DecisionResult, EmergencyDecisionEngine, EmergencyState
from src.emergency_response import EmergencyResponseCoordinator
from src.model import load_model_metadata
from src.preprocessing import compute_rms, extract_mfcc_features, load_audio_bytes

logger = logging.getLogger(__name__)


@dataclass
class InferenceTelemetry:
    """Snapshot of live inference state read by the Streamlit dashboard."""

    monitoring_active: bool = False
    mode: str = "idle"  # 'idle', 'live_mic', 'simulation', 'mobile_browser'
    device_id: str = "laptop"
    model_loaded: bool = False
    model_backend: str = "unloaded"
    predicted_class: str = "NONE"
    confidence: float = 0.0
    probabilities: Dict[str, float] = field(default_factory=dict)
    rms_energy: float = 0.0
    latency_ms: float = 0.0
    decision_outcome: str = DecisionOutcome.MONITORING_DISABLED.value
    decision_reason: str = "Monitoring stopped."
    engine_state: str = EmergencyState.IDLE.value
    consecutive_hits: int = 0
    required_consecutive: int = 2
    cooldown_remaining_sec: float = 0.0
    overflow_count: int = 0
    last_error: Optional[str] = None
    recent_waveform: List[float] = field(default_factory=list)
    recent_mfcc: Optional[List[List[float]]] = None
    windows_processed: int = 0
    updated_at_epoch: float = 0.0


class HelpWordPredictor:
    """
    Loads a trained Keras (.keras) or TFLite (.tflite) model and performs
    single-window inference using the canonical preprocessing pipeline.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
        use_tflite: bool = False,
    ) -> None:
        self.use_tflite = use_tflite
        self.model_path = Path(model_path) if model_path is not None else (
            PATHS.tflite_float_path if use_tflite else PATHS.keras_model_path
        )
        self.metadata_path = (
            Path(metadata_path) if metadata_path is not None else PATHS.model_metadata_path
        )
        self.class_names: List[str] = list(DATASET_CONFIG.class_names)
        self._keras_model: Optional[keras.Model] = None
        self._tflite_interpreter: Optional[tf.lite.Interpreter] = None
        self._tflite_input_details: Any = None
        self._tflite_output_details: Any = None
        self.load_error: Optional[str] = None
        self.loaded: bool = False

        self.load()

    def load(self) -> bool:
        """Load model and metadata if present; record explicit error if unavailable."""
        self.loaded = False
        self.load_error = None
        if not self.model_path.exists():
            self.load_error = f"Model file not found: {self.model_path}"
            return False

        if self.metadata_path.exists():
            try:
                meta = load_model_metadata(self.metadata_path)
                self.class_names = list(meta.get("class_names", DATASET_CONFIG.class_names))
            except Exception as exc:
                self.load_error = f"Failed to read model metadata: {exc}"
                return False

        try:
            if self.use_tflite or self.model_path.suffix == ".tflite":
                interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
                interpreter.allocate_tensors()
                self._tflite_interpreter = interpreter
                self._tflite_input_details = interpreter.get_input_details()
                self._tflite_output_details = interpreter.get_output_details()
                self._keras_model = None
            else:
                self._keras_model = keras.models.load_model(str(self.model_path))
                self._tflite_interpreter = None
            self.loaded = True
            return True
        except Exception as exc:
            self.load_error = f"Failed to load model: {exc}"
            return False

    def predict_window(self, audio_window: np.ndarray) -> Dict[str, Any]:
        """Run preprocessing + model inference on a single audio window."""
        if not self.loaded:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        arr = np.asarray(audio_window, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise ValueError("Cannot run inference on an empty audio window.")

        rms = compute_rms(arr)
        mfcc = extract_mfcc_features(arr, config=AUDIO_CONFIG, already_preprocessed=False)
        batch = mfcc[np.newaxis, ...]

        t0 = time.perf_counter()
        if self._keras_model is not None:
            probs = self._keras_model(batch, training=False).numpy()[0]
        elif self._tflite_interpreter is not None:
            inp_detail = self._tflite_input_details[0]
            out_detail = self._tflite_output_details[0]
            inp_data = batch
            if inp_detail["dtype"] == np.int8:
                scale, zp = inp_detail["quantization"]
                inp_data = np.clip(np.round(batch / scale + zp), -128, 127).astype(np.int8)
            self._tflite_interpreter.set_tensor(inp_detail["index"], inp_data)
            self._tflite_interpreter.invoke()
            out_data = self._tflite_interpreter.get_tensor(out_detail["index"])[0]
            if out_detail["dtype"] == np.int8:
                scale, zp = out_detail["quantization"]
                probs = (out_data.astype(np.float32) - zp) * scale
            else:
                probs = out_data.astype(np.float32)
        else:
            raise RuntimeError("No inference backend initialized.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        prob_map = {
            cls_name: float(probs[idx]) for idx, cls_name in enumerate(self.class_names)
        }
        top_idx = int(np.argmax(probs))
        return {
            "predicted_class": self.class_names[top_idx],
            "confidence": float(probs[top_idx]),
            "probabilities": prob_map,
            "rms_energy": rms,
            "latency_ms": latency_ms,
            "mfcc": mfcc[:, :, 0],
        }


class RealtimeInferencePipeline:
    """
    Threaded sliding-window audio inference and decision pipeline.
    """

    def __init__(
        self,
        predictor: HelpWordPredictor,
        decision_engine: EmergencyDecisionEngine,
        coordinator: EmergencyResponseCoordinator,
    ) -> None:
        self.predictor = predictor
        self.decision_engine = decision_engine
        self.coordinator = coordinator

        self._ring_buffer = np.zeros(AUDIO_CONFIG.target_num_samples, dtype=np.float32)
        self._capture: Optional[AudioStreamCapture] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._recent_events: Deque[Dict[str, Any]] = deque(maxlen=50)
        self._telemetry = InferenceTelemetry(
            model_loaded=predictor.loaded,
            model_backend="tflite" if predictor.use_tflite else "keras",
            required_consecutive=decision_engine.consecutive_windows_required,
            last_error=predictor.load_error,
        )

    def get_telemetry(self) -> InferenceTelemetry:
        with self._lock:
            return InferenceTelemetry(**self._telemetry.__dict__)

    def get_recent_window_log(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._recent_events)

    def start_live_monitoring(self, device_index: Optional[int] = None) -> None:
        """Start live microphone capture and background inference thread."""
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            if not self.predictor.loaded:
                self.predictor.load()
            if not self.predictor.loaded:
                msg = self.predictor.load_error or "Trained model not available."
                self._telemetry.last_error = msg
                raise RuntimeError(msg)

            self._ring_buffer.fill(0.0)
            self._stop_event.clear()
            self._capture = AudioStreamCapture(
                sample_rate=AUDIO_CONFIG.sample_rate,
                chunk_duration_sec=AUDIO_CONFIG.chunk_duration_sec,
                device_index=device_index,
            )
            try:
                self._capture.start()
            except Exception as exc:
                self._telemetry.last_error = str(exc)
                self._capture = None
                raise

            self.decision_engine.set_monitoring(True)
            self._telemetry.monitoring_active = True
            self._telemetry.mode = "live_mic"
            self._telemetry.device_id = "laptop"
            self._telemetry.model_loaded = True
            self._telemetry.last_error = None
            self._telemetry.engine_state = self.decision_engine.current_state().value

            self._worker_thread = threading.Thread(
                target=self._live_loop,
                daemon=True,
                name="helpword-live-inference",
            )
            self._worker_thread.start()

    def stop_monitoring(self) -> None:
        """Stop inference thread and release microphone cleanly."""
        self._stop_event.set()
        thread = self._worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.5)
        with self._lock:
            self._worker_thread = None
            if self._capture is not None:
                self._capture.stop()
                self._capture = None
            self.decision_engine.set_monitoring(False)
            self._telemetry.monitoring_active = False
            self._telemetry.mode = "idle"
            self._telemetry.engine_state = self.decision_engine.current_state().value

    def _run_chunks_simulation(
        self,
        chunks: List[np.ndarray],
        source_mode: str,
        device_id: str,
        realtime_pacing: bool = False,
    ) -> List[DecisionResult]:
        if not self.predictor.loaded:
            self.predictor.load()
        if not self.predictor.loaded:
            raise RuntimeError(self.predictor.load_error or "Model is not loaded.")

        was_monitoring = self.decision_engine.monitoring_enabled
        self.decision_engine.set_monitoring(True)
        self._ring_buffer.fill(0.0)
        results: List[DecisionResult] = []
        try:
            for chunk in chunks:
                decision = self._process_chunk(
                    chunk,
                    source_mode=source_mode,
                    overflow_count=0,
                    device_id=device_id,
                )
                results.append(decision)
                if realtime_pacing:
                    time.sleep(AUDIO_CONFIG.chunk_duration_sec * 0.5)
        finally:
            self.decision_engine.set_monitoring(was_monitoring)
            with self._lock:
                self._telemetry.mode = "live_mic" if was_monitoring else "idle"
                self._telemetry.monitoring_active = was_monitoring
                self._telemetry.engine_state = self.decision_engine.current_state().value
        return results

    def run_file_simulation(
        self,
        wav_path: Path,
        realtime_pacing: bool = False,
        device_id: str = "simulation_wav",
    ) -> List[DecisionResult]:
        """Simulate real-time chunked monitoring on a WAV file for offline demos."""
        chunks = load_wav_chunks_for_simulation(
            wav_path,
            sample_rate=AUDIO_CONFIG.sample_rate,
            chunk_duration_sec=AUDIO_CONFIG.chunk_duration_sec,
        )
        if not chunks:
            raise ValueError(f"No audio chunks found in {wav_path}")
        return self._run_chunks_simulation(
            chunks,
            source_mode="simulation",
            device_id=device_id,
            realtime_pacing=realtime_pacing,
        )

    def run_bytes_simulation(
        self,
        raw_bytes: bytes,
        device_id: str = "mobile_browser",
        source_mode: str = "mobile_browser",
    ) -> List[DecisionResult]:
        """Process in-memory audio bytes (e.g. mobile/browser microphone capture)."""
        audio, _ = load_audio_bytes(raw_bytes, target_sr=AUDIO_CONFIG.sample_rate, source_name=device_id)
        chunk_len = int(round(AUDIO_CONFIG.sample_rate * AUDIO_CONFIG.chunk_duration_sec))
        target_len = AUDIO_CONFIG.target_num_samples
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        chunks = [audio[i : i + chunk_len] for i in range(0, len(audio), chunk_len) if i < len(audio)]
        if not chunks:
            raise ValueError(f"No audio chunks decoded from {device_id}")
        return self._run_chunks_simulation(
            chunks,
            source_mode=source_mode,
            device_id=device_id,
            realtime_pacing=False,
        )

    def _live_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                cap = self._capture
                if cap is None or not cap.is_running:
                    break
                chunk = cap.read_chunk(timeout_sec=0.4)
                if chunk is None:
                    continue
                self._process_chunk(
                    chunk,
                    source_mode="live",
                    overflow_count=cap.overflow_count,
                    device_id="laptop",
                )
        except Exception as exc:
            logger.exception("Live inference loop interrupted: %s", exc)
            with self._lock:
                self._telemetry.last_error = f"Stream interrupted: {exc}"
        finally:
            with self._lock:
                if self._capture is not None:
                    self._capture.stop()
                    self._capture = None
                self.decision_engine.set_monitoring(False)
                self._telemetry.monitoring_active = False
                self._telemetry.mode = "idle"
                self._telemetry.engine_state = self.decision_engine.current_state().value

    def _process_chunk(
        self,
        chunk: np.ndarray,
        source_mode: str,
        overflow_count: int,
        device_id: str = "laptop",
    ) -> DecisionResult:
        step = len(chunk)
        if step >= len(self._ring_buffer):
            self._ring_buffer[:] = chunk[-len(self._ring_buffer) :]
        else:
            self._ring_buffer = np.roll(self._ring_buffer, -step)
            self._ring_buffer[-step:] = chunk

        pred = self.predictor.predict_window(self._ring_buffer)
        decision = self.decision_engine.evaluate(
            probabilities=pred["probabilities"],
            rms_energy=pred["rms_energy"],
        )
        # Persist detections to DB (without raw audio)
        self.coordinator.handle_decision(
            decision,
            source_mode=source_mode,
            device_id=device_id,
            log_all_windows=True,
        )

        # Downsample waveform to 400 points for smooth UI rendering
        wave_ds = self._ring_buffer[:: max(1, len(self._ring_buffer) // 400)].tolist()
        with self._lock:
            self._telemetry.monitoring_active = True
            self._telemetry.mode = source_mode if source_mode != "live" else "live_mic"
            self._telemetry.device_id = device_id
            self._telemetry.model_loaded = True
            self._telemetry.predicted_class = decision.predicted_class
            self._telemetry.confidence = decision.confidence
            self._telemetry.probabilities = decision.probabilities
            self._telemetry.rms_energy = decision.rms_energy
            self._telemetry.latency_ms = pred["latency_ms"]
            self._telemetry.decision_outcome = decision.outcome.value
            self._telemetry.decision_reason = decision.reason
            self._telemetry.engine_state = decision.state.value
            self._telemetry.consecutive_hits = decision.consecutive_hits
            self._telemetry.required_consecutive = decision.required_consecutive
            self._telemetry.cooldown_remaining_sec = decision.cooldown_remaining_sec
            self._telemetry.overflow_count = overflow_count
            self._telemetry.recent_waveform = wave_ds
            self._telemetry.recent_mfcc = pred["mfcc"].tolist()
            self._telemetry.windows_processed += 1
            self._telemetry.updated_at_epoch = time.time()

            self._recent_events.appendleft(
                {
                    "timestamp": time.strftime("%H:%M:%S"),
                    "predicted_class": decision.predicted_class,
                    "confidence": round(decision.confidence, 3),
                    "outcome": decision.outcome.value,
                    "rms": round(decision.rms_energy, 5),
                }
            )
        return decision
