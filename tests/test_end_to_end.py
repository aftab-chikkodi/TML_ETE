"""
End-to-End Integration Test (using clearly labeled synthetic acoustic fixtures
inside pytest tmp_path so real workspace dataset/ and models/ are never polluted
with fabricated samples).

Exercises:
- Dataset validation, deduplication, speaker-independent split & augmentation
- MFCC feature extraction
- CNN training & Keras model saving
- Held-out test evaluation & plots
- Float32 & INT8 TFLite conversion + C header export
- Offline simulation inference + Decision Engine + SQLite + Emergency Response
"""

from pathlib import Path

import numpy as np
import soundfile as sf

from config.settings import AUDIO_CONFIG, DatasetConfig, TrainingConfig
from src.database import HelpWordDatabase
from src.dataset_loader import build_processed_dataset
from src.decision_engine import EmergencyDecisionEngine
from src.emergency_response import EmergencyResponseCoordinator
from src.evaluate import evaluate_model
from src.inference import HelpWordPredictor, RealtimeInferencePipeline
from src.notifications import NotificationManager
from src.tflite_export import convert_and_evaluate_tflite
from src.train import train_model


def _write_synthetic_fixture_dataset(raw_root: Path) -> Path:
    rng = np.random.default_rng(123)
    sr = AUDIO_CONFIG.sample_rate
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)

    for folder in ("bachao", "background", "noise"):
        (raw_root / folder).mkdir(parents=True, exist_ok=True)

    # Create 4 distinct speakers x 2 clips each per class for speaker-independent splitting
    sample_bachao_path = None
    for spk in range(1, 5):
        for utt in range(1, 3):
            # Distinct two-syllable harmonic chirp for synthetic BACHAAO fixture
            freq = 500.0 + spk * 30.0 + utt * 5.0
            env = np.exp(-3.0 * np.abs(t - 0.5))
            wave_b = 0.45 * env * np.sin(2.0 * np.pi * freq * t) + 0.01 * rng.normal(size=sr)
            p_b = raw_root / "bachao" / f"spk{spk:02d}_utt{utt}.wav"
            sf.write(str(p_b), wave_b.astype(np.float32), sr)
            if sample_bachao_path is None:
                sample_bachao_path = p_b

            # Distinct steady low tone for synthetic BACKGROUND speech fixture
            wave_bg = 0.35 * np.sin(2.0 * np.pi * (180.0 + spk * 10.0) * t) + 0.02 * rng.normal(size=sr)
            p_bg = raw_root / "background" / f"spk{spk:02d}_utt{utt}.wav"
            sf.write(str(p_bg), wave_bg.astype(np.float32), sr)

            # Broadband noise fixture
            wave_n = (0.08 + 0.01 * spk) * rng.normal(size=sr)
            p_n = raw_root / "noise" / f"spk{spk:02d}_utt{utt}.wav"
            sf.write(str(p_n), wave_n.astype(np.float32), sr)

    assert sample_bachao_path is not None
    return sample_bachao_path


def test_full_pipeline_end_to_end_on_isolated_fixtures(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    plots_dir = tmp_path / "plots"
    outputs_dir = tmp_path / "outputs"
    model_path = tmp_path / "models" / "helpword_cnn.keras"
    meta_path = tmp_path / "models" / "helpword_metadata.json"

    sample_wav = _write_synthetic_fixture_dataset(raw_dir)

    ds_cfg = DatasetConfig(augment_train=True, augmentations_per_train_sample=1)
    summary = build_processed_dataset(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        dataset_config=ds_cfg,
        summary_output_path=outputs_dir / "dataset_summary.json",
        plot_output_path=plots_dir / "class_distribution.png",
    )
    assert summary["total_valid_raw_files"] == 24
    assert (plots_dir / "class_distribution.png").exists()

    train_cfg = TrainingConfig(batch_size=8, epochs=4, early_stopping_patience=3)
    train_res = train_model(
        processed_dir=proc_dir,
        model_output_path=model_path,
        metadata_output_path=meta_path,
        plots_dir=plots_dir,
        outputs_dir=outputs_dir,
        config=train_cfg,
    )
    assert model_path.exists()
    assert meta_path.exists()
    assert train_res["epochs_ran"] >= 1

    eval_rep = evaluate_model(
        model_path=model_path,
        metadata_path=meta_path,
        processed_dir=proc_dir,
        plots_dir=plots_dir,
        report_output_path=outputs_dir / "eval_report.json",
    )
    assert eval_rep["test_samples"] > 0
    assert (plots_dir / "confusion_matrix.png").exists()

    tflite_rep = convert_and_evaluate_tflite(
        keras_model_path=model_path,
        processed_dir=proc_dir,
        float_output_path=tmp_path / "models" / "float32.tflite",
        int8_output_path=tmp_path / "models" / "int8.tflite",
        c_header_path=tmp_path / "hw" / "helpword_model_data.h",
        report_output_path=outputs_dir / "tflite_report.json",
    )
    assert tflite_rep["int8_inspection"]["tflm_compatible"] is True
    assert (tmp_path / "hw" / "helpword_model_data.h").exists()

    # Test real-time simulation + decision engine + response + DB
    db = HelpWordDatabase(db_path=tmp_path / "e2e.db")
    engine = EmergencyDecisionEngine(confidence_threshold=0.50, consecutive_windows_required=1)
    notif = NotificationManager(db=db)
    coord = EmergencyResponseCoordinator(
        db=db, decision_engine=engine, notification_manager=notif, alarm_enabled=False
    )
    predictor = HelpWordPredictor(model_path=model_path, metadata_path=meta_path)
    assert predictor.loaded
    pipeline = RealtimeInferencePipeline(predictor=predictor, decision_engine=engine, coordinator=coord)

    results = pipeline.run_file_simulation(sample_wav, realtime_pacing=False)
    assert len(results) == 4
    assert len(db.get_detection_history()) == 4

    # Verify manual test & reset flow
    uid = coord.trigger_manual_test(trigger_remote_test=True)
    assert coord.alarm.is_active
    assert any(e["event_uid"] == uid for e in db.get_emergency_events())
    coord.reset_emergency()
    assert not coord.alarm.is_active
    assert not engine.emergency_active
