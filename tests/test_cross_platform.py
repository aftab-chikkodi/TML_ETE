"""Tests for HelpWord 2.0 modular packages (core, devices, services) and cross-device flows."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import numpy as np
import soundfile as sf

from core import (
    EmergencyDecisionEngine,
    HelpWordPredictor,
    RealtimeInferencePipeline,
    extract_mfcc_features,
    load_audio_bytes,
)
from devices import (
    ESP32HardwareAdapter,
    LaptopAudioAdapter,
    MobileBrowserAudioAdapter,
    get_device_compatibility_matrix,
)
from services import EmergencyResponseCoordinator, HelpWordDatabase, NotificationManager


def test_core_services_devices_exports_and_matrix():
    matrix = get_device_compatibility_matrix()
    assert len(matrix) == 3
    platforms = {row.platform for row in matrix}
    assert any("Laptop" in p for p in platforms)
    assert any("Mobile" in p for p in platforms)
    assert any("ESP32" in p for p in platforms)

    esp = ESP32HardwareAdapter().get_readiness_status()
    assert esp["on_device_verified"] is False
    assert isinstance(esp["firmware_exists"], bool)
    assert LaptopAudioAdapter().device_id == "laptop"


def test_mobile_browser_audio_bytes_and_device_id_logging(tmp_path: Path):
    # Create an in-memory 1.2s stereo 44.1 kHz WAV simulating browser mic recording
    sr = 44100
    t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.25 * np.sin(2 * np.pi * 440.0 * t)] * 2, axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV")
    wav_bytes = buf.getvalue()

    mono_16k, out_sr = load_audio_bytes(wav_bytes, target_sr=16000)
    assert out_sr == 16000
    assert mono_16k.ndim == 1
    mfcc = extract_mfcc_features(mono_16k[:16000])
    assert mfcc.shape == (40, 101, 1)

    db = HelpWordDatabase(tmp_path / "hw2.db")
    eng = EmergencyDecisionEngine()
    coord = EmergencyResponseCoordinator(db, eng, NotificationManager(db=db), alarm_enabled=False)
    pred = HelpWordPredictor()
    if pred.loaded:
        pipe = RealtimeInferencePipeline(pred, eng, coord)
        results = MobileBrowserAudioAdapter().process_browser_recording(pipe, wav_bytes)
        assert len(results) >= 1
        detections = db.get_detection_history(limit=10)
        assert detections and detections[0]["device_id"] == "mobile_browser"

    uid = coord.trigger_manual_test(trigger_remote_test=True, device_id="mobile_browser")
    events = db.get_emergency_events(limit=5)
    assert any(e["event_uid"] == uid and e["device_id"] == "mobile_browser" for e in events)
    coord.shutdown()


def test_sqlite_auto_migrates_legacy_schema_without_device_id(tmp_path: Path):
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE emergency_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_uid TEXT NOT NULL UNIQUE,
            timestamp TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            decision_result TEXT NOT NULL,
            response_status TEXT NOT NULL,
            notification_status TEXT NOT NULL,
            is_manual_test INTEGER NOT NULL DEFAULT 0,
            is_active INTEGER NOT NULL DEFAULT 1,
            reset_timestamp TEXT,
            metadata_json TEXT
        );
        CREATE TABLE detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            probabilities_json TEXT NOT NULL,
            decision_result TEXT NOT NULL,
            decision_reason TEXT NOT NULL,
            rms_energy REAL NOT NULL,
            source_mode TEXT NOT NULL DEFAULT 'live',
            emergency_event_uid TEXT
        );
        """
    )
    conn.close()

    db = HelpWordDatabase(legacy_db)
    db.log_emergency_event("u1", "BACHAAO", 0.9, "EMERGENCY_TRIGGERED", "ALARM_ACTIVE", device_id="esp32")
    assert db.get_emergency_events()[0]["device_id"] == "esp32"
