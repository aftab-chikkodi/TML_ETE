"""Unit tests for the SQLite persistence layer."""

from pathlib import Path

from src.database import HelpWordDatabase


def test_database_lifecycle_and_queries(tmp_path: Path):
    db = HelpWordDatabase(db_path=tmp_path / "test_helpword.db")

    det_id = db.log_detection(
        predicted_class="BACHAAO",
        confidence=0.91,
        probabilities={"BACHAAO": 0.91, "BACKGROUND": 0.06, "NOISE": 0.03},
        decision_result="EMERGENCY_TRIGGERED",
        decision_reason="Confirmed across 2 consecutive windows.",
        rms_energy=0.045,
        source_mode="simulation",
        emergency_event_uid="hw-test001",
    )
    assert det_id > 0

    ev_id = db.log_emergency_event(
        event_uid="hw-test001",
        predicted_class="BACHAAO",
        confidence=0.91,
        decision_result="EMERGENCY_TRIGGERED",
        response_status="ALARM_ACTIVE",
        notification_status="REQUESTED",
        metadata={"consecutive_hits": 2},
    )
    assert ev_id > 0

    notif_id = db.log_notification(
        event_uid="hw-test001",
        channel="laptop_webhook",
        recipient="trusted@example.test",
        status="SIMULATED_TEST",
        attempts=1,
        is_test_mode=True,
        detail="Simulated test delivery.",
    )
    assert notif_id > 0

    db.update_emergency_status("hw-test001", notification_status="SIMULATED_TEST")
    events = db.get_emergency_events()
    assert len(events) == 1
    assert events[0]["notification_status"] == "SIMULATED_TEST"
    assert events[0]["is_active"] is True

    reset_count = db.mark_all_emergencies_reset()
    assert reset_count == 1
    events_after = db.get_emergency_events()
    assert events_after[0]["is_active"] is False
    assert events_after[0]["response_status"] == "MANUALLY_RESET"

    db.set_config("confidence_threshold", 0.82)
    assert db.get_config("confidence_threshold") == 0.82
    assert len(db.get_detection_history()) == 1
    assert len(db.get_notification_history(event_uid="hw-test001")) == 1
