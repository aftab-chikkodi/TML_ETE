"""
Emergency Response Controller for HelpWord.

Coordinates two independent response mechanisms:
1. Local Response (offline-first, zero internet dependency):
   - Audible alarm synthesis/playback (sounddevice with Windows winsound fallback)
   - Prominent emergency state management
   - SQLite event logging
   - Cooldown protection and manual reset
2. Remote Notification (optional, modular, disabled by default):
   - Dispatches via NotificationManager in a non-blocking worker thread
   - Updates explicit delivery status in SQLite
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from src.database import HelpWordDatabase, utc_now_iso
from src.decision_engine import DecisionResult, EmergencyDecisionEngine
from src.notifications import DeliveryStatus, NotificationManager, NotificationOutcome

logger = logging.getLogger(__name__)


class LocalAlarmPlayer:
    """Offline audible siren generator that stops cleanly on reset."""

    def __init__(self, sample_rate: int = 16000, enabled: bool = True) -> None:
        self.sample_rate = sample_rate
        self.enabled = enabled
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active = False
        self._lock = threading.Lock()

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self, max_duration_sec: float = 30.0) -> bool:
        """Start looping audible emergency tone in background thread."""
        with self._lock:
            if self._active:
                return True
            self._active = True
            self._stop_event.clear()
            if not self.enabled:
                return True
            self._thread = threading.Thread(
                target=self._alarm_loop,
                args=(max_duration_sec,),
                daemon=True,
                name="helpword-local-alarm",
            )
            self._thread.start()
            return True

    def stop(self) -> None:
        """Stop audible alarm immediately."""
        with self._lock:
            self._stop_event.set()
            self._active = False
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    def _build_siren_burst(self, duration_sec: float = 0.8) -> np.ndarray:
        t = np.linspace(0.0, duration_sec, int(self.sample_rate * duration_sec), endpoint=False)
        half = len(t) // 2
        tone = np.empty_like(t, dtype=np.float32)
        tone[:half] = 0.35 * np.sin(2.0 * np.pi * 880.0 * t[:half])
        tone[half:] = 0.35 * np.sin(2.0 * np.pi * 660.0 * t[half:])
        return tone

    def _alarm_loop(self, max_duration_sec: float) -> None:
        start_time = time.monotonic()
        burst = self._build_siren_burst()
        while not self._stop_event.is_set():
            if (time.monotonic() - start_time) >= max_duration_sec:
                break
            played = False
            try:
                import sounddevice as sd

                sd.play(burst, samplerate=self.sample_rate, blocking=True)
                played = True
            except Exception as exc:
                logger.debug("sounddevice alarm playback failed: %s", exc)

            if not played and sys.platform.startswith("win"):
                try:
                    import winsound

                    winsound.Beep(880, 350)
                    if not self._stop_event.is_set():
                        winsound.Beep(660, 350)
                    played = True
                except Exception as exc:
                    logger.debug("winsound fallback failed: %s", exc)

            if not played:
                # Headless / no audio device fallback: stay in active alarm state
                self._stop_event.wait(0.8)
            else:
                self._stop_event.wait(0.15)
        self._active = False


class EmergencyResponseCoordinator:
    """Connects DecisionEngine triggers to local alarm, database, and notifications."""

    def __init__(
        self,
        db: HelpWordDatabase,
        decision_engine: EmergencyDecisionEngine,
        notification_manager: Optional[NotificationManager] = None,
        alarm_enabled: bool = True,
    ) -> None:
        self.db = db
        self.decision_engine = decision_engine
        self.notification_manager = notification_manager or NotificationManager(db=db)
        self.alarm = LocalAlarmPlayer(enabled=alarm_enabled)
        self.last_event_uid: Optional[str] = None
        self.last_notification_status: str = DeliveryStatus.DISABLED.value
        self.last_notification_outcomes: List[NotificationOutcome] = []
        self._lock = threading.RLock()

    def handle_decision(
        self,
        decision: DecisionResult,
        source_mode: str = "live",
        device_id: str = "laptop",
        log_all_windows: bool = True,
    ) -> Optional[str]:
        """Process a DecisionResult; activate response if triggered."""
        with self._lock:
            event_uid = decision.event_uid
            if log_all_windows:
                self.db.log_detection(
                    predicted_class=decision.predicted_class,
                    confidence=decision.confidence,
                    probabilities=decision.probabilities,
                    decision_result=decision.outcome.value,
                    decision_reason=decision.reason,
                    rms_energy=decision.rms_energy,
                    source_mode=source_mode,
                    device_id=device_id,
                    emergency_event_uid=event_uid,
                )

            if not decision.triggered or not event_uid:
                return None

            self._activate_emergency(
                event_uid=event_uid,
                predicted_class=decision.predicted_class,
                confidence=decision.confidence,
                decision_result=decision.outcome.value,
                is_manual_test=False,
                device_id=device_id,
                metadata=decision.to_metadata(),
            )
            return event_uid

    def trigger_manual_test(
        self,
        trigger_remote_test: bool = True,
        device_id: str = "laptop",
    ) -> str:
        """Explicitly trigger an emergency test from UI or CLI."""
        with self._lock:
            event_uid = self.decision_engine.trigger_manual_test()
            self._activate_emergency(
                event_uid=event_uid,
                predicted_class="MANUAL_TEST",
                confidence=1.0,
                decision_result="MANUAL_TEST_TRIGGER",
                is_manual_test=True,
                device_id=device_id,
                metadata={"source": "manual_dashboard_trigger", "device_id": device_id},
                force_test_notification=trigger_remote_test,
            )
            return event_uid

    def _activate_emergency(
        self,
        event_uid: str,
        predicted_class: str,
        confidence: float,
        decision_result: str,
        is_manual_test: bool,
        metadata: Dict[str, Any],
        device_id: str = "laptop",
        force_test_notification: bool = False,
    ) -> None:
        self.last_event_uid = event_uid
        self.alarm.start()
        response_status = "ALARM_ACTIVE"
        self.last_notification_status = DeliveryStatus.REQUESTED.value

        self.db.log_emergency_event(
            event_uid=event_uid,
            predicted_class=predicted_class,
            confidence=confidence,
            decision_result=decision_result,
            response_status=response_status,
            notification_status=self.last_notification_status,
            is_manual_test=is_manual_test,
            device_id=device_id,
            metadata=metadata,
        )

        # Dispatch remote notifications asynchronously so local alarm is instantaneous
        worker = threading.Thread(
            target=self._dispatch_remote,
            args=(event_uid, predicted_class, confidence, is_manual_test or force_test_notification),
            daemon=True,
            name=f"helpword-notify-{event_uid}",
        )
        worker.start()

    def _dispatch_remote(
        self,
        event_uid: str,
        predicted_class: str,
        confidence: float,
        is_test: bool,
    ) -> None:
        outcomes = self.notification_manager.dispatch(
            event_uid=event_uid,
            predicted_class=predicted_class,
            confidence=confidence,
            is_test=is_test,
        )
        summary = self.notification_manager.summarize_status(outcomes)
        with self._lock:
            self.last_notification_outcomes = outcomes
            self.last_notification_status = summary
        try:
            self.db.update_emergency_status(
                event_uid=event_uid,
                notification_status=summary,
            )
        except Exception as exc:
            logger.warning("Failed to update notification status for %s: %s", event_uid, exc)

    def reset_emergency(self) -> None:
        """Stop local alarm, clear decision engine lock, and update DB records."""
        with self._lock:
            self.alarm.stop()
            self.decision_engine.manual_reset()
            self.db.mark_all_emergencies_reset(reset_timestamp=utc_now_iso())

    def shutdown(self) -> None:
        """Release alarm resources cleanly on application exit."""
        self.alarm.stop()
