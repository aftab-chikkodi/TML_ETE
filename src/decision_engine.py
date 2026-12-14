"""
Explainable Temporal Decision Engine for HelpWord.

Evaluates frame/window predictions from the CNN classifier along with:
- System monitoring state
- Audio RMS energy floor (suppresses near-silence)
- Target class verification (BACHAAO)
- Heuristic softmax confidence threshold
- Margin over the runner-up class
- Consecutive-window temporal consistency and sliding history verification
- Post-trigger cooldown suppression
- Explicit emergency state management and manual reset

Note: Softmax outputs from the neural network are heuristic confidence scores
and are NOT claimed to be calibrated probabilities unless explicit calibration
is performed and verified.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, Dict, Optional

from config.settings import DECISION_CONFIG


class DecisionOutcome(str, Enum):
    """Possible outcomes for a single evaluated inference window."""

    MONITORING_DISABLED = "MONITORING_DISABLED"
    SILENCE_SUPPRESSED = "SILENCE_SUPPRESSED"
    NON_TARGET_CLASS = "NON_TARGET_CLASS"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    LOW_MARGIN = "LOW_MARGIN"
    PENDING_CONFIRMATION = "PENDING_CONFIRMATION"
    COOLDOWN_SUPPRESSED = "COOLDOWN_SUPPRESSED"
    EMERGENCY_TRIGGERED = "EMERGENCY_TRIGGERED"


class EmergencyState(str, Enum):
    """Lifecycle states of the HelpWord emergency detector."""

    IDLE = "IDLE"
    MONITORING = "MONITORING"
    CONFIRMING = "CONFIRMING"
    EMERGENCY_ACTIVE = "EMERGENCY_ACTIVE"
    COOLDOWN = "COOLDOWN"


@dataclass
class DecisionResult:
    """Explainable record of a single decision engine evaluation."""

    outcome: DecisionOutcome
    state: EmergencyState
    triggered: bool
    predicted_class: str
    confidence: float
    target_probability: float
    runner_up_margin: float
    consecutive_hits: int
    required_consecutive: int
    cooldown_remaining_sec: float
    rms_energy: float
    reason: str
    event_uid: Optional[str] = None
    probabilities: Dict[str, float] = field(default_factory=dict)

    def to_metadata(self) -> Dict[str, object]:
        return {
            "outcome": self.outcome.value,
            "state": self.state.value,
            "triggered": self.triggered,
            "predicted_class": self.predicted_class,
            "confidence": round(self.confidence, 4),
            "target_probability": round(self.target_probability, 4),
            "runner_up_margin": round(self.runner_up_margin, 4),
            "consecutive_hits": self.consecutive_hits,
            "required_consecutive": self.required_consecutive,
            "cooldown_remaining_sec": round(self.cooldown_remaining_sec, 2),
            "rms_energy": round(self.rms_energy, 6),
            "reason": self.reason,
            "event_uid": self.event_uid,
        }


class EmergencyDecisionEngine:
    """Stateful temporal validator and emergency trigger controller."""

    def __init__(
        self,
        target_class: str = DECISION_CONFIG.target_class,
        confidence_threshold: float = DECISION_CONFIG.confidence_threshold,
        consecutive_windows_required: int = DECISION_CONFIG.consecutive_windows_required,
        history_window_size: int = DECISION_CONFIG.history_window_size,
        min_positive_in_history: int = DECISION_CONFIG.min_positive_in_history,
        cooldown_seconds: float = DECISION_CONFIG.cooldown_seconds,
        min_margin_over_next_class: float = DECISION_CONFIG.min_margin_over_next_class,
        min_audio_rms: float = DECISION_CONFIG.min_audio_rms,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in (0.0, 1.0]")
        if consecutive_windows_required < 1:
            raise ValueError("consecutive_windows_required must be >= 1")
        if cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be >= 0.0")

        self.target_class = target_class
        self.confidence_threshold = float(confidence_threshold)
        self.consecutive_windows_required = int(consecutive_windows_required)
        self.history_window_size = max(int(history_window_size), self.consecutive_windows_required)
        self.min_positive_in_history = max(
            int(min_positive_in_history), self.consecutive_windows_required
        )
        self.cooldown_seconds = float(cooldown_seconds)
        self.min_margin_over_next_class = float(min_margin_over_next_class)
        self.min_audio_rms = float(min_audio_rms)
        self._clock = clock or time.monotonic

        self.monitoring_enabled: bool = False
        self.emergency_active: bool = False
        self.active_event_uid: Optional[str] = None
        self.consecutive_hits: int = 0
        self._recent_positives: Deque[bool] = deque(maxlen=self.history_window_size)
        self._last_trigger_time: Optional[float] = None

    def set_monitoring(self, enabled: bool) -> None:
        """Enable or disable active evaluation without clearing active emergency state."""
        self.monitoring_enabled = bool(enabled)
        if not self.monitoring_enabled:
            self.consecutive_hits = 0
            self._recent_positives.clear()

    def update_parameters(
        self,
        confidence_threshold: Optional[float] = None,
        consecutive_windows_required: Optional[int] = None,
        cooldown_seconds: Optional[float] = None,
    ) -> None:
        """Update runtime thresholds dynamically from dashboard settings."""
        if confidence_threshold is not None:
            if not 0.0 < confidence_threshold <= 1.0:
                raise ValueError("confidence_threshold must be in (0.0, 1.0]")
            self.confidence_threshold = float(confidence_threshold)
        if consecutive_windows_required is not None:
            if consecutive_windows_required < 1:
                raise ValueError("consecutive_windows_required must be >= 1")
            self.consecutive_windows_required = int(consecutive_windows_required)
            self.history_window_size = max(
                self.history_window_size, self.consecutive_windows_required
            )
            self.min_positive_in_history = self.consecutive_windows_required
            self._recent_positives = deque(
                self._recent_positives, maxlen=self.history_window_size
            )
        if cooldown_seconds is not None:
            if cooldown_seconds < 0.0:
                raise ValueError("cooldown_seconds must be >= 0.0")
            self.cooldown_seconds = float(cooldown_seconds)

    def cooldown_remaining(self) -> float:
        """Return remaining cooldown duration in seconds."""
        if self._last_trigger_time is None or self.cooldown_seconds <= 0.0:
            return 0.0
        elapsed = self._clock() - self._last_trigger_time
        remaining = self.cooldown_seconds - elapsed
        return max(0.0, remaining)

    def current_state(self) -> EmergencyState:
        """Compute the high-level state of the decision engine."""
        if self.emergency_active:
            return EmergencyState.EMERGENCY_ACTIVE
        if self.cooldown_remaining() > 0.0:
            return EmergencyState.COOLDOWN
        if not self.monitoring_enabled:
            return EmergencyState.IDLE
        if self.consecutive_hits > 0:
            return EmergencyState.CONFIRMING
        return EmergencyState.MONITORING

    def manual_reset(self) -> None:
        """Clear active emergency state, consecutive buffers, and cooldown lock."""
        self.emergency_active = False
        self.active_event_uid = None
        self.consecutive_hits = 0
        self._recent_positives.clear()
        self._last_trigger_time = None

    def trigger_manual_test(self) -> str:
        """Activate emergency state explicitly for manual verification/testing."""
        event_uid = f"manual-{uuid.uuid4().hex[:12]}"
        self.emergency_active = True
        self.active_event_uid = event_uid
        self._last_trigger_time = self._clock()
        self.consecutive_hits = 0
        self._recent_positives.clear()
        return event_uid

    def evaluate(
        self,
        probabilities: Dict[str, float],
        rms_energy: float = 0.05,
    ) -> DecisionResult:
        """
        Evaluate a single window's predicted class probabilities and audio RMS.

        Args:
            probabilities: Mapping from class name (e.g. BACHAAO, BACKGROUND, NOISE)
                           to model softmax score in [0, 1].
            rms_energy: Root-mean-square amplitude of the analyzed audio window.
        """
        if not probabilities:
            raise ValueError("probabilities dictionary must not be empty")

        sorted_probs = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
        predicted_class, top_confidence = sorted_probs[0]
        target_prob = float(probabilities.get(self.target_class, 0.0))
        other_probs = [p for cls, p in sorted_probs if cls != self.target_class]
        max_other_prob = max(other_probs) if other_probs else 0.0
        margin = target_prob - max_other_prob

        cooldown_rem = self.cooldown_remaining()

        # 1. Check monitoring state
        if not self.monitoring_enabled:
            return DecisionResult(
                outcome=DecisionOutcome.MONITORING_DISABLED,
                state=self.current_state(),
                triggered=False,
                predicted_class=predicted_class,
                confidence=float(top_confidence),
                target_probability=target_prob,
                runner_up_margin=margin,
                consecutive_hits=0,
                required_consecutive=self.consecutive_windows_required,
                cooldown_remaining_sec=cooldown_rem,
                rms_energy=float(rms_energy),
                reason="Monitoring is disabled; prediction ignored for emergency trigger.",
                probabilities=dict(probabilities),
            )

        # 2. Suppress near-silence windows before trusting classifier outputs
        if rms_energy < self.min_audio_rms:
            self.consecutive_hits = 0
            self._recent_positives.append(False)
            return DecisionResult(
                outcome=DecisionOutcome.SILENCE_SUPPRESSED,
                state=self.current_state(),
                triggered=False,
                predicted_class=predicted_class,
                confidence=float(top_confidence),
                target_probability=target_prob,
                runner_up_margin=margin,
                consecutive_hits=self.consecutive_hits,
                required_consecutive=self.consecutive_windows_required,
                cooldown_remaining_sec=cooldown_rem,
                rms_energy=float(rms_energy),
                reason=(
                    f"Audio RMS energy ({rms_energy:.5f}) is below minimum speech floor "
                    f"({self.min_audio_rms:.5f})."
                ),
                probabilities=dict(probabilities),
            )

        # 3. Check predicted class
        if predicted_class != self.target_class:
            self.consecutive_hits = 0
            self._recent_positives.append(False)
            return DecisionResult(
                outcome=DecisionOutcome.NON_TARGET_CLASS,
                state=self.current_state(),
                triggered=False,
                predicted_class=predicted_class,
                confidence=float(top_confidence),
                target_probability=target_prob,
                runner_up_margin=margin,
                consecutive_hits=self.consecutive_hits,
                required_consecutive=self.consecutive_windows_required,
                cooldown_remaining_sec=cooldown_rem,
                rms_energy=float(rms_energy),
                reason=(
                    f"Predicted class '{predicted_class}' ({top_confidence:.2f}) is not "
                    f"target keyword '{self.target_class}'."
                ),
                probabilities=dict(probabilities),
            )

        # 4. Check minimum heuristic confidence threshold
        if target_prob < self.confidence_threshold:
            self.consecutive_hits = 0
            self._recent_positives.append(False)
            return DecisionResult(
                outcome=DecisionOutcome.LOW_CONFIDENCE,
                state=self.current_state(),
                triggered=False,
                predicted_class=predicted_class,
                confidence=float(top_confidence),
                target_probability=target_prob,
                runner_up_margin=margin,
                consecutive_hits=self.consecutive_hits,
                required_consecutive=self.consecutive_windows_required,
                cooldown_remaining_sec=cooldown_rem,
                rms_energy=float(rms_energy),
                reason=(
                    f"'{self.target_class}' confidence ({target_prob:.3f}) is below "
                    f"configured threshold ({self.confidence_threshold:.3f})."
                ),
                probabilities=dict(probabilities),
            )

        # 5. Check class separation margin
        if margin < self.min_margin_over_next_class:
            self.consecutive_hits = 0
            self._recent_positives.append(False)
            return DecisionResult(
                outcome=DecisionOutcome.LOW_MARGIN,
                state=self.current_state(),
                triggered=False,
                predicted_class=predicted_class,
                confidence=float(top_confidence),
                target_probability=target_prob,
                runner_up_margin=margin,
                consecutive_hits=self.consecutive_hits,
                required_consecutive=self.consecutive_windows_required,
                cooldown_remaining_sec=cooldown_rem,
                rms_energy=float(rms_energy),
                reason=(
                    f"Class margin ({margin:.3f}) over runner-up is below required "
                    f"minimum ({self.min_margin_over_next_class:.3f})."
                ),
                probabilities=dict(probabilities),
            )

        # Window passed acoustic & confidence checks
        self.consecutive_hits += 1
        self._recent_positives.append(True)

        # 6. Check cooldown suppression before confirming a new trigger
        if cooldown_rem > 0.0 or self.emergency_active:
            return DecisionResult(
                outcome=DecisionOutcome.COOLDOWN_SUPPRESSED,
                state=self.current_state(),
                triggered=False,
                predicted_class=predicted_class,
                confidence=float(top_confidence),
                target_probability=target_prob,
                runner_up_margin=margin,
                consecutive_hits=self.consecutive_hits,
                required_consecutive=self.consecutive_windows_required,
                cooldown_remaining_sec=cooldown_rem,
                rms_energy=float(rms_energy),
                reason=(
                    f"Duplicate activation suppressed during cooldown/active state "
                    f"({cooldown_rem:.1f}s remaining)."
                ),
                event_uid=self.active_event_uid,
                probabilities=dict(probabilities),
            )

        # 7. Check consecutive-window temporal consistency
        positive_count = sum(1 for hit in self._recent_positives if hit)
        if (
            self.consecutive_hits < self.consecutive_windows_required
            or positive_count < self.min_positive_in_history
        ):
            return DecisionResult(
                outcome=DecisionOutcome.PENDING_CONFIRMATION,
                state=self.current_state(),
                triggered=False,
                predicted_class=predicted_class,
                confidence=float(top_confidence),
                target_probability=target_prob,
                runner_up_margin=margin,
                consecutive_hits=self.consecutive_hits,
                required_consecutive=self.consecutive_windows_required,
                cooldown_remaining_sec=0.0,
                rms_energy=float(rms_energy),
                reason=(
                    f"Positive window {self.consecutive_hits}/{self.consecutive_windows_required} "
                    f"observed; awaiting consecutive temporal confirmation."
                ),
                probabilities=dict(probabilities),
            )

        # 8. Confirmed emergency trigger
        event_uid = f"hw-{uuid.uuid4().hex[:12]}"
        self.emergency_active = True
        self.active_event_uid = event_uid
        self._last_trigger_time = self._clock()
        confirmed_hits = self.consecutive_hits
        self.consecutive_hits = 0
        self._recent_positives.clear()

        return DecisionResult(
            outcome=DecisionOutcome.EMERGENCY_TRIGGERED,
            state=EmergencyState.EMERGENCY_ACTIVE,
            triggered=True,
            predicted_class=predicted_class,
            confidence=float(top_confidence),
            target_probability=target_prob,
            runner_up_margin=margin,
            consecutive_hits=confirmed_hits,
            required_consecutive=self.consecutive_windows_required,
            cooldown_remaining_sec=self.cooldown_seconds,
            rms_energy=float(rms_energy),
            reason=(
                f"Confirmed '{self.target_class}' across {confirmed_hits} consecutive "
                f"windows (confidence={target_prob:.3f}, margin={margin:.3f})."
            ),
            event_uid=event_uid,
            probabilities=dict(probabilities),
        )
