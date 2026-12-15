"""Unit tests for the HelpWord Explainable Temporal Decision Engine."""

from src.decision_engine import DecisionOutcome, EmergencyDecisionEngine, EmergencyState


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_engine(clock: FakeClock) -> EmergencyDecisionEngine:
    eng = EmergencyDecisionEngine(
        confidence_threshold=0.75,
        consecutive_windows_required=2,
        cooldown_seconds=10.0,
        min_margin_over_next_class=0.15,
        min_audio_rms=0.005,
        clock=clock,
    )
    eng.set_monitoring(True)
    return eng


def test_monitoring_disabled_suppresses_trigger():
    clock = FakeClock()
    eng = EmergencyDecisionEngine(clock=clock)
    eng.set_monitoring(False)
    res = eng.evaluate({"BACHAAO": 0.99, "BACKGROUND": 0.005, "NOISE": 0.005}, rms_energy=0.1)
    assert not res.triggered
    assert res.outcome == DecisionOutcome.MONITORING_DISABLED
    assert res.state == EmergencyState.IDLE


def test_default_requires_four_consecutive_qualifying_windows():
    eng = EmergencyDecisionEngine(cooldown_seconds=0.0)
    eng.set_monitoring(True)
    scores = {"BACHAAO": 0.90, "BACKGROUND": 0.06, "NOISE": 0.04}

    for _ in range(3):
        result = eng.evaluate(scores, rms_energy=0.05)
        assert not result.triggered
        assert result.outcome == DecisionOutcome.PENDING_CONFIRMATION

    result = eng.evaluate(scores, rms_energy=0.05)
    assert result.triggered
    assert result.outcome == DecisionOutcome.EMERGENCY_TRIGGERED
    assert result.required_consecutive == 4


def test_silence_suppression():
    clock = FakeClock()
    eng = _make_engine(clock)
    res = eng.evaluate({"BACHAAO": 0.95, "BACKGROUND": 0.03, "NOISE": 0.02}, rms_energy=0.0005)
    assert not res.triggered
    assert res.outcome == DecisionOutcome.SILENCE_SUPPRESSED


def test_high_confidence_requires_consecutive_windows():
    clock = FakeClock()
    eng = _make_engine(clock)

    res1 = eng.evaluate({"BACHAAO": 0.90, "BACKGROUND": 0.06, "NOISE": 0.04}, rms_energy=0.05)
    assert not res1.triggered
    assert res1.outcome == DecisionOutcome.PENDING_CONFIRMATION
    assert res1.consecutive_hits == 1
    assert res1.state == EmergencyState.CONFIRMING

    res2 = eng.evaluate({"BACHAAO": 0.88, "BACKGROUND": 0.07, "NOISE": 0.05}, rms_energy=0.05)
    assert res2.triggered
    assert res2.outcome == DecisionOutcome.EMERGENCY_TRIGGERED
    assert res2.state == EmergencyState.EMERGENCY_ACTIVE
    assert res2.event_uid is not None


def test_low_confidence_and_low_margin_rejected():
    clock = FakeClock()
    eng = _make_engine(clock)

    low_conf = eng.evaluate({"BACHAAO": 0.65, "BACKGROUND": 0.25, "NOISE": 0.10}, rms_energy=0.05)
    assert not low_conf.triggered
    assert low_conf.outcome == DecisionOutcome.LOW_CONFIDENCE

    # Confidence >= 0.75? Try threshold 0.55 to test margin guard explicitly
    eng.update_parameters(confidence_threshold=0.55)
    low_margin = eng.evaluate({"BACHAAO": 0.56, "BACKGROUND": 0.43, "NOISE": 0.01}, rms_energy=0.05)
    assert not low_margin.triggered
    assert low_margin.outcome == DecisionOutcome.LOW_MARGIN


def test_background_and_noise_predictions_reset_streak():
    clock = FakeClock()
    eng = _make_engine(clock)

    r1 = eng.evaluate({"BACHAAO": 0.92, "BACKGROUND": 0.05, "NOISE": 0.03}, rms_energy=0.05)
    assert r1.consecutive_hits == 1

    r_bg = eng.evaluate({"BACHAAO": 0.10, "BACKGROUND": 0.85, "NOISE": 0.05}, rms_energy=0.05)
    assert not r_bg.triggered
    assert r_bg.outcome == DecisionOutcome.NON_TARGET_CLASS
    assert r_bg.consecutive_hits == 0

    r_noise = eng.evaluate({"BACHAAO": 0.05, "BACKGROUND": 0.10, "NOISE": 0.85}, rms_energy=0.05)
    assert not r_noise.triggered
    assert r_noise.outcome == DecisionOutcome.NON_TARGET_CLASS

    # Next single positive must still be PENDING (inconsistent streak did not trigger)
    r2 = eng.evaluate({"BACHAAO": 0.91, "BACKGROUND": 0.06, "NOISE": 0.03}, rms_energy=0.05)
    assert not r2.triggered
    assert r2.outcome == DecisionOutcome.PENDING_CONFIRMATION


def test_cooldown_and_manual_reset():
    clock = FakeClock()
    eng = _make_engine(clock)

    eng.evaluate({"BACHAAO": 0.90, "BACKGROUND": 0.06, "NOISE": 0.04}, rms_energy=0.05)
    trig = eng.evaluate({"BACHAAO": 0.92, "BACKGROUND": 0.05, "NOISE": 0.03}, rms_energy=0.05)
    assert trig.triggered

    # Repeated high-confidence predictions during active/cooldown are suppressed
    rep = eng.evaluate({"BACHAAO": 0.95, "BACKGROUND": 0.03, "NOISE": 0.02}, rms_energy=0.05)
    assert not rep.triggered
    assert rep.outcome == DecisionOutcome.COOLDOWN_SUPPRESSED

    # Manual reset clears active emergency and cooldown immediately
    eng.manual_reset()
    assert not eng.emergency_active
    assert eng.cooldown_remaining() == 0.0
    assert eng.current_state() == EmergencyState.MONITORING

    # Can trigger again after manual reset + 2 consecutive windows
    p1 = eng.evaluate({"BACHAAO": 0.91, "BACKGROUND": 0.05, "NOISE": 0.04}, rms_energy=0.05)
    p2 = eng.evaluate({"BACHAAO": 0.93, "BACKGROUND": 0.04, "NOISE": 0.03}, rms_energy=0.05)
    assert not p1.triggered and p2.triggered
