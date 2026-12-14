"""Unit tests for the HelpWord modular notification system."""

from pathlib import Path

from config.settings import NotificationConfig
from src.database import HelpWordDatabase
from src.notifications import (
    DeliveryStatus,
    ESP32WiFiAdapter,
    GSMSMSAdapter,
    LaptopWebhookAdapter,
    NotificationAdapter,
    NotificationManager,
    NotificationOutcome,
    NotificationPayload,
)


class _DummyResponse:
    def __init__(self, status_code: int, json_body=None) -> None:
        self.status_code = status_code
        self._json = json_body

    def json(self):
        if self._json is None:
            raise ValueError("No JSON")
        return self._json


class _DummySession:
    def __init__(self, status_code: int, json_body=None) -> None:
        self.status_code = status_code
        self.json_body = json_body
        self.calls = 0

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls += 1
        return _DummyResponse(self.status_code, self.json_body)


class _FlakyAdapter(NotificationAdapter):
    channel_name = "flaky"

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    def send(self, payload: NotificationPayload, dry_run: bool = False) -> NotificationOutcome:
        self.calls += 1
        if self.calls <= self.fail_times:
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=payload.recipient_contact,
                status=DeliveryStatus.FAILED,
                attempts=1,
                is_test_mode=dry_run,
                detail="Simulated transient error",
            )
        return NotificationOutcome(
            channel=self.channel_name,
            recipient=payload.recipient_contact,
            status=DeliveryStatus.SUBMITTED,
            attempts=1,
            is_test_mode=dry_run,
            detail="Accepted on retry",
        )


def test_disabled_by_default(tmp_path: Path):
    db = HelpWordDatabase(db_path=tmp_path / "notif.db")
    mgr = NotificationManager(db=db, config=NotificationConfig(enabled=False))
    outcomes = mgr.dispatch("ev-1", "BACHAAO", 0.90, is_test=False)
    assert len(outcomes) == 1
    assert outcomes[0].status == DeliveryStatus.DISABLED


def test_missing_recipient_blocks_live_alert(tmp_path: Path):
    db = HelpWordDatabase(db_path=tmp_path / "notif2.db")
    cfg = NotificationConfig(enabled=True, dry_run=False, trusted_recipient_name="", trusted_recipient_contact="")
    mgr = NotificationManager(db=db, config=cfg)
    outcomes = mgr.dispatch("ev-2", "BACHAAO", 0.91, is_test=False)
    assert outcomes[0].status == DeliveryStatus.DISABLED


def test_test_mode_simulation_and_duplicate_protection(tmp_path: Path):
    db = HelpWordDatabase(db_path=tmp_path / "notif3.db")
    cfg = NotificationConfig(enabled=False, dry_run=True)
    mgr = NotificationManager(
        db=db,
        config=cfg,
        adapters=[LaptopWebhookAdapter(webhook_url="https://example.invalid/hook")],
    )
    first = mgr.dispatch("ev-3", "BACHAAO", 0.92, is_test=True)
    assert first[0].status == DeliveryStatus.SIMULATED_TEST

    dup = mgr.dispatch("ev-3", "BACHAAO", 0.92, is_test=True)
    assert dup[0].status == DeliveryStatus.SKIPPED_DUPLICATE


def test_submitted_vs_confirmed_delivered_and_retries(tmp_path: Path):
    db = HelpWordDatabase(db_path=tmp_path / "notif4.db")
    cfg = NotificationConfig(
        enabled=True,
        dry_run=False,
        trusted_recipient_name="Guardian",
        trusted_recipient_contact="guardian@local.test",
        max_retries=2,
        retry_delay_sec=0.0,
    )

    session_sub = _DummySession(202, {"accepted": True})
    adapter_sub = LaptopWebhookAdapter(
        webhook_url="https://example.invalid/alert", session=session_sub
    )
    mgr1 = NotificationManager(db=db, config=cfg, adapters=[adapter_sub])
    out_sub = mgr1.dispatch("ev-4", "BACHAAO", 0.95, is_test=False)
    assert out_sub[0].status == DeliveryStatus.SUBMITTED

    session_conf = _DummySession(200, {"delivered": True})
    adapter_conf = LaptopWebhookAdapter(
        webhook_url="https://example.invalid/alert", session=session_conf
    )
    mgr2 = NotificationManager(db=db, config=cfg, adapters=[adapter_conf])
    out_conf = mgr2.dispatch("ev-5", "BACHAAO", 0.95, is_test=False)
    assert out_conf[0].status == DeliveryStatus.CONFIRMED_DELIVERED

    flaky = _FlakyAdapter(fail_times=1)
    mgr3 = NotificationManager(db=db, config=cfg, adapters=[flaky])
    out_retry = mgr3.dispatch("ev-6", "BACHAAO", 0.95, is_test=False)
    assert out_retry[0].status == DeliveryStatus.SUBMITTED
    assert out_retry[0].attempts == 2

    # Unconfigured ESP32 & GSM report DISABLED cleanly
    assert not ESP32WiFiAdapter().is_configured()
    assert not GSMSMSAdapter().is_configured()
