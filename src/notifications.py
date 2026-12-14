"""
Modular Remote Notification System for HelpWord.

Supports pluggable notification adapters:
- Laptop Webhook / Push Adapter (HTTP POST JSON)
- ESP32 Wi-Fi Alert Adapter (HTTP POST JSON to ESP32 endpoint)
- GSM Module SMS Adapter (AT commands over pyserial)

Design guarantees:
- Remote notifications are DISABLED by default unless explicitly enabled AND
  a trusted recipient + valid channel configuration are provided.
- Never hardcodes credentials, endpoints, or phone numbers.
- Strictly separates notification states:
  REQUESTED -> SUBMITTED -> CONFIRMED_DELIVERED (or FAILED / SIMULATED / DISABLED).
- Supports test/dry-run mode, bounded retries, and duplicate-send suppression.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import requests

from config.settings import NOTIFICATION_CONFIG, NotificationConfig
from src.database import HelpWordDatabase, utc_now_iso


class DeliveryStatus(str, Enum):
    """Explicit lifecycle states for remote alert delivery."""

    DISABLED = "DISABLED"
    SKIPPED_DUPLICATE = "SKIPPED_DUPLICATE"
    REQUESTED = "REQUESTED"
    SIMULATED_TEST = "SIMULATED_TEST"
    SUBMITTED = "SUBMITTED"
    CONFIRMED_DELIVERED = "CONFIRMED_DELIVERED"
    FAILED = "FAILED"


@dataclass
class NotificationPayload:
    """Structured alert payload passed to notification adapters."""

    event_uid: str
    timestamp: str
    predicted_class: str
    confidence: float
    recipient_name: str
    recipient_contact: str
    is_test: bool = False
    note: str = ""

    def message_text(self) -> str:
        prefix = "[TEST ALERT] " if self.is_test else "[HELPWORD ALERT] "
        return (
            f"{prefix}Keyword '{self.predicted_class}' detected "
            f"(confidence={self.confidence:.2f}) at {self.timestamp}. "
            f"Event ID: {self.event_uid}. {self.note}".strip()
        )


@dataclass
class NotificationOutcome:
    """Result returned by a single notification adapter."""

    channel: str
    recipient: str
    status: DeliveryStatus
    attempts: int
    is_test_mode: bool
    detail: str
    timestamp: str = field(default_factory=utc_now_iso)


class NotificationAdapter(ABC):
    """Base contract for remote emergency notification channels."""

    channel_name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True only when required non-empty channel settings exist."""

    @abstractmethod
    def send(self, payload: NotificationPayload, dry_run: bool = False) -> NotificationOutcome:
        """Attempt delivery or dry-run simulation and return explicit status."""


class LaptopWebhookAdapter(NotificationAdapter):
    """Sends JSON alert notifications over HTTPS/HTTP from the laptop."""

    channel_name = "laptop_webhook"

    def __init__(
        self,
        webhook_url: str = "",
        auth_token: str = "",
        timeout_sec: float = 5.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self.auth_token = auth_token.strip()
        self.timeout_sec = timeout_sec
        self._session = session or requests.Session()

    def is_configured(self) -> bool:
        return bool(self.webhook_url and self.webhook_url.startswith(("http://", "https://")))

    def send(self, payload: NotificationPayload, dry_run: bool = False) -> NotificationOutcome:
        recipient = payload.recipient_contact or self.webhook_url or "unconfigured"
        if not self.is_configured():
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.DISABLED,
                attempts=0,
                is_test_mode=dry_run or payload.is_test,
                detail="Webhook URL not configured.",
            )

        if dry_run or payload.is_test:
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.SIMULATED_TEST,
                attempts=1,
                is_test_mode=True,
                detail=f"Dry-run simulation: would POST alert to configured webhook.",
            )

        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"

        body = {
            "event_uid": payload.event_uid,
            "timestamp": payload.timestamp,
            "keyword": payload.predicted_class,
            "confidence": round(payload.confidence, 4),
            "recipient_name": payload.recipient_name,
            "message": payload.message_text(),
            "is_test": payload.is_test,
        }

        response = self._session.post(
            self.webhook_url, json=body, headers=headers, timeout=self.timeout_sec
        )
        if 200 <= response.status_code < 300:
            # HTTP 2xx confirms submission to endpoint; only mark CONFIRMED_DELIVERED
            # if endpoint explicitly returns delivery confirmation metadata.
            delivered = False
            try:
                data = response.json()
                if isinstance(data, dict) and data.get("delivered") is True:
                    delivered = True
            except ValueError:
                pass
            status = (
                DeliveryStatus.CONFIRMED_DELIVERED
                if delivered
                else DeliveryStatus.SUBMITTED
            )
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=status,
                attempts=1,
                is_test_mode=False,
                detail=f"HTTP {response.status_code} accepted by webhook endpoint.",
            )

        return NotificationOutcome(
            channel=self.channel_name,
            recipient=recipient,
            status=DeliveryStatus.FAILED,
            attempts=1,
            is_test_mode=False,
            detail=f"Webhook returned HTTP {response.status_code}.",
        )


class ESP32WiFiAdapter(NotificationAdapter):
    """Forwards emergency alert payloads to an ESP32 node over local Wi-Fi HTTP."""

    channel_name = "esp32_wifi"

    def __init__(
        self,
        endpoint_url: str = "",
        api_key: str = "",
        timeout_sec: float = 4.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.endpoint_url = endpoint_url.strip()
        self.api_key = api_key.strip()
        self.timeout_sec = timeout_sec
        self._session = session or requests.Session()

    def is_configured(self) -> bool:
        return bool(self.endpoint_url and self.endpoint_url.startswith(("http://", "https://")))

    def send(self, payload: NotificationPayload, dry_run: bool = False) -> NotificationOutcome:
        recipient = self.endpoint_url or "unconfigured"
        if not self.is_configured():
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.DISABLED,
                attempts=0,
                is_test_mode=dry_run or payload.is_test,
                detail="ESP32 Wi-Fi endpoint not configured.",
            )

        if dry_run or payload.is_test:
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.SIMULATED_TEST,
                attempts=1,
                is_test_mode=True,
                detail="Dry-run simulation: would send JSON alert to ESP32 Wi-Fi endpoint.",
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        body = {
            "event_uid": payload.event_uid,
            "timestamp": payload.timestamp,
            "predicted_class": payload.predicted_class,
            "confidence": round(payload.confidence, 4),
            "alert": True,
        }
        response = self._session.post(
            self.endpoint_url, json=body, headers=headers, timeout=self.timeout_sec
        )
        if 200 <= response.status_code < 300:
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.SUBMITTED,
                attempts=1,
                is_test_mode=False,
                detail=f"ESP32 Wi-Fi node acknowledged HTTP {response.status_code}.",
            )
        return NotificationOutcome(
            channel=self.channel_name,
            recipient=recipient,
            status=DeliveryStatus.FAILED,
            attempts=1,
            is_test_mode=False,
            detail=f"ESP32 Wi-Fi node returned HTTP {response.status_code}.",
        )


class GSMSMSAdapter(NotificationAdapter):
    """Sends SMS via a connected SIM800L/SIM7600-compatible GSM serial modem."""

    channel_name = "gsm_sms"

    def __init__(
        self,
        serial_port: str = "",
        baud_rate: int = 115200,
        recipient_number: str = "",
    ) -> None:
        self.serial_port = serial_port.strip()
        self.baud_rate = int(baud_rate)
        self.recipient_number = recipient_number.strip()

    def is_configured(self) -> bool:
        return bool(self.serial_port and self.recipient_number)

    def send(self, payload: NotificationPayload, dry_run: bool = False) -> NotificationOutcome:
        recipient = self.recipient_number or payload.recipient_contact or "unconfigured"
        if not self.is_configured():
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.DISABLED,
                attempts=0,
                is_test_mode=dry_run or payload.is_test,
                detail="GSM serial port or recipient number not configured.",
            )

        if dry_run or payload.is_test:
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.SIMULATED_TEST,
                attempts=1,
                is_test_mode=True,
                detail=(
                    f"Dry-run simulation: would send AT+CMGS SMS on {self.serial_port} "
                    f"at {self.baud_rate} baud."
                ),
            )

        try:
            import serial  # type: ignore
        except ImportError as exc:
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.FAILED,
                attempts=1,
                is_test_mode=False,
                detail=f"pyserial unavailable: {exc}",
            )

        with serial.Serial(self.serial_port, self.baud_rate, timeout=3.0) as modem:
            modem.write(b"AT+CMGF=1\r")
            time.sleep(0.3)
            modem.write(f'AT+CMGS="{self.recipient_number}"\r'.encode("ascii"))
            time.sleep(0.3)
            modem.write(payload.message_text()[:155].encode("ascii", errors="ignore") + b"\x1a")
            time.sleep(1.5)
            reply = modem.read_all().decode("ascii", errors="ignore")

        if "+CMGS:" in reply or "OK" in reply:
            return NotificationOutcome(
                channel=self.channel_name,
                recipient=recipient,
                status=DeliveryStatus.SUBMITTED,
                attempts=1,
                is_test_mode=False,
                detail="GSM modem accepted SMS for transmission (network delivery unconfirmed).",
            )
        return NotificationOutcome(
            channel=self.channel_name,
            recipient=recipient,
            status=DeliveryStatus.FAILED,
            attempts=1,
            is_test_mode=False,
            detail=f"GSM modem did not confirm SMS submission: {reply.strip()[:120]}",
        )


class NotificationManager:
    """Coordinates adapters, duplicate protection, retries, and DB audit logging."""

    def __init__(
        self,
        db: Optional[HelpWordDatabase] = None,
        config: NotificationConfig = NOTIFICATION_CONFIG,
        adapters: Optional[List[NotificationAdapter]] = None,
    ) -> None:
        self.db = db
        self.enabled: bool = config.enabled
        self.dry_run: bool = config.dry_run
        self.trusted_recipient_name: str = config.trusted_recipient_name
        self.trusted_recipient_contact: str = config.trusted_recipient_contact
        self.max_retries: int = max(0, int(config.max_retries))
        self.retry_delay_sec: float = float(config.retry_delay_sec)
        self.duplicate_window_sec: float = float(config.duplicate_window_sec)
        self._last_sent_monotonic: Optional[float] = None
        self._sent_event_uids: set[str] = set()

        if adapters is not None:
            self.adapters = adapters
        else:
            self.adapters = [
                LaptopWebhookAdapter(
                    webhook_url=config.webhook_url,
                    auth_token=config.webhook_auth_token,
                ),
                ESP32WiFiAdapter(
                    endpoint_url=config.esp32_wifi_endpoint,
                    api_key=config.esp32_api_key,
                ),
                GSMSMSAdapter(
                    serial_port=config.gsm_serial_port,
                    baud_rate=config.gsm_baud_rate,
                    recipient_number=config.gsm_recipient_number,
                ),
            ]

    def update_settings(
        self,
        enabled: Optional[bool] = None,
        dry_run: Optional[bool] = None,
        trusted_recipient_name: Optional[str] = None,
        trusted_recipient_contact: Optional[str] = None,
        webhook_url: Optional[str] = None,
        esp32_wifi_endpoint: Optional[str] = None,
    ) -> None:
        """Update runtime notification preferences safely."""
        if enabled is not None:
            self.enabled = bool(enabled)
        if dry_run is not None:
            self.dry_run = bool(dry_run)
        if trusted_recipient_name is not None:
            self.trusted_recipient_name = trusted_recipient_name.strip()
        if trusted_recipient_contact is not None:
            self.trusted_recipient_contact = trusted_recipient_contact.strip()
        for adapter in self.adapters:
            if webhook_url is not None and isinstance(adapter, LaptopWebhookAdapter):
                adapter.webhook_url = webhook_url.strip()
            if esp32_wifi_endpoint is not None and isinstance(adapter, ESP32WiFiAdapter):
                adapter.endpoint_url = esp32_wifi_endpoint.strip()

    def has_valid_recipient(self) -> bool:
        return bool(self.trusted_recipient_name and self.trusted_recipient_contact)

    def configured_channels(self) -> List[str]:
        return [a.channel_name for a in self.adapters if a.is_configured()]

    def dispatch(
        self,
        event_uid: str,
        predicted_class: str,
        confidence: float,
        is_test: bool = False,
        note: str = "",
    ) -> List[NotificationOutcome]:
        """Dispatch notifications across configured adapters with safety checks."""
        now_mono = time.monotonic()
        recipient_display = (
            self.trusted_recipient_contact or self.trusted_recipient_name or "unconfigured"
        )

        # Duplicate event guard
        if event_uid in self._sent_event_uids:
            outcome = NotificationOutcome(
                channel="manager",
                recipient=recipient_display,
                status=DeliveryStatus.SKIPPED_DUPLICATE,
                attempts=0,
                is_test_mode=is_test or self.dry_run,
                detail=f"Duplicate notification suppressed for event {event_uid}.",
            )
            self._record(event_uid, outcome)
            return [outcome]

        if (
            not is_test
            and self._last_sent_monotonic is not None
            and (now_mono - self._last_sent_monotonic) < self.duplicate_window_sec
        ):
            outcome = NotificationOutcome(
                channel="manager",
                recipient=recipient_display,
                status=DeliveryStatus.SKIPPED_DUPLICATE,
                attempts=0,
                is_test_mode=self.dry_run,
                detail="Duplicate notification suppressed within cooldown window.",
            )
            self._record(event_uid, outcome)
            return [outcome]

        # Disabled unless explicitly enabled and trusted recipient provided
        if not self.enabled and not is_test:
            outcome = NotificationOutcome(
                channel="manager",
                recipient=recipient_display,
                status=DeliveryStatus.DISABLED,
                attempts=0,
                is_test_mode=False,
                detail="Remote notifications are disabled by default configuration.",
            )
            self._record(event_uid, outcome)
            return [outcome]

        if not self.has_valid_recipient() and not is_test:
            outcome = NotificationOutcome(
                channel="manager",
                recipient="unconfigured",
                status=DeliveryStatus.DISABLED,
                attempts=0,
                is_test_mode=False,
                detail="No trusted recipient configured; remote notification withheld.",
            )
            self._record(event_uid, outcome)
            return [outcome]

        payload = NotificationPayload(
            event_uid=event_uid,
            timestamp=utc_now_iso(),
            predicted_class=predicted_class,
            confidence=confidence,
            recipient_name=self.trusted_recipient_name or "Test Recipient",
            recipient_contact=self.trusted_recipient_contact or "test-simulation",
            is_test=is_test,
            note=note,
        )

        outcomes: List[NotificationOutcome] = []
        active_adapters = [a for a in self.adapters if a.is_configured()]

        if not active_adapters:
            if is_test or self.dry_run:
                outcome = NotificationOutcome(
                    channel="test_simulator",
                    recipient=payload.recipient_contact,
                    status=DeliveryStatus.SIMULATED_TEST,
                    attempts=1,
                    is_test_mode=True,
                    detail="Test notification simulated (no external transport configured).",
                )
            else:
                outcome = NotificationOutcome(
                    channel="manager",
                    recipient=payload.recipient_contact,
                    status=DeliveryStatus.DISABLED,
                    attempts=0,
                    is_test_mode=False,
                    detail="No remote notification adapter is configured.",
                )
            self._record(event_uid, outcome)
            outcomes.append(outcome)
            return outcomes

        for adapter in active_adapters:
            outcome = self._send_with_retries(adapter, payload, dry_run=(self.dry_run or is_test))
            self._record(event_uid, outcome)
            outcomes.append(outcome)

        self._sent_event_uids.add(event_uid)
        if not is_test:
            self._last_sent_monotonic = now_mono
        return outcomes

    def _send_with_retries(
        self,
        adapter: NotificationAdapter,
        payload: NotificationPayload,
        dry_run: bool,
    ) -> NotificationOutcome:
        last_error = ""
        total_attempts = 1 if dry_run else (1 + self.max_retries)
        for attempt in range(1, total_attempts + 1):
            try:
                outcome = adapter.send(payload, dry_run=dry_run)
                outcome.attempts = attempt
                if outcome.status != DeliveryStatus.FAILED:
                    return outcome
                last_error = outcome.detail
            except Exception as exc:
                last_error = str(exc)

            if attempt < total_attempts and self.retry_delay_sec > 0:
                time.sleep(self.retry_delay_sec)

        return NotificationOutcome(
            channel=adapter.channel_name,
            recipient=payload.recipient_contact,
            status=DeliveryStatus.FAILED,
            attempts=total_attempts,
            is_test_mode=dry_run,
            detail=f"Failed after {total_attempts} attempt(s): {last_error}",
        )

    def _record(self, event_uid: str, outcome: NotificationOutcome) -> None:
        if self.db is None:
            return
        try:
            self.db.log_notification(
                event_uid=event_uid,
                channel=outcome.channel,
                recipient=outcome.recipient,
                status=outcome.status.value,
                attempts=outcome.attempts,
                is_test_mode=outcome.is_test_mode,
                detail=outcome.detail,
                timestamp=outcome.timestamp,
            )
        except Exception:
            # Never crash emergency handling if audit persistence fails
            pass

    @staticmethod
    def summarize_status(outcomes: List[NotificationOutcome]) -> str:
        """Aggregate adapter outcomes into a single clear status label."""
        if not outcomes:
            return DeliveryStatus.DISABLED.value
        statuses = {o.status for o in outcomes}
        for priority in (
            DeliveryStatus.CONFIRMED_DELIVERED,
            DeliveryStatus.SUBMITTED,
            DeliveryStatus.SIMULATED_TEST,
            DeliveryStatus.FAILED,
            DeliveryStatus.SKIPPED_DUPLICATE,
            DeliveryStatus.DISABLED,
        ):
            if priority in statuses:
                return priority.value
        return outcomes[0].status.value
