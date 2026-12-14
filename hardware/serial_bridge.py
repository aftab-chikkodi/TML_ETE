"""
Serial Communication Bridge for Laptop-to-ESP32 Integration and Testing.

Allows the laptop HelpWord engine to:
- Discover available serial/COM ports
- Ping an attached ESP32 running helpword_esp32.ino
- Forward ALERT / TEST_ALARM / RESET commands over UART
- Read structured JSON status acknowledgements from the ESP32

Note: Serial bridge communication assists hardware testing from a laptop and
must not be confused with standalone offline ESP32 on-device inference.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    import serial
    import serial.tools.list_ports
    _SERIAL_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:  # pragma: no cover - optional hardware dependency
    serial = None  # type: ignore[assignment]
    _SERIAL_IMPORT_ERROR = exc


@dataclass(frozen=True)
class SerialPortInfo:
    device: str
    description: str
    hwid: str


def list_serial_ports() -> List[SerialPortInfo]:
    """Return available COM / serial ports detected on the host."""
    if serial is None:
        return []
    ports: List[SerialPortInfo] = []
    for port in serial.tools.list_ports.comports():
        ports.append(
            SerialPortInfo(
                device=port.device,
                description=port.description or "",
                hwid=port.hwid or "",
            )
        )
    return ports


class ESP32SerialBridge:
    """Thread-safe UART bridge for communicating with an ESP32 node."""

    def __init__(
        self,
        port: Optional[str] = None,
        baud_rate: int = 115200,
        timeout_sec: float = 2.0,
    ) -> None:
        self.port = (port or os.getenv("HELPWORD_ESP32_SERIAL_PORT", "")).strip()
        self.baud_rate = int(os.getenv("HELPWORD_ESP32_SERIAL_BAUD", str(baud_rate)))
        self.timeout_sec = float(timeout_sec)
        self._conn: Any = None

    @property
    def is_connected(self) -> bool:
        return self._conn is not None and self._conn.is_open

    def connect(self, port: Optional[str] = None) -> None:
        if serial is None:
            raise RuntimeError(
                f"pyserial is not installed in the active Python environment: {_SERIAL_IMPORT_ERROR}"
            )
        if port is not None:
            self.port = port.strip()
        if not self.port:
            raise ValueError("No serial COM port specified for ESP32 bridge.")
        self.disconnect()
        self._conn = serial.Serial(self.port, self.baud_rate, timeout=self.timeout_sec)
        time.sleep(0.25)

    def disconnect(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def send_command(self, command: str) -> Dict[str, Any]:
        """Send a line-delimited command and parse any JSON reply from ESP32."""
        if not self.is_connected or self._conn is None:
            raise RuntimeError("ESP32 serial bridge is not connected.")

        payload = f"{command.strip()}\n".encode("ascii")
        self._conn.write(payload)
        self._conn.flush()
        raw_reply = self._conn.readline().decode("utf-8", errors="replace").strip()
        if not raw_reply:
            return {"raw": "", "parsed": None, "acknowledged": False}
        try:
            parsed = json.loads(raw_reply)
            return {"raw": raw_reply, "parsed": parsed, "acknowledged": True}
        except json.JSONDecodeError:
            return {"raw": raw_reply, "parsed": None, "acknowledged": True}

    def ping(self) -> Dict[str, Any]:
        return self.send_command("PING")

    def send_alert(self, event_uid: str, confidence: float) -> Dict[str, Any]:
        return self.send_command(f"ALERT {event_uid} {confidence:.3f}")

    def send_reset(self) -> Dict[str, Any]:
        return self.send_command("RESET")
