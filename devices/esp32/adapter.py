"""
ESP32 Edge Deployment Adapter & Resource Inspector for HelpWord 2.0.

Distinguishes clearly between:
- Verified host-side artifacts (INT8 TFLite conversion, TFLM operator check,
  C byte-array header, Arduino firmware source, and UART bridge code)
- Pending on-device hardware execution (requires physical ESP32 + I2S mic + flashing)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from config.settings import PATHS
from hardware.serial_bridge import ESP32SerialBridge, list_serial_ports


class ESP32HardwareAdapter:
    """Inspects ESP32 readiness, model footprint, and serial connectivity."""

    device_id: str = "esp32"
    target_boards: Dict[str, Dict[str, Any]] = {
        "ESP32-WROOM-32": {"sram_kb": 520, "psram_kb": 0, "flash_mb": 4},
        "ESP32-S3-DevKitC": {"sram_kb": 512, "psram_kb": 8192, "flash_mb": 8},
    }

    def __init__(self) -> None:
        self.firmware_path: Path = PATHS.hardware_dir / "esp32_inference" / "helpword_esp32.ino"
        self.header_path: Path = PATHS.hardware_dir / "esp32_inference" / "helpword_model_data.h"
        self.tflite_report_path: Path = PATHS.test_results_dir / "tflite_conversion_report.json"

    def get_readiness_status(self) -> Dict[str, Any]:
        ports = list_serial_ports()
        report: Dict[str, Any] = {}
        if self.tflite_report_path.exists():
            report = json.loads(self.tflite_report_path.read_text(encoding="utf-8"))

        int8_info = report.get("int8_inspection", {})
        return {
            "firmware_exists": self.firmware_path.exists(),
            "c_header_exists": self.header_path.exists(),
            "int8_tflite_exists": PATHS.tflite_int8_path.exists(),
            "int8_size_kb": int8_info.get("size_kb"),
            "conservative_tensor_kb": int8_info.get("conservative_total_tensor_kb"),
            "tflm_compatible": int8_info.get("tflm_compatible"),
            "unsupported_ops": int8_info.get("unsupported_tflm_ops", []),
            "attached_serial_ports": [p.device for p in ports],
            "on_device_verified": False,
            "status_label": (
                "UNVERIFIED_DEVICE_ATTACHED (Flash and hardware tests required)"
                if ports
                else "PENDING_HARDWARE_VALIDATION (No physical ESP32 verified)"
            ),
        }

    def available_ports(self) -> List[Any]:
        return list_serial_ports()

    def create_serial_bridge(self, port: str) -> ESP32SerialBridge:
        return ESP32SerialBridge(port=port)
