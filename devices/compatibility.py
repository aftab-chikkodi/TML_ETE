"""Live Device Compatibility Matrix for HelpWord 2.0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from devices.esp32.adapter import ESP32HardwareAdapter
from devices.laptop.adapter import LaptopAudioAdapter


@dataclass(frozen=True)
class DeviceCapability:
    platform: str
    mic_capture: str
    inference_location: str
    local_alarm: str
    offline_capable: str
    current_status: str
    notes: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "Platform": self.platform,
            "Mic Input": self.mic_capture,
            "Model Inference": self.inference_location,
            "Local Alarm": self.local_alarm,
            "Offline Support": self.offline_capable,
            "Verification Status": self.current_status,
            "Notes": self.notes,
        }


def get_device_compatibility_matrix() -> List[DeviceCapability]:
    """Build live compatibility matrix inspecting host mic and ESP32 readiness."""
    mics = LaptopAudioAdapter().available_microphones()
    esp_status = ESP32HardwareAdapter().get_readiness_status()

    laptop_status = (
        f"VERIFIED LOCAL ({len(mics)} mic device(s))"
        if mics
        else "VERIFIED WAV SIMULATION (No OS mic detected)"
    )
    int8_kb = esp_status.get("int8_size_kb")
    esp_note = (
        f"INT8 TFLite {int8_kb} KB & TFLM ops verified on PC; requires physical board + I2S mic flash."
        if int8_kb is not None
        else "Run TFLite export to generate INT8 model & C header."
    )

    return [
        DeviceCapability(
            platform="Laptop (Windows/Linux/macOS)",
            mic_capture="Local sounddevice InputStream (16 kHz mono)",
            inference_location="Local Python (Keras / TFLite)",
            local_alarm="Offline dual-tone speaker siren",
            offline_capable="Yes (100% offline detection, alarm & SQLite)",
            current_status=laptop_status,
            notes="Primary verified runtime for live monitoring, training, and WAV demos.",
        ),
        DeviceCapability(
            platform="Mobile Browser (Responsive Web)",
            mic_capture="Browser st.audio_input / WAV upload (user permission)",
            inference_location="HelpWord Host Server (Python CNN)",
            local_alarm="Host speaker + Mobile UI alert banner",
            offline_capable="LAN offline (needs local Wi-Fi/hotspot to host server)",
            current_status="RESPONSIVE WEB READY (Host-Inferred)",
            notes="Not a native Android/iOS binary; browser captures audio, host runs inference.",
        ),
        DeviceCapability(
            platform="ESP32 / ESP32-S3 (Edge MCU)",
            mic_capture="I2S MEMS mic (INMP441) scaffold",
            inference_location="On-device TFLite Micro (INT8)",
            local_alarm="GPIO Buzzer / LED scaffold",
            offline_capable="Designed for 100% standalone offline",
            current_status=esp_status["status_label"],
            notes=esp_note,
        ),
    ]
