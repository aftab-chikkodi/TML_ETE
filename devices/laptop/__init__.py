"""Laptop audio acquisition and local execution adapter for HelpWord 2.0."""

import sys

from src.audio_capture import AudioDeviceInfo, AudioStreamCapture, list_input_devices, record_clip
from src.audio_capture import get_default_input_device_index

__all__ = [
    "AudioDeviceInfo",
    "AudioStreamCapture",
    "LaptopAudioAdapter",
    "list_input_devices",
    "record_clip",
]


class LaptopAudioAdapter:
    """Manages local laptop microphone discovery, synchronous capture, and streaming."""

    device_id: str = "laptop"

    def available_microphones(self):
        return list_input_devices()

    def recommended_microphones(self):
        """Return a short list of practical Windows microphone choices."""
        devices = self.available_microphones()
        if sys.platform == "win32":
            mme_devices = [
                device
                for device in devices
                if device.hostapi_name == "MME"
                and "microsoft sound mapper" not in device.name.lower()
            ]
            if mme_devices:
                return mme_devices
        return devices

    def default_microphone_index(self, devices=None):
        """Return the system default when shown, otherwise the first listed input."""
        choices = devices if devices is not None else self.recommended_microphones()
        default_index = get_default_input_device_index()
        if default_index is not None and any(device.index == default_index for device in choices):
            return default_index
        return choices[0].index if choices else None

    def preferred_microphone_index(self, devices=None):
        """Prefer a connected headset mic; otherwise use the system default."""
        choices = devices if devices is not None else self.recommended_microphones()
        if sys.platform == "win32":
            headset = next(
                (device for device in choices if "headset" in device.name.lower()),
                None,
            )
            if headset is not None:
                return headset.index
        return self.default_microphone_index(choices)

    def record_sample(self, output_path, duration_sec: float = 1.0, device_index=None):
        return record_clip(
            duration_sec=duration_sec,
            device_index=device_index,
            output_path=output_path,
        )

    def start_monitoring(self, pipeline, device_index=None) -> None:
        pipeline.start_live_monitoring(device_index=device_index)

    def stop_monitoring(self, pipeline) -> None:
        pipeline.stop_monitoring()
