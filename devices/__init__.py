"""Cross-platform device adapters and compatibility matrix for HelpWord 2.0."""

from devices.compatibility import DeviceCapability, get_device_compatibility_matrix
from devices.esp32.adapter import ESP32HardwareAdapter
from devices.laptop.adapter import LaptopAudioAdapter
from devices.mobile.adapter import MobileBrowserAudioAdapter

__all__ = [
    "DeviceCapability",
    "ESP32HardwareAdapter",
    "LaptopAudioAdapter",
    "MobileBrowserAudioAdapter",
    "get_device_compatibility_matrix",
]
