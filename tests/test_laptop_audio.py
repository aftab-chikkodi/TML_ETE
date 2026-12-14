from devices import laptop
from devices.laptop import AudioDeviceInfo, LaptopAudioAdapter


def test_windows_microphone_choices_hide_alias_and_duplicate_backends(monkeypatch):
    adapter = LaptopAudioAdapter()
    devices = [
        AudioDeviceInfo(0, "Microsoft Sound Mapper - Input", 2, 44100.0, "MME"),
        AudioDeviceInfo(1, "Microphone Array", 2, 44100.0, "MME"),
        AudioDeviceInfo(2, "Headset (realme Buds T110)", 1, 16000.0, "MME"),
        AudioDeviceInfo(14, "Headset (realme Buds T110)", 1, 16000.0, "Windows WASAPI"),
    ]
    monkeypatch.setattr(laptop.sys, "platform", "win32")
    monkeypatch.setattr(adapter, "available_microphones", lambda: devices)
    monkeypatch.setattr(laptop, "get_default_input_device_index", lambda: 1)

    choices = adapter.recommended_microphones()

    assert [device.index for device in choices] == [1, 2]
    assert adapter.default_microphone_index(choices) == 1
    assert adapter.preferred_microphone_index(choices) == 2


def test_default_microphone_falls_back_to_first_visible_choice(monkeypatch):
    adapter = LaptopAudioAdapter()
    choices = [AudioDeviceInfo(2, "Headset (realme Buds T110)", 1, 16000.0, "MME")]
    monkeypatch.setattr(laptop, "get_default_input_device_index", lambda: 0)

    assert adapter.default_microphone_index(choices) == 2
