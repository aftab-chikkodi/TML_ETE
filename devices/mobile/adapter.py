"""
Mobile Browser Audio Acquisition Adapter for HelpWord 2.0.

Architecture honesty note:
- Microphone capture runs in the user's mobile web browser via explicit browser
  permission (Streamlit `st.audio_input` / Web Audio WAV capture).
- Audio decoding, 16 kHz resampling, MFCC extraction, CNN inference, and
  decision-engine evaluation run on the connected HelpWord Python host server.
- This is a responsive mobile web interface, NOT a standalone native Android/iOS app.
"""

from __future__ import annotations

from typing import List

from core.decision_engine import DecisionResult
from core.inference import RealtimeInferencePipeline


class MobileBrowserAudioAdapter:
    """Processes browser-captured WAV audio bytes through the shared HelpWord pipeline."""

    device_id: str = "mobile_browser"
    capture_mode: str = "Browser Microphone (requires user permission & HTTPS/localhost)"
    inference_mode: str = "Host-Side Python CNN Inference (not native mobile on-device)"

    def process_browser_recording(
        self,
        pipeline: RealtimeInferencePipeline,
        audio_bytes: bytes,
        device_label: str = "mobile_browser",
    ) -> List[DecisionResult]:
        """Decode mobile browser audio bytes and evaluate through the shared pipeline."""
        return pipeline.run_bytes_simulation(
            raw_bytes=audio_bytes,
            device_id=device_label,
            source_mode="mobile_browser",
        )
