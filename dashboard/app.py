"""
HELPWORD 2.0 — Intelligent Cross-Platform Emergency Voice Detection Dashboard.

Clean, mobile-responsive Streamlit console backed by modular packages:
- core/     (audio processing, MFCC features, CNN/TFLite inference, decision engine)
- devices/  (laptop mic, mobile browser audio, ESP32 readiness & compatibility matrix)
- services/ (offline local alarm, modular notifications, SQLite event logger)
"""

from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    AUDIO_CONFIG,
    DATASET_CONFIG,
    DECISION_CONFIG,
    PATHS,
    ensure_project_directories,
)
from core import (
    EmergencyDecisionEngine,
    EmergencyState,
    HelpWordPredictor,
    RealtimeInferencePipeline,
    compute_rms,
)
from devices import (
    ESP32HardwareAdapter,
    LaptopAudioAdapter,
    MobileBrowserAudioAdapter,
    get_device_compatibility_matrix,
)
from services import (
    EmergencyResponseCoordinator,
    HelpWordDatabase,
    NotificationManager,
)
from src.evaluate import evaluate_model
from src.prepare_dataset import prepare_and_validate_dataset
from src.tflite_export import convert_and_evaluate_tflite
from src.train import train_model

ensure_project_directories()

st.set_page_config(
    page_title="HELPWORD",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="auto",
)

PAGES = [
    "Live",
    "History",
    "Test Results",
    "Data and Training",
    "Devices",
    "Settings",
]


class HelpWordRuntime:
    """Singleton runtime shared across Streamlit reruns."""

    def __init__(self) -> None:
        self.db = HelpWordDatabase()
        saved_thresh = float(self.db.get_config("confidence_threshold", DECISION_CONFIG.confidence_threshold))
        saved_consec = int(self.db.get_config("consecutive_windows", DECISION_CONFIG.consecutive_windows_required))
        saved_cooldown = float(self.db.get_config("cooldown_seconds", DECISION_CONFIG.cooldown_seconds))

        self.decision_engine = EmergencyDecisionEngine(
            confidence_threshold=saved_thresh,
            consecutive_windows_required=saved_consec,
            cooldown_seconds=saved_cooldown,
        )
        self.notifications = NotificationManager(db=self.db)
        self._load_saved_notification_config()

        self.coordinator = EmergencyResponseCoordinator(
            db=self.db,
            decision_engine=self.decision_engine,
            notification_manager=self.notifications,
            alarm_enabled=True,
        )
        self.predictor = HelpWordPredictor(use_tflite=False)
        self.pipeline = RealtimeInferencePipeline(
            predictor=self.predictor,
            decision_engine=self.decision_engine,
            coordinator=self.coordinator,
        )
        self.laptop = LaptopAudioAdapter()
        self.mobile = MobileBrowserAudioAdapter()
        self.esp32 = ESP32HardwareAdapter()
        self.esp32_bridge = self.esp32.create_serial_bridge("")

    def _load_saved_notification_config(self) -> None:
        self.notifications.update_settings(
            enabled=self.db.get_config("remote_notifications_enabled", self.notifications.enabled),
            dry_run=self.db.get_config("notification_dry_run", self.notifications.dry_run),
            trusted_recipient_name=self.db.get_config("trusted_recipient_name", self.notifications.trusted_recipient_name),
            trusted_recipient_contact=self.db.get_config("trusted_recipient_contact", self.notifications.trusted_recipient_contact),
            webhook_url=self.db.get_config("webhook_url", ""),
            esp32_wifi_endpoint=self.db.get_config("esp32_wifi_endpoint", ""),
        )


@st.cache_resource
def get_runtime() -> HelpWordRuntime:
    return HelpWordRuntime()


def check_internet_connectivity(timeout_sec: float = 0.5) -> bool:
    """Check whether outbound connectivity is available (never blocks offline AI)."""
    try:
        with socket.create_connection(("1.1.1.1", 53), timeout=timeout_sec):
            return True
    except OSError:
        return False


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> None:
    rt = get_runtime()
    saved_consecutive_windows = int(
        rt.db.get_config("consecutive_windows", DECISION_CONFIG.consecutive_windows_required)
    )
    if rt.decision_engine.consecutive_windows_required != saved_consecutive_windows:
        rt.decision_engine.update_parameters(
            consecutive_windows_required=saved_consecutive_windows
        )
    telemetry = rt.pipeline.get_telemetry()
    devices = rt.laptop.available_microphones()
    microphones = rt.laptop.recommended_microphones()
    default_microphone_idx = rt.laptop.default_microphone_index(microphones)
    preferred_microphone_idx = rt.laptop.preferred_microphone_index(microphones)
    internet_online = check_internet_connectivity()

    st.info("## HELPWORD\nHear “Bachao”. Raise an alert.", icon="🛡️")

    if rt.decision_engine.emergency_active or rt.coordinator.alarm.is_active:
        st.error(
            f"ALERT ACTIVE · Event: {rt.decision_engine.active_event_uid or rt.coordinator.last_event_uid or 'N/A'} "
            f"· Sound: {'ON' if rt.coordinator.alarm.is_active else 'OFF'} "
            f"· Message: {rt.coordinator.last_notification_status.replace('_', ' ').title()}",
            icon="🚨",
        )

    with st.sidebar:
        st.markdown("### Navigation")
        page = st.radio("Section", PAGES, label_visibility="collapsed")

        st.divider()
        st.markdown("#### Microphone")
        st.caption("Choose the mic you speak into. Your Bluetooth headset should appear by name.")
        name_counts: Dict[str, int] = {}
        for device in microphones:
            name_counts[device.name] = name_counts.get(device.name, 0) + 1
        device_options: Dict[str, int] = {}
        for device in microphones:
            label = device.name
            if name_counts[device.name] > 1:
                label += f" — {device.hostapi_name}"
            if device.index == default_microphone_idx:
                label += " (Windows default)"
            elif device.index == preferred_microphone_idx:
                label += " (recommended)"
            device_options[label] = device.index

        if device_options:
            option_labels = list(device_options)
            default_label_index = next(
                (i for i, label in enumerate(option_labels) if device_options[label] == preferred_microphone_idx),
                0,
            )
            selected_label = st.selectbox(
                "Choose microphone",
                options=option_labels,
                index=default_label_index,
                key="helpword_input_microphone",
                disabled=telemetry.monitoring_active,
            )
            selected_device_idx = device_options[selected_label]
        else:
            selected_device_idx = None
            st.warning("No microphone found. Connect one, then refresh this list.")

        refresh_col, control_col = st.columns([1.0, 1.5])
        with refresh_col:
            if st.button(
                "Refresh list",
                disabled=telemetry.monitoring_active,
                use_container_width=True,
                help="Reconnect your headset first, then refresh.",
            ):
                st.toast(f"Found {len(microphones)} microphone(s).")
        with control_col:
            if st.button(
                "Start listening",
                type="primary",
                disabled=telemetry.monitoring_active or selected_device_idx is None or not rt.predictor.loaded,
                use_container_width=True,
            ):
                try:
                    rt.laptop.start_monitoring(rt.pipeline, device_index=selected_device_idx)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Start failed: {exc}")

        model_metadata = load_json_if_exists(PATHS.model_metadata_path) or {}
        experimental_model = model_metadata.get("model_stage") == "experimental_candidate"
        if not rt.predictor.loaded:
            st.warning("The AI model is not ready. Build it on the Data and Training page.")
        elif experimental_model:
            st.warning(
                "Experimental model loaded for demonstration only. It can miss spoken "
                "Bachao and is not a safety-grade emergency detector."
            )
            if telemetry.monitoring_active:
                st.success("Listening is on. Stop it before changing microphones.")
            else:
                st.caption("Pick your mic, then press Start listening.")
        elif telemetry.monitoring_active:
            st.success("Listening is on. Stop it before changing microphones.")
        else:
            st.caption("Pick your mic, then press Start listening.")

        if st.button(
            "Stop listening",
            disabled=not telemetry.monitoring_active,
            use_container_width=True,
        ):
            rt.laptop.stop_monitoring(rt.pipeline)
            st.rerun()

    selected_device = next(
        (device for device in microphones if device.index == selected_device_idx),
        None,
    )
    model_metadata = load_json_if_exists(PATHS.model_metadata_path) or {}
    model_status = "Not ready" if not rt.predictor.loaded else "Ready"
    if rt.predictor.loaded and model_metadata.get("model_stage") == "experimental_candidate":
        model_status = "Experimental (demo only)"
    status_cols = st.columns(3)
    status_values = (
        ("Selected microphone", selected_device.name if selected_device else "Not selected"),
        ("Listening", "On" if telemetry.monitoring_active else "Off"),
        ("AI model", model_status),
    )
    for col, (label, value) in zip(status_cols, status_values):
        with col:
            with st.container(border=True):
                st.caption(label)
                st.write(value)

    if page == "Live":
        _render_live_operations(rt, devices, internet_online)
    elif page == "History":
        _render_event_history(rt)
    elif page == "Test Results":
        _render_model_analytics()
    elif page == "Data and Training":
        _render_dataset_and_training(rt, devices, selected_device_idx)
    elif page == "Devices":
        _render_device_compatibility(rt)
    elif page == "Settings":
        _render_settings_and_privacy(rt, internet_online)


def _live_analysis_status(
    telemetry: Any,
    emergency_active: bool,
    active_event_uid: Optional[str],
) -> tuple[str, str]:
    if emergency_active:
        if active_event_uid and active_event_uid.startswith("manual-"):
            return "info", "Test alert active — this was not triggered by microphone detection."
        if active_event_uid and active_event_uid.startswith("hw-"):
            return "error", "BACHAAO CONFIRMED — emergency alert active. Check the situation and reset when safe."
        return "error", "Emergency alert active — check the event details."

    if not telemetry.monitoring_active:
        return "info", "Choose a microphone in the sidebar, then press Start listening."
    if telemetry.windows_processed == 0:
        return "info", "Microphone is active — analyzing the first audio window."
    if telemetry.rms_energy < DECISION_CONFIG.min_audio_rms:
        return (
            "warning",
            "Mic input is very quiet. Choose your headset microphone and check its input level.",
        )
    if telemetry.predicted_class == "BACHAAO":
        if telemetry.decision_outcome == "PENDING_CONFIRMATION":
            return (
                "warning",
                f"Possible BACHAAO — checking confirmation "
                f"({telemetry.consecutive_hits}/{telemetry.required_consecutive}); "
                f"model score {telemetry.confidence:.0%}.",
            )
        return (
            "warning",
            f"BACHAAO-like sound heard ({telemetry.confidence:.0%} model score), "
            "but checks did not confirm an alert.",
        )
    return "success", "Listening live — no BACHAAO detected in the latest audio window."


def _render_live_operations(rt: HelpWordRuntime, devices: list, internet_online: bool) -> None:
    telemetry = rt.pipeline.get_telemetry()
    run_interval = 1.0 if telemetry.monitoring_active else None

    @st.fragment(run_every=run_interval)
    def _live_panel() -> None:
        t = rt.pipeline.get_telemetry()
        eng_state = rt.decision_engine.current_state()

        col_main, col_side = st.columns([1.35, 1.0])
        with col_main:
            st.markdown("#### What HELPWORD hears")
            status_kind, status_message = _live_analysis_status(
                t,
                rt.decision_engine.emergency_active,
                rt.decision_engine.active_event_uid,
            )
            if t.monitoring_active:
                updated_at = (
                    time.strftime("%H:%M:%S", time.localtime(t.updated_at_epoch))
                    if t.updated_at_epoch
                    else "waiting"
                )
                st.caption(
                    f"LIVE ANALYSIS · {t.windows_processed} audio windows · updated {updated_at}"
                )
                input_level = min(
                    1.0,
                    t.rms_energy / max(DECISION_CONFIG.min_audio_rms * 4.0, 1e-6),
                )
                st.caption("Sound reaching the microphone")
                st.progress(input_level)
                st.caption(
                    "Very quiet — check the selected mic or speak closer."
                    if t.rms_energy < DECISION_CONFIG.min_audio_rms
                    else "Sound is reaching the microphone."
                )
            if status_kind == "error":
                st.error(status_message, icon="🚨")
            elif status_kind == "warning":
                st.warning(status_message, icon="🔎")
            elif status_kind == "success":
                st.success(status_message, icon="🎙️")
            else:
                st.info(status_message, icon="ℹ️")
            if t.last_error:
                st.error(t.last_error)

            k1, k2, k3 = st.columns(3)
            heard_name = {"BACHAAO": "Bachao", "BACKGROUND": "Normal", "NOISE": "Noise"}
            bachao_score = t.probabilities.get("BACHAAO")
            for col, label, value in (
                (k1, "Heard", heard_name.get(t.predicted_class, t.predicted_class.title())),
                (
                    k2,
                    "Bachao score",
                    f"{bachao_score * 100:.1f}%" if bachao_score is not None else "—",
                ),
                (k3, "Alert", eng_state.value.replace("_", " ").title()),
            ):
                with col:
                    with st.container(border=True):
                        st.caption(label)
                        st.write(value)

            st.caption(
                f"The alert needs a Bachao score of at least "
                f"{rt.decision_engine.confidence_threshold:.0%}, sufficient separation "
                f"from other classes, and {t.required_consecutive} consecutive windows."
            )
            st.caption(
                f"Check: **{t.decision_outcome.replace('_', ' ').title()}** | Confirmations: **{t.consecutive_hits}/{t.required_consecutive}** | "
                f"Speed: **{t.latency_ms:.1f} ms**"
            )
            st.info(t.decision_reason)

            if t.recent_waveform:
                fig, ax = plt.subplots(figsize=(6.5, 2.0))
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#F8FAFC")
                ax.plot(t.recent_waveform, color="#2563EB", linewidth=1.2)
                ax.set_ylim(-1.05, 1.05)
                ax.set_title("Recent sound", color="#14213D", fontsize=10)
                ax.tick_params(colors="#64748B", labelsize=8)
                ax.grid(alpha=0.2, color="#94A3B8")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            else:
                st.caption("Start the microphone, record in a phone browser, or try a saved sound.")

            if t.probabilities:
                prob_df = pd.DataFrame(
                    {"Class": list(t.probabilities.keys()), "Score": [round(v, 4) for v in t.probabilities.values()]}
                )
                st.bar_chart(prob_df.set_index("Class"), height=150)

        with col_side:
            st.markdown("#### Alert")
            alarm_txt = "SOUNDING" if rt.coordinator.alarm.is_active else "IDLE"
            with st.container(border=True):
                st.metric("Sound alarm", alarm_txt)
                st.write(
                    f"**Message:** {rt.coordinator.last_notification_status.replace('_',' ').title()}"
                )
                st.write(
                    f"**Next alert:** {rt.decision_engine.cooldown_remaining():.1f}s"
                )
                st.write(
                    f"**Recipient:** {rt.notifications.trusted_recipient_name or 'Not set'}"
                )

            b1, b2 = st.columns(2)
            with b1:
                if st.button("Test alert", use_container_width=True):
                    uid = rt.coordinator.trigger_manual_test(trigger_remote_test=True, device_id=t.device_id)
                    st.toast(f"Test alert: {uid}")
                    st.rerun()
            with b2:
                if st.button("Reset alert", type="primary", use_container_width=True):
                    rt.coordinator.reset_emergency()
                    st.toast("Alarm and emergency state cleared.")
                    st.rerun()

            st.markdown("#### Record from Phone")
            if hasattr(st, "audio_input"):
                browser_audio = st.audio_input(
                    "Tap Record, then allow microphone access",
                    sample_rate=None,
                    key="helpword_browser_audio",
                    on_change="ignore",
                    disabled=not rt.predictor.loaded,
                    help="Records at the browser's native rate; the host resamples to 16 kHz for analysis.",
                )
                if browser_audio is not None:
                    raw_bytes = browser_audio.getvalue()
                    if not raw_bytes:
                        st.error(
                            "The browser returned an empty recording. Please record again "
                            "or upload a WAV file."
                        )
                    else:
                        st.caption(
                            f"Recording received ({len(raw_bytes):,} bytes). "
                            "If its preview shows an error, try WAV upload below."
                        )
                    if raw_bytes and st.button(
                        "Analyze Browser Recording",
                        type="primary",
                        use_container_width=True,
                    ):
                        try:
                            results = rt.mobile.process_browser_recording(rt.pipeline, raw_bytes)
                            triggered = any(r.triggered for r in results)
                            st.success(f"Browser audio processed ({len(results)} window(s)). Triggered: {triggered}")
                        except Exception as exc:
                            st.error(f"Browser audio error: {exc}")
            else:
                st.caption("Browser audio widget unavailable in this Streamlit build; use WAV upload below.")

            st.markdown("#### Try a Sound File")
            uploaded = st.file_uploader("Upload WAV clip", type=["wav"])
            sample_wavs = sorted(PATHS.raw_dir.rglob("*.wav"))[:30]
            sample_choice = st.selectbox(
                "Or pick dataset sample",
                options=["-- Select --"] + [str(p.relative_to(PATHS.base_dir)) for p in sample_wavs],
            )
            if st.button("Check Sound", disabled=not rt.predictor.loaded, use_container_width=True):
                try:
                    if uploaded is not None:
                        results = rt.pipeline.run_bytes_simulation(
                            uploaded.read(),
                            device_id="uploaded_wav",
                            source_mode="simulation",
                        )
                    elif sample_choice != "-- Select --":
                        results = rt.pipeline.run_file_simulation(
                            PATHS.base_dir / sample_choice,
                            device_id="simulation_wav",
                        )
                    else:
                        st.warning("Upload a WAV file or pick a dataset sample first.")
                        results = None
                    if results is not None:
                        triggered = any(r.triggered for r in results)
                        st.success(f"Simulated {len(results)} window(s). Triggered: {triggered}")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Simulation failed: {exc}")

        st.divider()
        st.markdown("#### Recent Alerts")
        recent_events = rt.db.get_emergency_events(limit=5)
        if recent_events:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Timestamp": e["timestamp"],
                            "Device": e.get("device_id", "laptop"),
                            "Class": e["predicted_class"],
                            "Confidence": round(e["confidence"], 3),
                            "Decision": e["decision_result"],
                            "Alarm": e["response_status"],
                            "Notification": e["notification_status"],
                        }
                        for e in recent_events
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No emergency activations logged yet. Run a Manual Test Alert or WAV simulation.")

    _live_panel()


def _render_event_history(rt: HelpWordRuntime) -> None:
    st.subheader("Saved Alerts and Checks")
    tab_ev, tab_det, tab_not = st.tabs(["Alerts", "Sound Checks", "Messages"])
    with tab_ev:
        events = rt.db.get_emergency_events(limit=100)
        if events:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Event ID": e["event_uid"],
                            "Timestamp (UTC)": e["timestamp"],
                            "Device": e.get("device_id", "laptop"),
                            "Class": e["predicted_class"],
                            "Confidence": round(e["confidence"], 3),
                            "Decision": e["decision_result"],
                            "Sound Alarm": e["response_status"].replace("_", " ").title(),
                            "Notification": e["notification_status"],
                            "Active": e["is_active"],
                            "Reset At": e["reset_timestamp"] or "-",
                        }
                        for e in events
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No emergency events recorded yet.")

    with tab_det:
        detections = rt.db.get_detection_history(limit=150)
        if detections:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Timestamp (UTC)": d["timestamp"],
                            "Device": d.get("device_id", "laptop"),
                            "Predicted": d["predicted_class"],
                            "Confidence": round(d["confidence"], 3),
                            "Decision": d["decision_result"],
                            "Mode": d["source_mode"],
                            "RMS": round(d["rms_energy"], 5),
                            "Reason": d["decision_reason"],
                        }
                        for d in detections
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No detection windows logged yet.")

    with tab_not:
        notifs = rt.db.get_notification_history(limit=100)
        if notifs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Timestamp (UTC)": n["timestamp"],
                            "Event ID": n["event_uid"],
                            "Channel": n["channel"],
                            "Recipient": n["recipient"],
                            "Status": n["status"],
                            "Test Mode": n["is_test_mode"],
                            "Detail": n["detail"],
                        }
                        for n in notifs
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No remote notification attempts logged yet.")


def _render_model_analytics() -> None:
    st.subheader("How well does it work?")
    eval_report = load_json_if_exists(PATHS.test_results_dir / "evaluation_report.json")
    meta = load_json_if_exists(PATHS.model_metadata_path)
    tflite_report = load_json_if_exists(PATHS.test_results_dir / "tflite_conversion_report.json")

    if eval_report:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Held-Out Accuracy", f"{eval_report['accuracy'] * 100:.1f}%")
        m2.metric("Macro F1", f"{eval_report.get('macro_f1', 0.0):.3f}")
        m3.metric("Weighted Precision", f"{eval_report['weighted_precision']:.3f}")
        m4.metric("Mean Latency", f"{eval_report['inference_latency_ms']['mean']:.2f} ms")
        st.caption(eval_report.get("reliability_disclaimer", ""))
        st.warning(
            "Experimental model only — held-out results are not sufficient for real-world "
            "emergency use. Review the small per-class test support and missed detections below."
        )
        class_report = eval_report.get("classification_report", {})
        per_class = [
            {
                "Class": class_name,
                "Precision": scores["precision"],
                "Recall": scores["recall"],
                "F1": scores["f1-score"],
                "Test clips": int(scores["support"]),
            }
            for class_name in eval_report.get("class_names", [])
            if (scores := class_report.get(class_name)) is not None
        ]
        if per_class:
            st.markdown("#### Held-Out Per-Class Performance")
            st.dataframe(pd.DataFrame(per_class), use_container_width=True, hide_index=True)

        false_activation = eval_report.get("single_window_target_analysis", {})
        if false_activation:
            st.markdown("#### Single-Window False-Activation Check")
            st.caption(
                "This is a fixed held-out clip threshold check, not a continuous-stream false-positive rate."
            )
            f1, f2 = st.columns(2)
            f1.metric(
                "False activations",
                int(false_activation.get("single_window_false_activations", 0)),
            )
            f2.metric(
                "False-positive rate",
                f"{float(false_activation.get('false_positive_rate', 0.0)):.1%}",
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {"True non-target class": name, "False activations": count}
                        for name, count in false_activation.get(
                            "false_positives_by_true_class", {}
                        ).items()
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("No result is saved yet. Run the Test step on the Data and Training page.")

    if meta:
        with st.expander("Model Configuration & Metadata", expanded=False):
            st.json(meta)

    plot_cols = st.columns(2)
    plots = [
        ("Confusion Matrix", PATHS.plots_dir / "confusion_matrix.png"),
        ("Class Distribution", PATHS.plots_dir / "class_distribution.png"),
        ("Training Accuracy", PATHS.plots_dir / "training_accuracy.png"),
        ("Training Loss", PATHS.plots_dir / "training_loss.png"),
        ("MFCC Examples", PATHS.plots_dir / "mfcc_examples.png"),
        ("Spectrogram Examples", PATHS.plots_dir / "spectrogram_examples.png"),
    ]
    for idx, (title, p_path) in enumerate(plots):
        if p_path.exists():
            with plot_cols[idx % 2]:
                st.markdown(f"**{title}**")
                st.image(str(p_path), use_container_width=True)

    if tflite_report:
        st.divider()
        st.markdown("#### TFLite Footprint & Operator Audit")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Float32 TFLite**")
            st.json(tflite_report.get("float32_inspection", {}))
        with c2:
            st.markdown("**INT8 Quantized TFLite**")
            st.json(tflite_report.get("int8_inspection", {}))
        st.caption(tflite_report.get("hardware_status_note", ""))


def _render_dataset_and_training(
    rt: HelpWordRuntime, devices: list, selected_device_idx: Optional[int]
) -> None:
    st.subheader("Sound Data and Model")
    raw_counts = {
        cls_name: len(list((PATHS.raw_dir / folder).rglob("*.wav")))
        for cls_name, folder in DATASET_CONFIG.raw_folder_map.items()
    }
    rc1, rc2, rc3 = st.columns(3)
    validation_summary = load_json_if_exists(
        PATHS.outputs_dir / "dataset_validation_summary.json"
    ) or {}
    original_counts = validation_summary.get("original_class_counts", {})
    if original_counts:
        rc1.metric("Valid Original BACHAAO", original_counts.get("BACHAAO", 0))
        rc2.metric("Valid Original BACKGROUND", original_counts.get("BACKGROUND", 0))
        rc3.metric("Valid Original NOISE", original_counts.get("NOISE", 0))
        rejected = raw_counts["BACHAAO"] - int(original_counts.get("BACHAAO", 0))
        if rejected > 0:
            st.caption(
                f"Raw folders contain {raw_counts['BACHAAO']} BACHAAO WAVs; "
                f"{rejected} are excluded from validated originals."
            )
    else:
        rc1.metric("Raw BACHAAO Files", raw_counts["BACHAAO"])
        rc2.metric("Raw BACKGROUND Files", raw_counts["BACKGROUND"])
        rc3.metric("Raw NOISE Files", raw_counts["NOISE"])

    model_metadata = load_json_if_exists(PATHS.model_metadata_path) or {}
    source_archive = model_metadata.get("source_archive", {})
    training_info = model_metadata.get("training_dataset_info", {})
    archive_report = load_json_if_exists(PATHS.test_results_dir / "evaluation_report.json")
    if source_archive:
        split_counts = source_archive.get("archive_clips_by_split", {})
        archive_total = sum(int(count) for count in split_counts.values())
        training_windows = training_info.get("train_class_counts", {})
        training_window_values = [
            int(training_windows.get(class_name, 0))
            for class_name in DATASET_CONFIG.class_names
        ]
        windows_per_class = (
            f"{training_window_values[0]:,} each"
            if training_window_values
            and len(set(training_window_values)) == 1
            and training_window_values[0] > 0
            else "See breakdown"
        )
        model_status = (
            "Experimental (active)"
            if model_metadata.get("model_stage") == "experimental_candidate"
            else "Active"
        )
        st.markdown("#### Expanded Training Set and Active Demo Model")
        archive_cols = st.columns(4)
        archive_cols[0].metric("Uploaded Archive Clips", archive_total)
        archive_cols[1].metric(
            "Archive Source Groups", source_archive.get("archive_source_groups", "—")
        )
        archive_cols[2].metric("Training Windows / Class", windows_per_class)
        archive_cols[3].metric("Model Status", model_status)
        st.caption(
            "Uploaded archive split: "
            f"{split_counts.get('train', 0)} train · "
            f"{split_counts.get('validation', 0)} validation · "
            f"{split_counts.get('test', 0)} test. Training used "
            f"{training_info.get('source_recordings_per_class', {}).get('BACHAAO', 0)} "
            "Bachao source recordings and generated "
            f"{training_info.get('generated_augmentations_per_class', {}).get('BACHAAO', 0)} "
            "label-preserving training variants. Augmented windows are not new speakers; "
            "validation and test clips were not augmented."
        )
        training_sources = training_info.get("source_recordings_per_class", {})
        generated_windows = training_info.get("generated_augmentations_per_class", {})
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Class": class_name,
                        "Source recordings": training_sources.get(class_name, 0),
                        "Training windows": training_windows.get(class_name, 0),
                        "Generated variants": generated_windows.get(class_name, 0),
                    }
                    for class_name in DATASET_CONFIG.class_names
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        if archive_report:
            class_report = archive_report.get("classification_report", {})
            bachao_scores = class_report.get("BACHAAO", {})
            bachao_recall = bachao_scores.get("recall")
            bachao_support = int(bachao_scores.get("support", 0))
            non_target_support = sum(
                int(class_report.get(class_name, {}).get("support", 0))
                for class_name in DATASET_CONFIG.class_names
                if class_name != "BACHAAO"
            )
            noise_recall = class_report.get("NOISE", {}).get("recall")
            accuracy = archive_report.get("accuracy")
            target_analysis = archive_report.get("single_window_target_analysis", {})
            missed = target_analysis.get("single_window_missed_detections")
            false_activations = target_analysis.get("single_window_false_activations")
            if all(
                value is not None
                for value in (
                    accuracy,
                    bachao_recall,
                    noise_recall,
                    missed,
                    false_activations,
                )
            ):
                st.warning(
                    f"Experimental held-out results: accuracy {accuracy:.1%}, "
                    f"Bachao recall {bachao_recall:.1%}, Noise recall {noise_recall:.1%}. "
                    f"At the single-window threshold, {missed} of {bachao_support} Bachao clips "
                    f"were missed and {false_activations} of {non_target_support} non-target clips "
                    "activated. Continuous "
                    "Four-window confirmation remains experimental and has not been validated "
                    "for real-world microphone use. Not for emergency reliance."
                )

    st.markdown("#### Record Consenting 1-Second Sample")
    r1, r2, r3 = st.columns(3)
    with r1:
        rec_label = st.selectbox("Class", list(DATASET_CONFIG.class_names))
    with r2:
        rec_speaker = st.text_input("Speaker ID", value="spk_new")
    with r3:
        st.write("")
        if st.button("Record 1s Clip Now", type="primary", disabled=not devices, use_container_width=True):
            try:
                folder = DATASET_CONFIG.raw_folder_map[rec_label]
                out_dir = PATHS.raw_dir / folder
                out_dir.mkdir(parents=True, exist_ok=True)
                safe_spk = "".join(c for c in rec_speaker if c.isalnum() or c in "-_") or "spk_new"
                wav_path = out_dir / f"{safe_spk}_{int(time.time() * 1000)}.wav"
                wave = rt.laptop.record_sample(
                    output_path=wav_path,
                    duration_sec=AUDIO_CONFIG.clip_duration_sec,
                    device_index=selected_device_idx,
                )
                st.success(f"Saved {wav_path.name} (RMS={compute_rms(wave):.5f})")
                st.rerun()
            except Exception as exc:
                st.error(f"Recording failed: {exc}")

    st.divider()
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        if st.button("Build Dataset Splits", use_container_width=True):
            with st.spinner("Validating, deduplicating & splitting..."):
                summary = prepare_and_validate_dataset()
            st.success(f"Validated {summary['total_valid_original_recordings']} recordings (zero leakage).")
            st.rerun()
    with a2:
        if st.button(
            "Retrain Original Dataset CNN",
            use_container_width=True,
            help="Uses the original validated split and replaces the active experimental demo model.",
        ):
            try:
                with st.spinner("Training HelpWord CNN..."):
                    res = train_model()
                rt.predictor.load()
                st.success(f"Trained {res['epochs_ran']} epochs (best val acc={res['best_val_accuracy']:.3f}).")
            except Exception as exc:
                st.error(str(exc))
    with a3:
        if st.button("Evaluate Test Split", use_container_width=True):
            try:
                with st.spinner("Evaluating held-out test set..."):
                    rep = evaluate_model()
                st.success(f"Test Accuracy: {rep['accuracy'] * 100:.1f}%")
            except Exception as exc:
                st.error(str(exc))
    with a4:
        if st.button("Export TFLite & Header", use_container_width=True):
            try:
                with st.spinner("Exporting Float32 & INT8 TFLite..."):
                    tfl = convert_and_evaluate_tflite()
                st.success(f"INT8 exported ({tfl['int8_inspection']['size_kb']} KB).")
            except Exception as exc:
                st.error(str(exc))

    if st.button(
        "Reload Active Model",
        disabled=rt.pipeline.get_telemetry().monitoring_active,
        help="Reload the Keras model from models/helpword_cnn.keras before microphone testing.",
    ):
        try:
            rt.predictor.load()
            st.success("Active model reloaded. You can now test it from Live.")
        except Exception as exc:
            st.error(f"Model reload failed: {exc}")

    val_summary = load_json_if_exists(PATHS.outputs_dir / "dataset_validation_summary.json")
    if val_summary:
        st.markdown("#### Dataset Leakage & Validation Audit")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Valid Originals", val_summary.get("total_valid_original_recordings", 0))
        d2.metric("Validation", "PASSED" if val_summary.get("validation_passed") else "FAILED")
        d3.metric("Split Isolation", "ZERO LEAKAGE" if val_summary.get("zero_leakage_confirmed") else "CHECK")
        d4.metric("Flagged / Excluded", len(val_summary.get("files_requiring_review_or_excluded", [])))

        c_ov1, c_ov2 = st.columns(2)
        with c_ov1:
            orig_splits = val_summary.get("original_split_distribution", {})
            if orig_splits:
                split_df = pd.DataFrame(orig_splits).T
                st.markdown("**Original Split Distribution**")
                st.dataframe(split_df, use_container_width=True)
        with c_ov2:
            src_dist = val_summary.get("source_distribution", {})
            if src_dist:
                st.markdown("**Dataset Sources**")
                st.dataframe(
                    pd.DataFrame([{"Source": k, "Clips": v} for k, v in src_dist.items()]),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_device_compatibility(rt: HelpWordRuntime) -> None:
    st.subheader("Supported Devices")
    st.markdown(
        "Honest operational status across **Laptop**, **Mobile Browser**, and **ESP32 Embedded Hardware**."
    )
    matrix = [cap.to_dict() for cap in get_device_compatibility_matrix()]
    st.dataframe(pd.DataFrame(matrix), use_container_width=True, hide_index=True)

    col_mob, col_esp = st.columns(2)
    with col_mob:
        st.markdown("#### Phone in a Browser")
        st.info(
            f"**Recording:** {rt.mobile.capture_mode}\n\n"
            f"**Sound check:** {rt.mobile.inference_mode}\n\n"
            "Open this dashboard on a phone over the same Wi-Fi. "
            "Microphone access needs HTTPS or localhost. WAV upload works over local HTTP."
        )
    with col_esp:
        st.markdown("#### ESP32 Hardware & Serial Bridge")
        esp_status = rt.esp32.get_readiness_status()
        st.json(esp_status)
        ports = rt.esp32.available_ports()
        if not ports:
            st.caption(
                "No ESP32 USB COM ports attached. Host INT8 export is available; firmware "
                "contains serial/TFLM scaffolding only. Physical execution is unverified."
            )
        else:
            port_labels = [f"{p.device} — {p.description}" for p in ports]
            chosen = st.selectbox("Select ESP32 COM Port", port_labels)
            chosen_dev = chosen.split(" — ")[0]
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Ping ESP32", use_container_width=True):
                    try:
                        rt.esp32_bridge.connect(chosen_dev)
                        st.json(rt.esp32_bridge.ping())
                    except Exception as exc:
                        st.error(str(exc))
            with b2:
                if st.button("Send Test Alert", use_container_width=True):
                    try:
                        rt.esp32_bridge.connect(chosen_dev)
                        st.json(rt.esp32_bridge.send_command("TEST_ALARM"))
                    except Exception as exc:
                        st.error(str(exc))
            with b3:
                if st.button("Send ESP32 Reset", use_container_width=True):
                    try:
                        rt.esp32_bridge.connect(chosen_dev)
                        st.json(rt.esp32_bridge.send_reset())
                    except Exception as exc:
                        st.error(str(exc))


def _render_settings_and_privacy(rt: HelpWordRuntime, internet_online: bool) -> None:
    st.subheader("Decision Engine, Notifications & Privacy")
    st.info(
        f"**Internet status:** {'Available (remote notifications optional)' if internet_online else 'Unavailable (local inference, alarm & SQLite remain active)'}"
    )

    with st.form("settings_form"):
        st.markdown("#### Decision Engine Thresholds")
        s1, s2, s3 = st.columns(3)
        with s1:
            conf_thresh = st.slider(
                "Minimum Confidence Threshold",
                min_value=0.50,
                max_value=0.98,
                value=float(rt.decision_engine.confidence_threshold),
                step=0.01,
            )
        with s2:
            consec_req = st.number_input(
                "Consecutive Windows Required",
                min_value=1,
                max_value=6,
                value=int(rt.decision_engine.consecutive_windows_required),
                help=(
                    "The default is 4 to reduce false alerts. Lowering this can make ordinary "
                    "speech more likely to trigger an alert."
                ),
            )
        with s3:
            cooldown_sec = st.number_input(
                "Cooldown Seconds",
                min_value=0.0,
                max_value=120.0,
                value=float(rt.decision_engine.cooldown_seconds),
                step=1.0,
            )

        st.markdown("#### Remote Notifications (Disabled by Default)")
        n1, n2 = st.columns(2)
        with n1:
            rem_enabled = st.checkbox("Enable Remote Notifications", value=bool(rt.notifications.enabled))
            dry_run = st.checkbox("Test / Dry-Run Mode", value=bool(rt.notifications.dry_run))
            rec_name = st.text_input("Trusted Recipient Name", value=rt.notifications.trusted_recipient_name)
        with n2:
            rec_contact = st.text_input("Trusted Recipient Contact", value=rt.notifications.trusted_recipient_contact)
            webhook_url = st.text_input("Laptop Webhook URL", value=rt.notifications.adapters[0].webhook_url)
            esp32_url = st.text_input("ESP32 Wi-Fi Alert URL", value=rt.notifications.adapters[1].endpoint_url)

        if st.form_submit_button("Save Settings", type="primary"):
            rt.decision_engine.update_parameters(
                confidence_threshold=conf_thresh,
                consecutive_windows_required=int(consec_req),
                cooldown_seconds=cooldown_sec,
            )
            rt.notifications.update_settings(
                enabled=rem_enabled,
                dry_run=dry_run,
                trusted_recipient_name=rec_name,
                trusted_recipient_contact=rec_contact,
                webhook_url=webhook_url,
                esp32_wifi_endpoint=esp32_url,
            )
            rt.db.set_config("confidence_threshold", conf_thresh)
            rt.db.set_config("consecutive_windows", int(consec_req))
            rt.db.set_config("cooldown_seconds", cooldown_sec)
            rt.db.set_config("remote_notifications_enabled", rem_enabled)
            rt.db.set_config("notification_dry_run", dry_run)
            rt.db.set_config("trusted_recipient_name", rec_name)
            rt.db.set_config("trusted_recipient_contact", rec_contact)
            rt.db.set_config("webhook_url", webhook_url)
            rt.db.set_config("esp32_wifi_endpoint", esp32_url)
            st.success("Settings saved to SQLite.")

    st.divider()
    st.info(
        "**Privacy and safety**\n\n"
        "- Sound checks run on this computer when you start them.\n"
        "- The microphone is not used until you press Start or Record.\n"
        "- Raw conversations are not saved.\n"
        "- HELPWORD is a test project, not a certified safety device."
    )


if __name__ == "__main__":
    main()
