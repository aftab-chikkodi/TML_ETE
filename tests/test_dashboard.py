"""Integration tests for the HelpWord 2.0 Streamlit dashboard and cross-device modules."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import src.emergency_response as er


def test_dashboard_renders_and_manual_controls_work(monkeypatch):
    # Disable audible speaker playback during automated test execution
    monkeypatch.setattr(er.LocalAlarmPlayer, "_alarm_loop", lambda self, max_dur: None)

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception
    assert any("Choose a microphone" in element.value for element in at.info)
    assert any("Bachao score" in element.value for element in at.caption)

    # Verify the 6 simple navigation pages render without exceptions
    assert len(at.radio) >= 1
    for page_name in (
        "History",
        "Test Results",
        "Data and Training",
        "Devices",
        "Settings",
        "Live",
    ):
        at.radio[0].set_value(page_name).run()
        assert not at.exception
        if page_name == "Data and Training":
            metrics = {element.label: element.value for element in at.metric}
            assert metrics["Uploaded Archive Clips"] == "200"
            assert metrics["Archive Source Groups"] == "21"
            assert metrics["Training Windows / Class"] == "1,000 each"
            assert metrics["Model Status"] == "Experimental (active)"
            assert any(
                "Experimental held-out results" in element.value
                and "9 of 29" in element.value
                and "2 of 30" in element.value
                for element in at.warning
            )

    # Test the simple alert and reset buttons
    manual_btns = [b for b in at.button if "Test alert" in b.label]
    assert manual_btns
    manual_btns[0].click().run()
    assert not at.exception
    assert any("not triggered by microphone detection" in element.value for element in at.info)

    reset_btns = [b for b in at.button if "Reset alert" in b.label]
    assert reset_btns
    reset_btns[0].click().run()
    assert not at.exception
