"""Smoke test: the Streamlit dashboard runs without errors on the committed results, in
both languages, and its live numbers match run_all's threshold summary."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "capstone" / "app.py"
SUMMARY = ROOT / "reports" / "tables" / "threshold_summary.json"


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_dashboard_renders_and_matches_run_all(lang):
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.session_state["lang"] = lang
    at.run()
    assert not at.exception, at.exception
    page = " ".join(m.value for m in at.markdown)
    expected = json.loads(SUMMARY.read_text())["test_policy"]
    assert f'{expected["net_value_sar"]:,.0f}' in page
    assert f'{expected["n_called"]:,}' in page


def test_dashboard_capacity_slider_recomputes():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.session_state["lang"] = "en"
    at.run()
    at.slider(key="cap_pct").set_value(30).run()
    assert not at.exception, at.exception
    page = " ".join(m.value for m in at.markdown)
    assert "SAR 36,225" in page          # run_all --capacity 0.30 gives SAR 36,225 on the test block
    assert "What-if" in page
