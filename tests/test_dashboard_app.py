"""Smoke test: the Streamlit dashboard renders every page without errors on the committed
results, in both languages, and its live numbers match run_all's threshold summary."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "capstone" / "app.py"
SUMMARY = ROOT / "reports" / "tables" / "threshold_summary.json"
PAGES = ["home"] + [f"r{i}" for i in range(1, 10)] + ["submit"]


def _page_text(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_every_page_renders_and_matches_run_all(lang):
    expected = json.loads(SUMMARY.read_text())["test_policy"]
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.session_state["lang"] = lang
    for page in PAGES:
        at.session_state["page"] = page
        at.run()
        assert not at.exception, (page, at.exception)
        if page in ("home", "r6"):
            text = _page_text(at)
            assert f'{expected["net_value_sar"]:,.0f}' in text, page
            assert f'{expected["n_called"]:,}' in text, page


def test_capacity_slider_recomputes():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.session_state["lang"] = "en"
    at.session_state["page"] = "r6"
    at.run()
    at.slider(key="cap_pct").set_value(30).run()
    assert not at.exception, at.exception
    text = _page_text(at)
    assert "SAR 36,225" in text          # run_all --capacity 0.30 gives SAR 36,225 on the test block
    assert "What-if" in text


def test_language_switch_keeps_page_and_settings():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.session_state["lang"] = "ar"
    at.session_state["page"] = "r6"
    at.run()
    at.slider(key="cap_pct").set_value(30).run()
    at.radio(key="lang").set_value("en").run()
    assert not at.exception, at.exception
    assert at.session_state["page"] == "r6"
    assert "SAR 36,225" in _page_text(at)


def test_english_is_the_default():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert at.radio(key="lang").value == "en"
