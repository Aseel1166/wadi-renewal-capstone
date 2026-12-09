"""Streamlit results dashboard for the Wadi renewal capstone.

    uv run python -m capstone.dashboard            # committed results in reports/
    uv run python -m capstone.dashboard runs/xyz   # a what-if run

Reads <run>/dashboard_data.json written by capstone.run_all. A home page maps every
requirement of the AE-201 capstone guideline (quoted word for word) to what this project
did, then one page per requirement shows the evidence. Capacity and threshold changes are
recomputed live with the project's own functions (capstone.threshold, capstone.slices), so
the numbers match run_all exactly. A different split or fold count needs retraining: the
validation page can start that run (it calls capstone.run_all).
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve

from capstone.dashboard import DATA_NAME, ROOT
from capstone.slices import full_slice_report, per_plan_capacity_calls
from capstone.threshold import evaluate_calls

# ============================================================================ look
S1, S2, S3, S4 = "#9887ef", "#e76624", "#00a888", "#d28e05"   # categorical order, validated on the dark surface
MUTED, TEXT, TEXT2, GRID, AXIS = "#4a4166", "#ede9fe", "#b4acd2", "#2a2340", "#4a4166"
SURFACE, GOOD = "#161127", "#34d399"
FONT = '"IBM Plex Sans Arabic", "Segoe UI", Tahoma, system-ui, sans-serif'

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], button, input, select, textarea,
.stMarkdown, [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"], [data-testid="stExpander"] summary {
  font-family: "IBM Plex Sans Arabic", "Segoe UI", Tahoma, system-ui, sans-serif !important;
}
html { font-size: 17px; }
[data-testid="stAppViewContainer"] {
  background: radial-gradient(1100px 600px at 85% -10%, rgba(139,92,246,.22), transparent 60%),
              radial-gradient(900px 500px at 0% 30%, rgba(192,38,211,.10), transparent 60%), #0d0a1a;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #151026 0%, #110d20 100%); border-inline-end: 1px solid #2c2446; }
[data-testid="stMainBlockContainer"] { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1180px; }
.stMarkdown p, .stMarkdown li { font-size: 1.06rem; line-height: 1.85; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-size: 1rem; font-weight: 600; color: #c4b5fd; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 1.02rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: 6px 8px; border-radius: 10px; transition: background .15s; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(139,92,246,.12); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: rgba(139,92,246,.22); }
[data-testid="stWidgetLabel"] p { font-size: 1rem; }
[data-testid="stExpander"] summary p { font-size: 1.02rem; font-weight: 600; }
.stButton button { border-radius: 12px; border: 1px solid #3a2f5c; background: #1d1733; transition: all .15s; }
.stButton button:hover { border-color: #8b5cf6; color: #ddd6fe; background: #251c42; box-shadow: 0 0 0 3px rgba(139,92,246,.18); }
.stButton button p { font-size: 1rem; font-weight: 600; }
.stButton button[kind="primary"] { background: linear-gradient(120deg, #7c3aed, #a855f7); border: none; color: #fff; }

.banner { background: linear-gradient(125deg, #2e1065 0%, #5b21b6 45%, #9333ea 80%, #c026d3 100%); color: #fff;
  border-radius: 24px; padding: 32px 36px; margin-bottom: 22px; position: relative; overflow: hidden;
  box-shadow: 0 20px 50px -20px rgba(147,51,234,.65), inset 0 1px 0 rgba(255,255,255,.12); }
.banner::after { content: ""; position: absolute; width: 380px; height: 380px; border-radius: 50%; inset-inline-end: -120px; top: -180px;
  background: radial-gradient(circle, rgba(255,255,255,.18), transparent 65%); }
.banner .kicker { font-size: .95rem; opacity: .85; margin-bottom: 6px; letter-spacing: .02em; }
.banner h1 { color: #fff; font-size: 2.15rem; line-height: 1.35; margin: 0 0 10px; font-weight: 700; padding: 0; }
.banner p { font-size: 1.15rem; line-height: 1.8; margin: 0; opacity: .96; }
.banner b { color: #fde68a; }

.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 6px 0 12px; }
.kpi { background: linear-gradient(160deg, #1d1733, #161127); border: 1px solid #2c2446; border-radius: 18px; padding: 18px 20px;
  box-shadow: 0 10px 24px -16px rgba(0,0,0,.8); }
.kpi .lbl { font-size: .98rem; color: #b4acd2; font-weight: 500; }
.kpi .val { font-size: clamp(1.7rem, 2.35vw, 2.5rem); white-space: nowrap; font-weight: 700; color: #f5f3ff; line-height: 1.25; margin-top: 4px; unicode-bidi: plaintext; }
.kpi .sub { font-size: .92rem; color: #a59cc6; margin-top: 4px; line-height: 1.6; }
.kpi.main { background: linear-gradient(150deg, rgba(139,92,246,.35), rgba(29,23,51,.9) 70%); border-color: #6d4fd1; }
.kpi.main .val { background: linear-gradient(90deg, #e9d5ff, #c4b5fd); -webkit-background-clip: text; background-clip: text; color: transparent; }

.sec { font-size: 1.45rem; font-weight: 700; color: #f5f3ff; margin: 28px 0 12px; }
.sec small { font-size: .95rem; font-weight: 500; color: #a59cc6; margin-inline-start: 8px; }

.req-card { background: linear-gradient(160deg, #1d1733, #151024); border: 1px solid #2c2446; border-radius: 18px; padding: 16px 18px 10px;
  min-height: 200px; margin-bottom: 6px; transition: border-color .2s, transform .2s; }
.req-card:hover { border-color: #7c5ce0; transform: translateY(-2px); }
.req-card .top { display: flex; align-items: center; gap: 10px; }
.num { flex: none; width: 38px; height: 38px; border-radius: 50%; background: linear-gradient(135deg, #7c3aed, #c026d3); color: #fff; display: grid;
  place-items: center; font-weight: 700; font-size: 1.05rem; box-shadow: 0 6px 16px -6px rgba(168,85,247,.8); }
.req-card .t { font-size: 1.12rem; font-weight: 700; color: #f5f3ff; line-height: 1.4; }
.req-card .en { font-size: .85rem; color: #8f86b0; }
.req-card .w { font-size: .82rem; color: #c4b5fd; font-weight: 600; }
.req-card .res { font-size: .98rem; color: #d9d4ee; margin-top: 10px; line-height: 1.7; }
.done { display: inline-block; background: rgba(52,211,153,.14); color: #6ee7b7; font-weight: 700; font-size: .85rem; border-radius: 999px; padding: 2px 10px; }

.page-head { display: flex; align-items: center; gap: 14px; margin: 4px 0 14px; }
.page-head .num { width: 54px; height: 54px; font-size: 1.4rem; }
.page-head h1 { font-size: 2rem; margin: 0; padding: 0; text-align: start; color: #f5f3ff; font-weight: 700; line-height: 1.3; }
.page-head .en { font-size: 1rem; color: #a59cc6; }

.pdf { background: rgba(139,92,246,.08); border: 1px solid #33295a; border-inline-start: 6px solid #a855f7; border-radius: 14px;
  padding: 16px 20px; margin: 0 0 18px; }
.pdf .lbl { font-size: .9rem; font-weight: 700; color: #c4b5fd; margin-bottom: 6px; }
.pdf .quote { direction: ltr; text-align: left; font-size: 1.08rem; line-height: 1.75; color: #ede9fe; font-style: italic; }
.pdf .tr { font-size: 1.04rem; line-height: 1.85; color: #cfc8e8; margin-top: 8px; }

table.chk, table.t { width: 100%; border-collapse: separate; border-spacing: 0; background: #161127; border: 1px solid #2c2446; border-radius: 16px; overflow: hidden; margin: 6px 0 14px; }
table.chk th, table.t th { background: #1f1838; color: #c4b5fd; font-size: .95rem; font-weight: 600; padding: 11px 14px; text-align: start; border: none; }
table.chk td { padding: 12px 14px; border: none; border-top: 1px solid #261f3d; font-size: 1.02rem; line-height: 1.75; vertical-align: top; text-align: start; color: #e4dff5; }
table.chk td.item { font-weight: 600; color: #f5f3ff; width: 28%; }
table.chk td.ok { width: 56px; text-align: center; font-size: 1.25rem; }
table.t td { padding: 10px 12px; border: none; border-top: 1px solid #261f3d; font-size: 1rem; text-align: start; color: #e4dff5; }
table.t td.n, table.t th.n { text-align: end; font-variant-numeric: tabular-nums; direction: ltr; }
table.t tr.hl td { background: rgba(139,92,246,.18); font-weight: 700; color: #fff; }
.stMarkdown code { background: rgba(139,92,246,.18) !important; color: #e9d5ff !important; border-radius: 6px; padding: 1px 6px; }

.callout { border-radius: 14px; padding: 15px 18px; margin: 10px 0; font-size: 1.05rem; line-height: 1.85; color: #ede9fe; }
.callout.info { background: rgba(139,92,246,.12); border: 1px solid #3d3170; }
.callout.bad { background: rgba(239,68,68,.12); border: 1px solid #6b2a35; }
.callout.good { background: rgba(52,211,153,.10); border: 1px solid #1f5c4a; }
.callout.warn { background: rgba(245,158,11,.12); border: 1px solid #6b5220; }
.chart-title { font-size: 1.15rem; font-weight: 700; color: #f5f3ff; margin: 18px 0 2px; }
.chart-note { font-size: .98rem; color: #a59cc6; margin: 0 0 6px; line-height: 1.7; }
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { background: #161127; border: 1px solid #2c2446; border-radius: 16px; padding: 0; overflow: hidden; }
.vega-embed { direction: ltr; }
pre, code { direction: ltr; unicode-bidi: isolate; }
@media (max-width: 900px) { .kpis { grid-template-columns: 1fr 1fr; } }
</style>
"""
RTL_CSS = """
<style>
[data-testid="stMainBlockContainer"] { direction: rtl; text-align: right; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] { direction: rtl; text-align: right; }
[data-testid="stMainBlockContainer"] .vega-embed, [data-testid="stCode"] { direction: ltr; text-align: left; }
[data-baseweb="slider"] { direction: ltr; }
</style>
"""

LANG = "ar"


def L(ar: str, en: str) -> str:
    return ar if LANG == "ar" else en


def _half_up(v: float, d: int) -> str:
    """Round half away from zero (49.25 -> 49.3), as in the README."""
    return str(Decimal(repr(round(float(v), 10))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def pct(v: float, d: int = 1) -> str:
    return _half_up(v * 100, d) + "%"


def num(v: float, d: int = 3) -> str:
    return _half_up(v, d)


def integer(v: float) -> str:
    return f"{v:,.0f}"


def signed(v: float, d: int = 4) -> str:
    return ("+" if v > 0 else "−" if v < 0 else "") + _half_up(abs(v), d)


def iso(s) -> str:
    """Keep numbers, dates and code intact inside Arabic text."""
    return f'<span style="white-space:nowrap">\u2068{s}\u2069</span>'


def sar(v: float) -> str:
    return iso(f"{v:,.0f}") + " ريال" if LANG == "ar" else f"SAR {v:,.0f}"


def md(text: str) -> None:
    st.markdown(text, unsafe_allow_html=True)


def callout(kind: str, text: str) -> None:
    md(f'<div class="callout {kind}">{text}</div>')


def kpis(items: list[tuple[str, str, str]], main_first: bool = False) -> None:
    md('<div class="kpis">' + "".join(
        f'<div class="kpi{" main" if main_first and i == 0 else ""}"><div class="lbl">{a}</div>'
        f'<div class="val">{b}</div><div class="sub">{c}</div></div>' for i, (a, b, c) in enumerate(items)) + "</div>")


def checklist(rows: list[tuple[str, str]]) -> None:
    head = f'<tr><th>{L("البند المطلوب في الملف", "Item asked for in the guideline")}</th><th>{L("وش سوينا", "What this project did")}</th><th></th></tr>'
    body = "".join(f'<tr><td class="item">{a}</td><td>{b}</td><td class="ok">✅</td></tr>' for a, b in rows)
    md(f'<table class="chk">{head}{body}</table>')


def html_table(df: pd.DataFrame, numeric: set[str], highlight: int | None = None) -> None:
    head = "".join(f'<th class="{"n" if c in numeric else ""}">{html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        cells = "".join(f'<td class="{"n" if c in numeric else ""}">{html.escape(str(r[c]))}</td>' for c in df.columns)
        rows.append(f'<tr class="{"hl" if i == highlight else ""}">{cells}</tr>')
    md(f'<table class="t"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>')


def chart_title(title: str, note: str = "") -> None:
    md(f'<div class="chart-title">{title}</div>' + (f'<div class="chart-note">{note}</div>' if note else ""))


def chart(c, height: int = 360) -> None:
    c = (
        c.properties(height=height)
        .configure(background="transparent", padding={"left": 14, "right": 22, "top": 14, "bottom": 10})
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelColor=TEXT2, titleColor=TEXT2,
                        labelFontSize=14, titleFontSize=14, titleFontWeight=600, labelFont=FONT, titleFont=FONT,
                        labelLimit=320, titlePadding=12, labelPadding=6)
        .configure_legend(orient="top", labelColor=TEXT, labelFont=FONT, labelFontSize=14, title=None,
                          symbolSize=160, symbolStrokeWidth=3, columnPadding=18)
        .configure_text(font=FONT, fontSize=14)
    )
    st.altair_chart(c, use_container_width=True, theme=None)


# ============================================================================ data
def run_dirs() -> list[Path]:
    dirs = [ROOT / "reports"]
    runs = ROOT / "runs"
    if runs.exists():
        dirs += sorted((p for p in runs.iterdir() if (p / DATA_NAME).exists()), key=lambda p: p.stat().st_mtime, reverse=True)
    return [d for d in dirs if (d / DATA_NAME).exists()]


@st.cache_data(show_spinner=False)
def load(path: str, mtime: float) -> dict:
    P = json.loads(Path(path).read_text(encoding="utf-8"))
    P["oof_df"] = pd.DataFrame(P["oof"])
    P["test_df"] = pd.DataFrame(P["test"])
    return P


def cli_run() -> Path | None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=None)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args.run


def ev(y: np.ndarray, called: np.ndarray) -> dict:
    """capstone.threshold.evaluate_calls plus the row count."""
    return {**evaluate_calls(y, called), "n": len(y)}


# ============================================================================ setup
st.set_page_config(page_title="Wadi capstone", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.session_state.setdefault("lang", "en")
LANG = st.session_state["lang"]
md(CSS)

dirs = run_dirs()
if not dirs:
    st.error("No results yet. Run `uv run python -m capstone.run_all` first.")
    st.stop()
if "_pending_run" in st.session_state:          # set by the retrain button on the previous run
    st.session_state.run_dir = st.session_state.pop("_pending_run")
    st.session_state._defaults_for = None
if "run_dir" not in st.session_state:
    start = cli_run()
    st.session_state.run_dir = str((ROOT / start).resolve() if start and not start.is_absolute() else (start or dirs[0]))

PAGES = ["home"] + [f"r{i}" for i in range(1, 10)] + ["submit"]
REQ = {  # number: (Arabic title, official English title, rubric criterion, guideline text, verbatim)
    1: ("تأطير المهمة", "Frame the task", "Framing and baseline · 15%",
        "Define the decision, target, prediction unit, prediction moment, eligible population, costs and excluded columns."),
    2: ("خطوط الأساس", "Establish baselines", "Framing and baseline · 15%",
        "Evaluate a majority-class or no-action baseline and a simple rule using the validation rows."),
    3: ("التجهيز والتحقق", "Prepare and validate", "Pipeline and validation · 25%",
        "Build a pipeline with imputation, encoding and scaling where appropriate. Fit only on training data. Justify random, grouped or chronological validation. Reserve a test block for one final evaluation."),
    4: ("فحص التسريب", "Audit leakage", "Leakage audit · 20%",
        "Identify each leakage issue, explain how it was detected, and measure the score before and after removal."),
    5: ("تدريب ومقارنة الموديلات", "Train and compare models", "Pipeline and validation · 25%",
        "Compare the baseline, a regularised linear model and gradient-boosted trees using consistent validation splits. Report the mean and spread across folds."),
    6: ("التقييم واختيار الـ threshold", "Evaluate and set a threshold", "Metrics, threshold and error analysis · 25%",
        "Include precision-recall and calibration plots. Use decision costs to select an operating threshold; report coverage and expected cost or saving."),
    7: ("تحليل الأخطاء", "Analyse errors", "Metrics, threshold and error analysis · 25%",
        "Report results for at least three slices, with counts and relevant error measures. Investigate the weakest slice, test one change, and report its effect on every slice."),
    8: ("المقارنة مع عدم اليقين", "Compare with uncertainty", "Comparison and reproducibility · 15%",
        "Compare models on matched rows, using a 95% confidence interval and a predefined minimum worthwhile effect. State whether the challenger should be adopted."),
    9: ("الاستخدام المسؤول وإعادة الإنتاج", "Responsible use and reproducibility", "Comparison and reproducibility · 15%",
        "Explain harms from missed cases and false alarms, omit unnecessary data, state validation limitations, and provide a fixed seed, environment lock file and rerun commands."),
}
REQ_AR = {
    1: "حدد القرار، والهدف، ووحدة التنبؤ، ولحظة التنبؤ، والمجتمع المؤهل، والتكاليف، والأعمدة المستبعدة.",
    2: "قيّم baseline للفئة الأكثر أو «بدون أي إجراء»، وقاعدة بسيطة، على صفوف التحقق.",
    3: "ابنِ pipeline فيه تعبئة القيم الناقصة والترميز وتوحيد المقياس حسب الحاجة. درّبه على بيانات التدريب بس. برّر نوع التحقق (عشوائي أو مجموعات أو زمني). واحجز فترة اختبار لتقييم نهائي واحد.",
    4: "حدد كل مشكلة تسريب، واشرح كيف اكتشفتها، وقِس الدرجة قبل الحذف وبعده.",
    5: "قارن الـ baseline وموديل خطي منتظم (regularised) و gradient-boosted trees على نفس تقسيمات التحقق. واذكر المتوسط والانتشار عبر الـ folds.",
    6: "ارسم precision-recall و calibration. استخدم تكاليف القرار لاختيار threshold التشغيل، واذكر التغطية والتكلفة أو التوفير المتوقع.",
    7: "اعرض النتائج لثلاث شرائح على الأقل مع الأعداد ومقاييس الخطأ. ادرس أضعف شريحة، وجرّب تغيير واحد، واعرض أثره على كل الشرائح.",
    8: "قارن الموديلات على نفس الصفوف بفترة ثقة 95% وحد أدنى للتحسن محدد مسبقاً، وقل هل نعتمد المنافس أو لا.",
    9: "اشرح ضرر الحالات اللي تفوتنا والإنذارات الكاذبة، واستبعد البيانات غير الضرورية، واذكر حدود التحقق، ووفّر seed ثابت وملف قفل للبيئة وأوامر إعادة التشغيل.",
}


PAGE_ICONS = {1: "🎯", 2: "📏", 3: "🧪", 4: "🔍", 5: "🏆", 6: "🎚️", 7: "🔬", 8: "⚖️", 9: "🛡️"}


def page_label(p: str) -> str:
    if p == "home":
        return L("🏠  الصفحة الرئيسية", "🏠  Home")
    if p == "submit":
        return L("📦  التسليم والتقييم", "📦  Submission and grading")
    n = int(p[1:])
    return f"{PAGE_ICONS[n]}  " + (REQ[n][0] if LANG == "ar" else REQ[n][1])


def go(p: str) -> None:
    st.session_state.page = p


if LANG == "ar":
    md(RTL_CSS)
with st.sidebar:
    st.session_state.setdefault("page", "home")
    st.radio(L("الصفحات", "Pages"), PAGES, key="page", format_func=page_label)

_data_file = Path(st.session_state.run_dir) / DATA_NAME
P = load(str(_data_file), _data_file.stat().st_mtime)
C, D, SET = P["costs"], P["data"], P["settings"]
O, TB = P["oof_df"], P["test_df"]
SAVE = C["save_rate"] * C["lapse"]
is_official_run = Path(st.session_state.run_dir).resolve() == (ROOT / "reports").resolve()

# decision settings live outside widget keys so they survive page changes
if st.session_state.get("_defaults_for") != st.session_state.run_dir:
    st.session_state.cap = int(round(SET["capacity"] * 100))
    st.session_state.mode = "manual" if SET.get("fixed_threshold") is not None else "auto"
    st.session_state.thr = float(SET["fixed_threshold"] or P["threshold"]["chosen_threshold"])
    st.session_state._defaults_for = st.session_state.run_dir


def reset() -> None:
    st.session_state._defaults_for = None


with st.sidebar:
    st.divider()
    # labels must not depend on the language: Streamlit matches a selectbox value by its label
    label_of = lambda d: "reports/  ✓ official" if Path(d).resolve() == (ROOT / "reports").resolve() else f"runs/{Path(d).name}"
    options = [str(d) for d in dirs]
    if st.session_state.run_dir not in options:
        options.insert(0, st.session_state.run_dir)
    st.selectbox(L("النتائج المعروضة", "Results shown"), options, key="run_dir", format_func=label_of)
    st.divider()
    # LANG was read from session state at the top, so the switch can sit at the bottom
    st.radio("Language · اللغة", ["en", "ar"], key="lang", horizontal=True,
             format_func=lambda v: "العربية" if v == "ar" else "English")

# ============================================================================ live policy
capacity = st.session_state.cap / 100
cap_thr = float(np.quantile(O["proba"], 1 - capacity))
p_star = max(C["breakeven"], cap_thr) if st.session_state.mode == "auto" else float(st.session_state.thr)
default_mode = "manual" if SET.get("fixed_threshold") is not None else "auto"
is_default = (st.session_state.mode == default_mode and abs(capacity - SET["capacity"]) < 1e-9
              and (default_mode == "auto" or abs(p_star - SET["fixed_threshold"]) < 1e-9))

y_dev, y_test = O["y_true"].to_numpy(), TB["y_true"].to_numpy()
dev_called, test_called = O["proba"].to_numpy() >= p_star, TB["proba"].to_numpy() >= p_star
rule_dev = O["visits_last_30d"].to_numpy() <= C["rule_visits"]
rule_test = TB["visits_last_30d"].to_numpy() <= C["rule_visits"]
dev_pol, test_pol = ev(y_dev, dev_called), ev(y_test, test_called)
rule_dev_pol, rule_test_pol = ev(y_dev, rule_dev), ev(y_test, rule_test)
none_dev, none_test = ev(y_dev, np.zeros_like(dev_called)), ev(y_test, np.zeros_like(test_called))
cv = pd.DataFrame(P["cv"])
cmp = P["comparison"]
MODEL_NAMES = {"logistic_regression": "Logistic regression", "gradient_boosted_trees": "Gradient-boosted trees",
               "card_rule_low_visits": "Card rule (visits ≤ 3)", "majority_no_action": "Majority / no action"}
MODEL_COLORS = {"logistic_regression": S1, "gradient_boosted_trees": S2, "card_rule_low_visits": S3, "majority_no_action": S4}
stats = (cv.groupby("candidate").agg(ap=("average_precision", "mean"), sd=("average_precision", "std"),
                                     auc=("roc_auc", "mean"), aucsd=("roc_auc", "std")).loc[list(MODEL_NAMES)].reset_index())
N_SLICES = len(full_slice_report(O, dev_called)) - 1


def whatif_banner() -> None:
    if is_default and is_official_run:
        return
    msg = []
    if not is_official_run:
        msg.append(L(f"تشوف نتائج تشغيل تجريبي: <b>{iso(Path(st.session_state.run_dir).name)}</b>.",
                     f"You are viewing a what-if run: <b>{Path(st.session_state.run_dir).name}</b>."))
    if not is_default:
        msg.append(L(f"الإعدادات متغيرة (capacity {iso(pct(capacity, 0))}، threshold {iso(num(p_star))}). الأرقام الرسمية بالإعدادات الأصلية.",
                     f"What-if: settings changed (capacity {pct(capacity, 0)}, threshold {num(p_star)}). Official numbers use the original settings."))
    c1, c2 = st.columns([5, 1.3], vertical_alignment="center")
    with c1:
        callout("warn", "⚠️ " + " ".join(msg))
    with c2:
        if not is_default:
            st.button(L("رجوع للأصل", "Reset"), on_click=reset, use_container_width=True, key=f"reset_{st.session_state.page}")


def head(n: int) -> None:
    ar, en, crit, text = REQ[n]
    md(f'<div class="page-head"><div class="num">{n}</div><div><h1>{ar if LANG == "ar" else en}</h1>'
       f'<div class="en">{L(f"Requirement {n} · {en} · {crit}", f"Requirement {n} · {crit}")}</div></div></div>')
    md(f'<div class="pdf"><div class="lbl">📄 {L("المطلوب في ملف الإرشادات (نص حرفي)", "What the guideline asks (verbatim)")}</div>'
       f'<div class="quote">“{text}”</div>' + (f'<div class="tr">{REQ_AR[n]}</div>' if LANG == "ar" else "") + "</div>")


def sec(title: str, small: str = "") -> None:
    md(f'<div class="sec">{title}' + (f"<small>{small}</small>" if small else "") + "</div>")


# ============================================================================ pages
def page_home() -> None:
    gain = test_pol["net_value_sar"] / rule_test_pol["net_value_sar"] if rule_test_pol["net_value_sar"] else 0
    md('<div class="banner">'
       f'<div class="kicker">{L("مشروع التخرج AE-201 · الخيار A: أندية وادي للياقة", "AE-201 capstone · Option A: Wadi Fitness Clubs")}</div>'
       f'<h1>{L("مين من الأعضاء ما راح يجدد اشتراكه؟ ومين نتصل فيه؟", "Which members will not renew, and who should we call?")}</h1>'
       + L(f"<p>الموديل يرتب الأعضاء حسب خطر عدم التجديد، ونتصل بالأعلى خطراً. على فترة الاختبار اللي ما شافها أبداً وفّر "
           f"<b>{sar(test_pol['net_value_sar'])}</b>، يعني <b>{iso(_half_up(gain, 1))}×</b> القاعدة البسيطة.</p>",
           f"<p>The model ranks members by risk of not renewing and the team calls the riskiest. "
           f"On the test block it never saw, that saves <b>{sar(test_pol['net_value_sar'])}</b>, <b>{_half_up(gain, 1)}×</b> the simple rule.</p>")
       + "</div>")
    whatif_banner()
    kpis([
        (L("صافي التوفير المتوقع (اختبار)", "Expected net saving (test)"), sar(test_pol["net_value_sar"]),
         L(f"القاعدة البسيطة: {sar(rule_test_pol['net_value_sar'])}", f"simple rule: {sar(rule_test_pol['net_value_sar'])}")),
        (L("عدد الاتصالات", "Calls made"), integer(test_pol["n_called"]),
         L(f"{iso(pct(test_pol['coverage']))} من {iso(integer(test_pol['n']))} عضوية", f"{pct(test_pol['coverage'])} of {integer(test_pol['n'])} memberships")),
        (L("التقطنا من اللي ما جددوا", "Lapsers caught"), pct(test_pol["recall_of_lapsers"]),
         L(f"{iso(integer(y_test[test_called].sum()))} من {iso(integer(y_test.sum()))} عضو", f"{integer(y_test[test_called].sum())} of {integer(y_test.sum())} members")),
        (L("الموديل المعتمد", "Model used"), "LogReg",
         L(f"AP {iso(num(cmp['test_ap_logistic_regression']))} مقابل {iso(num(D['test_rate']))} عشوائي", f"AP {num(cmp['test_ap_logistic_regression'])} vs {num(D['test_rate'])} at random")),
    ], main_first=True)

    sec(L("المتطلبات التسعة من الملف", "The nine requirements from the guideline"),
        L("كلها منفذة. اضغط على أي متطلب تشوف التفاصيل.", "All done. Open any requirement for the evidence."))
    best = stats.set_index("candidate")
    results = {
        1: L(f"القرار: نتصل أو لا · الهدف lapsed · {iso(integer(D['rows']))} عضوية · الاتصال {iso(int(C['call']))} ريال مقابل خسارة {iso(int(C['lapse']))}",
             f"Call or not · target lapsed · {integer(D['rows'])} memberships · SAR {int(C['call'])} call vs SAR {int(C['lapse'])} lapse"),
        2: L(f"بدون اتصال: 0 ريال · القاعدة: {sar(rule_dev_pol['net_value_sar'])} · الموديل: {sar(dev_pol['net_value_sar'])}",
             f"No action SAR 0 · rule {sar(rule_dev_pol['net_value_sar'])} · model {sar(dev_pol['net_value_sar'])}"),
        3: L(f"تحقق زمني بـ {iso(SET['folds'])} folds · فترة اختبار من {iso(D['test_start'])} تنفتح مرة وحدة",
             f"Chronological, {SET['folds']} folds · test block from {D['test_start']}, opened once"),
        4: L(f"عمودين مسربين انحذفوا · AP نزل من 1.000 (غش) إلى {iso(num(P['leakage']['scores'][-1]['mean_ap']))}",
             f"Two leaks removed · AP from 1.000 (cheating) to {num(P['leakage']['scores'][-1]['mean_ap'])}"),
        5: L(f"Logistic {iso(num(best.loc['logistic_regression', 'ap']))} ± {iso(num(best.loc['logistic_regression', 'sd']))} يتفوق على boosting {iso(num(best.loc['gradient_boosted_trees', 'ap']))}",
             f"Logistic {num(best.loc['logistic_regression', 'ap'])} ± {num(best.loc['logistic_regression', 'sd'])} beats boosting {num(best.loc['gradient_boosted_trees', 'ap'])}"),
        6: L(f"threshold = {iso(num(p_star))} · تغطية {iso(pct(dev_pol['coverage'], 0))} · توفير {sar(test_pol['net_value_sar'])} على الاختبار",
             f"threshold = {num(p_star)} · coverage {pct(dev_pol['coverage'], 0)} · saves {sar(test_pol['net_value_sar'])} on test"),
        7: L(f"{iso(N_SLICES)} شريحة (خطة، مدة، نادي) · الأضعف: الشهري · جربنا threshold لكل خطة",
             f"{N_SLICES} slices (plan, tenure, club) · weakest: monthly · per-plan threshold tested"),
        8: L(f"فترة الثقة [{iso(signed(cmp['ci_low'], 3))}, {iso(signed(cmp['ci_high'], 3))}] تحت الصفر · ما نعتمد المنافس",
             f"95% CI [{signed(cmp['ci_low'], 3)}, {signed(cmp['ci_high'], 3)}] below zero · challenger not adopted"),
        9: L("الضرر من الجهتين · حذف غير الضروري · 5 حدود · seed 201 + uv.lock + أوامر",
             "Harms both ways · data minimised · 5 limits · seed 201 + uv.lock + commands"),
    }
    for row in range(3):
        cols = st.columns(3, gap="medium")
        for j, col in enumerate(cols):
            n = row * 3 + j + 1
            ar, en, crit, _ = REQ[n]
            with col:
                md(f'<div class="req-card"><div class="top"><div class="num">{n}</div><div><div class="t">{ar if LANG == "ar" else en}</div>'
                   f'<div class="en">{en if LANG == "ar" else ""}</div></div></div>'
                   f'<div style="margin-top:8px"><span class="done">✓ {L("منفذ", "Done")}</span> <span class="w">{crit}</span></div>'
                   f'<div class="res">{results[n]}</div></div>')
                st.button(L("افتح التفاصيل ←", "Open →"), key=f"open{n}", on_click=go, args=(f"r{n}",), use_container_width=True)

    sec(L("متطلبات التسليم من الملف", "Submission checklist from the guideline"))
    submission_table()
    st.button(L("التسليم وتوزيع الدرجات والدفاع ←", "Submission, grading and defence →"), on_click=go, args=("submit",))


def submission_table() -> None:
    rows = [
        (L("مستودع GitHub عام (public)", "Public GitHub repository"), L("جاهز محلياً. باقي ترفعه وتخليه public.", "Ready locally; still to be pushed and made public."), False),
        (L("سكربتات تشتغل", "Runnable scripts"), L("<code>uv run python -m capstone.run_all</code> يطلع كل النتائج", "<code>uv run python -m capstone.run_all</code> produces every result"), True),
        (L("ملف قفل للمكتبات", "Dependency lock file"), "<code>uv.lock</code> + <code>.python-version</code> (3.11)", True),
        (L("seed ثابت", "Fixed seed"), L("<code>SEED = 201</code> في كل مكان فيه عشوائية", "<code>SEED = 201</code> wherever randomness appears"), True),
        (L("README حسب القالب الرسمي", "README from the official template"), L("README كامل بـ 10 أقسام. باقي نطابقه مع القالب الرسمي لما يوصل.", "Complete 10-section README; to be matched to the official template once received."), False),
        (L("إعادة الإنتاج من نسخة نظيفة", "Reproducible from a clean clone"), L("تم التحقق: نسخة نظيفة تطلع نفس الجداول حرفياً", "Verified: a clean clone reproduces the tables byte for byte"), True),
        (L("سجل التشغيل وتاريخ الـ commits", "Run logs and commit history"), L("<code>reports/run_log.txt</code> + commit منفصل لكل خطوة", "<code>reports/run_log.txt</code> + one commit per step"), True),
    ]
    head = f'<tr><th>{L("البند", "Item")}</th><th>{L("الحالة", "Status")}</th><th></th></tr>'
    body = "".join(f'<tr><td class="item">{a}</td><td>{b}</td><td class="ok">{"✅" if ok else "⏳"}</td></tr>' for a, b, ok in rows)
    md(f'<table class="chk">{head}{body}</table>')


def policy_df(items, with_rows=False, ap=None) -> pd.DataFrame:
    out = []
    for i, (name, pol) in enumerate(items):
        row = {L("السياسة", "Policy"): name}
        if with_rows:
            row[L("الصفوف", "Rows")] = integer(pol["n"])
        if ap is not None:
            row["AP"] = num(ap[i])
        row.update({L("اتصالات", "Calls"): integer(pol["n_called"]), L("التغطية", "Coverage"): pct(pol["coverage"]),
                    "Recall": pct(pol["recall_of_lapsers"]), L("إنذارات كاذبة", "False alarms"): integer(pol["false_alarms"]),
                    L("صافي القيمة (ريال)", "Net value (SAR)"): integer(pol["net_value_sar"])})
        out.append(row)
    return pd.DataFrame(out)


def page_r1() -> None:
    head(1)
    checklist([
        (L("القرار", "Decision"), L("قبل نهاية الاشتراك: نتصل بالعضو بعرض استبقاء، أو لا نتصل.", "Before a membership ends: call the member with a retention offer, or not.")),
        (L("الهدف (target)", "Target"), L("<code>lapsed</code> = 1 لو العضو ما جدد.", "<code>lapsed</code> = 1 if the member did not renew.")),
        (L("وحدة التنبؤ", "Prediction unit"), L("عضوية وحدة قريبة من نهايتها (صف واحد).", "One membership approaching its end (one row).")),
        (L("لحظة التنبؤ", "Prediction moment"), L("قبل <code>period_end</code> مباشرة، بالمعلومات المتوفرة وقتها بس.", "Just before <code>period_end</code>, using only what is known then.")),
        (L("المجتمع المؤهل", "Eligible population"), L(f"كل العضويات اللي تنتهي: {iso(integer(D['rows']))} صف و {iso(integer(D['members']))} عضو، بدون استبعاد.", f"Every expiring membership: {integer(D['rows'])} rows, {integer(D['members'])} members, none excluded.")),
        (L("التكاليف", "Costs"), L(f"الاتصال {iso(int(C['call']))} ريال وينجح مرة من 4، وعدم التجديد يخسرنا {iso(int(C['lapse']))} ريال. نقدر نتصل بـ {iso(pct(SET['capacity'], 0))} من العضويات.",
                                   f"A call costs SAR {int(C['call'])} and works 1 time in 4; a lapse costs SAR {int(C['lapse'])}. The team can call {pct(SET['capacity'], 0)} of memberships.")),
        (L("الأعمدة المستبعدة", "Excluded columns"), L("<code>row_id</code> و <code>member_id</code> (معرّفات) · <code>period_end</code> (للتقسيم بس) · <code>exit_survey_score</code> و <code>member_lapse_rate</code> (تسريب، المتطلب 4).",
                                                    "<code>row_id</code>, <code>member_id</code> (identifiers) · <code>period_end</code> (split only) · <code>exit_survey_score</code>, <code>member_lapse_rate</code> (leakage, requirement 4).")),
    ])
    chart_title(L("كيف قسمنا البيانات حسب الزمن", "How the data is split in time"),
                L("فترة التطوير لكل القرارات، وفترة الاختبار تنفتح مرة وحدة في النهاية.", "The dev period drives every decision; the test block is opened once at the end."))
    split = pd.DataFrame([
        {"part": L("فترة التطوير", "Dev period"), "start": D["dev_start"], "end": D["dev_end"], "rows": D["dev_rows"], "rate": D["dev_rate"], "c": S1},
        {"part": L("فترة الاختبار", "Test block"), "start": D["test_start"], "end": D["test_end"], "rows": D["test_rows"], "rate": D["test_rate"], "c": S2},
    ])
    split["label"] = split.apply(lambda r: f'{integer(r["rows"])} rows · lapse {pct(r["rate"])}', axis=1)
    kpis([
        (L("فترة التطوير", "Dev period"), integer(D["dev_rows"]), f'{iso(D["dev_start"])} → {iso(D["dev_end"])}'),
        (L("عدم التجديد (تطوير)", "Lapse rate (dev)"), pct(D["dev_rate"]), ""),
        (L("فترة الاختبار", "Test block"), integer(D["test_rows"]), f'{iso(D["test_start"])} → {iso(D["test_end"])}'),
        (L("عدم التجديد (اختبار)", "Lapse rate (test)"), pct(D["test_rate"]), ""),
    ])
    base = alt.Chart(split).encode(y=alt.Y("part:N", title=None, sort=None))
    chart(base.mark_bar(height=40, cornerRadius=6).encode(
              x=alt.X("start:T", title=None, axis=alt.Axis(format="%Y-%m", tickCount={"interval": "month", "step": 3})), x2="end:T",
              color=alt.Color("c:N", scale=None),
              tooltip=[alt.Tooltip("part:N", title=""), alt.Tooltip("start:T", format="%Y-%m-%d"), alt.Tooltip("end:T", format="%Y-%m-%d"),
                       alt.Tooltip("rows:Q", format=",")]), 150)


def page_r2() -> None:
    head(2)
    ap_rule = average_precision_score(y_dev, rule_dev.astype(float))
    r = next(x for x in P["supporting"]["rule_exploration"] if x["rule"].endswith(f"<= {C['rule_visits']}"))
    checklist([
        (L("baseline بدون إجراء / الفئة الأكثر", "Majority-class / no-action baseline"),
         L(f"«لا نتصل بأحد»: صافي القيمة 0 ريال (نقطة المرجع)، و AP = {iso(num(y_dev.mean()))}.", f"“Call nobody”: SAR 0 net value (the reference point), AP = {num(y_dev.mean())}.")),
        (L("قاعدة بسيطة", "A simple rule"),
         L(f"نتصل لو الزيارات في آخر 30 يوم ≤ {iso(C['rule_visits'])}. هالمجموعة {iso(pct(r['share_flagged']))} من الأعضاء، ونسبة عدم تجديدهم {iso(pct(r['lapse_rate_flagged']))} مقابل {iso(pct(D['dev_rate']))} للكل.",
           f"Call if visits in the last 30 days ≤ {C['rule_visits']}. That group is {pct(r['share_flagged'])} of members and lapses at {pct(r['lapse_rate_flagged'])} vs {pct(D['dev_rate'])} overall.")),
        (L("على صفوف التحقق", "Using the validation rows"),
         L(f"الثلاث سياسات على نفس {iso(integer(dev_pol['n']))} صف تحقق (out-of-fold).", f"All three policies on the same {integer(dev_pol['n'])} out-of-fold validation rows.")),
    ])
    whatif_banner()
    kpis([
        (L("لا نتصل بأحد", "Call nobody"), sar(none_dev["net_value_sar"]), L("نقطة المرجع", "reference point")),
        (L("القاعدة البسيطة", "Simple rule"), sar(rule_dev_pol["net_value_sar"]), f"Recall {iso(pct(rule_dev_pol['recall_of_lapsers']))}"),
        (L("الموديل", "Model"), sar(dev_pol["net_value_sar"]), f"Recall {iso(pct(dev_pol['recall_of_lapsers']))}"),
        (L("الموديل مقابل القاعدة", "Model vs rule"), "×" + _half_up(dev_pol["net_value_sar"] / rule_dev_pol["net_value_sar"], 1), L("أضعاف القيمة", "times the value")),
    ])
    chart_title(L("صافي القيمة على صفوف التحقق", "Net value on the validation rows"))
    df = pd.DataFrame([
        {"policy": L("لا نتصل بأحد", "Call nobody"), "value": none_dev["net_value_sar"], "c": S4},
        {"policy": L("القاعدة البسيطة", "Simple rule"), "value": rule_dev_pol["net_value_sar"], "c": S3},
        {"policy": L("الموديل عند p*", "Model at p*"), "value": dev_pol["net_value_sar"], "c": S1},
    ])
    xmax = max(df["value"].max() * 1.18, 1)
    b = alt.Chart(df).encode(y=alt.Y("policy:N", sort=None, title=None),
                             x=alt.X("value:Q", title=L("ريال", "SAR"), axis=alt.Axis(format=",.0f"), scale=alt.Scale(domain=[0, xmax])))
    chart(b.mark_bar(height=34, cornerRadiusEnd=6).encode(color=alt.Color("c:N", scale=None), tooltip=[alt.Tooltip("policy:N", title=""), alt.Tooltip("value:Q", format=",.0f")])
          + b.mark_text(align="left", dx=8, color=TEXT, fontWeight=700, fontSize=15).encode(text=alt.Text("value:Q", format=",.0f")), 220)
    chart_title(L("الجدول الكامل", "Full table"))
    t = policy_df([(L("لا نتصل بأحد", "Call nobody"), none_dev), (L("القاعدة البسيطة", "Simple rule"), rule_dev_pol), (L("الموديل عند p*", "Model at p*"), dev_pol)],
                  ap=[float(y_dev.mean()), ap_rule, P["oof_ap"]])
    html_table(t, set(t.columns[1:]), highlight=2)


def page_r3() -> None:
    head(3)
    checklist([
        (L("pipeline فيه تعبئة القيم الناقصة", "Pipeline with imputation"), L("الأرقام بالوسيط، والفئات بالقيمة الأكثر تكراراً.", "Numbers by median, categories by most frequent value.")),
        (L("ترميز (encoding)", "Encoding"), L("one-hot للأعمدة الفئوية (النادي، الخطة، القناة، طريقة الدفع).", "One-hot for club, plan, channel and payment method.")),
        (L("توحيد المقياس (scaling)", "Scaling"), L("StandardScaler للأعمدة الرقمية في الموديل الخطي. الـ boosting ما يحتاجه.", "StandardScaler on numeric columns for the linear model; boosting does not need it.")),
        (L("التدريب على بيانات التدريب بس", "Fit only on training data"), L("كل التجهيز داخل Pipeline واحد يتدرب من جديد في كل fold على صفوف التدريب بس. وفيه اختبار يتأكد إن الأعمدة المسربة ما توصل للموديل.",
                                                                       "All preparation sits in one Pipeline refit on the training rows of each fold; a test checks no leaky column reaches a model.")),
        (L("تبرير نوع التحقق", "Justify the validation"), L(f"<b>زمني</b>: الاستخدام الحقيقي هو توقع الشهر الجاي من اللي قبله. وفيه {iso(integer(D['members']))} عضو يتكررون، فالتقسيم العشوائي يخلي الموديل يتعلم من المستقبل. والتقسيم على التواريخ مو على الصفوف، فما فيه يوم ينقسم بين التدريب والتحقق.",
                                                       f"<b>Chronological</b>: real use predicts next month from the past; {integer(D['members'])} members repeat, so a random split would learn from the future. Folds are cut on dates, so no day straddles train and validation.")),
        (L("فترة اختبار لتقييم نهائي واحد", "Test block for one final evaluation"), L(f"آخر {iso(integer(D['test_rows']))} صف ({iso(D['test_start'])} ← {iso(D['test_end'])}). انفتحت مرة وحدة بعد ما ثبتنا كل القرارات.",
                                                                                     f"The last {integer(D['test_rows'])} rows ({D['test_start']} → {D['test_end']}), opened once after every choice was fixed.")),
    ])
    chart_title(L(f"الـ {iso(SET['folds'])} folds: التدريب يكبر، والتحقق دايماً بعده", f"The {SET['folds']} folds: training grows, validation always comes after"))
    lr = cv[cv["candidate"] == "logistic_regression"]
    rows = []
    for _, f in lr.iterrows():
        name = f"Fold {f['fold']}"
        rows.append({"row": name, "part": L("تدريب", "Train"), "start": D["dev_start"], "end": f["train_end"], "n": f["n_train"]})
        rows.append({"row": name, "part": L("تحقق", "Validation"), "start": f["val_start"], "end": f["val_end"], "n": f["n_val"]})
    rows.append({"row": "Test", "part": L("اختبار نهائي", "Final test"), "start": D["test_start"], "end": D["test_end"], "n": D["test_rows"]})
    dom = [L("تدريب", "Train"), L("تحقق", "Validation"), L("اختبار نهائي", "Final test")]
    chart(alt.Chart(pd.DataFrame(rows)).mark_bar(height=22, cornerRadius=4).encode(
        y=alt.Y("row:N", sort=None, title=None),
        x=alt.X("start:T", title=None, axis=alt.Axis(format="%Y-%m", tickCount={"interval": "month", "step": 3})), x2="end:T",
        color=alt.Color("part:N", scale=alt.Scale(domain=dom, range=[S1, S2, S3])),
        tooltip=[alt.Tooltip("row:N", title=""), alt.Tooltip("part:N", title=""), alt.Tooltip("start:T", format="%Y-%m-%d"),
                 alt.Tooltip("end:T", format="%Y-%m-%d"), alt.Tooltip("n:Q", format=",", title="rows")]), 330)

    sec(L("🔁 جرّب تقسيم مختلف", "🔁 Try a different split"),
        L("يعيد تدريب كل شي (حوالي 30 ثانية) ويحفظه في runs/ بدون ما يلمس النتائج الرسمية.", "Retrains everything (about 30 s) into runs/, leaving the official results untouched."))
    whatif_banner()
    c1, c2, c3 = st.columns([1.2, 1, 1.2], vertical_alignment="bottom")
    with c1:
        ts = st.date_input(L("بداية فترة الاختبار", "Test block starts"), value=dt.date.fromisoformat(SET["test_start"]),
                           min_value=dt.date(2025, 6, 1), max_value=dt.date(2026, 6, 1))
    with c2:
        nf = st.number_input(L("عدد الـ folds", "Number of folds"), min_value=2, max_value=10, value=int(SET["folds"]), step=1)
    with c3:
        go_run = st.button(L("شغّل التدريب", "Run the pipeline"), type="primary", use_container_width=True)
    if go_run:
        out = ROOT / "runs" / f"test{ts.isoformat()}_folds{nf}_cap{st.session_state.cap}"
        with st.spinner(L("يتدرب الموديل…", "Training…")):
            res = subprocess.run([sys.executable, "-m", "capstone.run_all", "--test-start", ts.isoformat(), "--folds", str(nf),
                                  "--capacity", str(st.session_state.cap / 100), "--out-dir", str(out)],
                                 cwd=ROOT, capture_output=True, text=True)
        if res.returncode == 0:
            st.session_state._pending_run = str(out)
            st.rerun()
        st.error(L("فشل التشغيل:", "The run failed:"))
        st.code(res.stderr[-2000:])


def page_r4() -> None:
    head(4)
    L4 = P["leakage"]
    final = L4["scores"][-1]["mean_ap"]
    checklist([
        (L("تحديد كل مشكلة تسريب", "Identify each leakage issue"), L("لقينا عمودين: <code>exit_survey_score</code> و <code>member_lapse_rate</code>. وفحصنا باقي الأعمدة وما فيها شي مشبوه.",
                                                                  "Two columns: <code>exit_survey_score</code> and <code>member_lapse_rate</code>. Every other column was scanned; none is suspicious.")),
        (L("كيف اكتشفناه", "How it was detected"), L(f"<b>exit_survey_score</b>: جدول مقابل الهدف. القيمة 0 في كل الـ {iso(integer(L4['exit_survey']['zero_renewed']))} صف اللي جددوا، ومن 1 لـ 5 في كل الـ {iso(integer(L4['exit_survey']['nonzero_lapsed']))} اللي ما جددوا. وهو استبيان خروج، يعني ما يوجد إلا بعد ما يطلع العضو.<br>"
                                                     f"<b>member_lapse_rate</b>: قيمته ثابتة لكل عضو مهما تغير التاريخ، وارتباطه بنسبة عدم التجديد الفعلية للعضو {iso(num(L4['member_rate']['correlation']))}، ويطابقها بالضبط عند {iso(pct(L4['member_rate']['share_exactly_equal']))} من الأعضاء. يعني هو الهدف نفسه محسوب على صفوف العضو، ومنها صفوف مستقبلية.",
                                                     f"<b>exit_survey_score</b>: cross-tab against the target: 0 for all {integer(L4['exit_survey']['zero_renewed'])} renewed rows, 1–5 for all {integer(L4['exit_survey']['nonzero_lapsed'])} lapsed rows. It is an exit survey, so it only exists after leaving.<br>"
                                                     f"<b>member_lapse_rate</b>: constant per member regardless of date, correlated {num(L4['member_rate']['correlation'])} with the member's observed lapse rate and exactly equal to it for {pct(L4['member_rate']['share_exactly_equal'])} of members: the target averaged over the member's rows, future ones included.")),
        (L("الدرجة قبل الحذف وبعده", "Score before and after removal"), L(f"AP من <b>1.000</b> (الموديل يغش) إلى <b>{iso(num(final))}</b> (حقيقي) على نفس الـ folds.", f"AP from <b>1.000</b> (cheating) to <b>{num(final)}</b> (real) on the same folds.")),
    ])
    kpis([
        (L("مع التسريب", "With the leaks"), num(L4["scores"][2]["mean_ap"]), L("درجة مثالية = غش", "perfect score = cheating")),
        (L("بعد الحذف", "After removal"), num(final), L("الدرجة الحقيقية", "the real score")),
        (L("member_lapse_rate لحاله", "member_lapse_rate alone"), num(L4["scores"][1]["mean_ap"]), L("عمود واحد يعطي درجة عالية", "one column scores high")),
        (L("أعمدة مسربة", "Leaky columns"), "2", L("انحذفت من كل الموديلات", "removed from every model")),
    ])
    chart_title(L("AP لكل مجموعة أعمدة", "AP for each feature set"), L("logistic regression على نفس الـ folds. البنفسجي = المجموعة النهائية.", "Logistic regression on the same folds. Purple = final feature set."))
    ls = pd.DataFrame(L4["scores"])
    ls["final"] = ls.index == len(ls) - 1
    b = alt.Chart(ls).encode(y=alt.Y("version:N", sort=None, title=None),
                             x=alt.X("mean_ap:Q", title="Average precision", scale=alt.Scale(domain=[0, 1.15]), axis=alt.Axis(values=[0, .2, .4, .6, .8, 1])))
    chart(b.mark_bar(height=28, cornerRadiusEnd=6).encode(color=alt.condition("datum.final", alt.value(S1), alt.value(MUTED)),
                                                           tooltip=[alt.Tooltip("version:N", title=""), alt.Tooltip("mean_ap:Q", format=".3f"), alt.Tooltip("std_ap:Q", format=".3f", title="std")])
          + b.mark_text(align="left", dx=8, color=TEXT, fontWeight=700, fontSize=15).encode(text=alt.Text("mean_ap:Q", format=".3f")), 340)


def page_r5() -> None:
    head(5)
    s = stats.set_index("candidate")
    wide = cv.pivot(index="fold", columns="candidate", values="average_precision")
    lr_wins = int((wide["logistic_regression"] > wide["gradient_boosted_trees"]).sum())
    checklist([
        (L("الـ baseline", "The baseline"), L(f"القاعدة البسيطة: AP {iso(num(s.loc['card_rule_low_visits', 'ap']))}، و«بدون إجراء» {iso(num(s.loc['majority_no_action', 'ap']))}.", f"Simple rule AP {num(s.loc['card_rule_low_visits', 'ap'])}; no action {num(s.loc['majority_no_action', 'ap'])}.")),
        (L("موديل خطي منتظم", "Regularised linear model"), L(f"Logistic regression بـ L2: AP <b>{iso(num(s.loc['logistic_regression', 'ap']))}</b>.", f"L2 logistic regression: AP <b>{num(s.loc['logistic_regression', 'ap'])}</b>.")),
        ("Gradient-boosted trees", L(f"HistGradientBoosting: AP {iso(num(s.loc['gradient_boosted_trees', 'ap']))}. جربنا 4 إعدادات وما وصل ولا واحد للموديل الخطي.", f"HistGradientBoosting: AP {num(s.loc['gradient_boosted_trees', 'ap'])}. Four settings tried; none reaches the linear model.")),
        (L("نفس تقسيمات التحقق", "Consistent validation splits"), L(f"الأربعة على نفس الـ {iso(SET['folds'])} folds بالضبط.", f"All four on exactly the same {SET['folds']} folds.")),
        (L("المتوسط والانتشار", "Mean and spread"), L("المتوسط ± الانحراف المعياري في البطاقات والرسم تحت.", "Mean ± standard deviation in the cards and chart below.")),
    ])
    kpis([(MODEL_NAMES[m], num(s.loc[m, "ap"]), iso(f"± {num(s.loc[m, 'sd'])}") + " · " + iso(f"AUC {num(s.loc[m, 'auc'])}")) for m in MODEL_NAMES])
    callout("good", L(f"✓ <b>الفائز: logistic regression.</b> يتفوق على الـ boosting في {iso(lr_wins)} من {iso(len(wide))} folds، مو بس بالمتوسط.",
                      f"✓ <b>Winner: logistic regression.</b> It beats boosting on {lr_wins} of {len(wide)} folds, not just on average."))
    order = list(MODEL_NAMES)
    st_ = stats.copy()
    st_["name"] = st_["candidate"].map(MODEL_NAMES)
    st_["lo"], st_["hi"] = st_["ap"] - st_["sd"], st_["ap"] + st_["sd"]
    color = alt.Color("name:N", scale=alt.Scale(domain=[MODEL_NAMES[m] for m in order], range=[MODEL_COLORS[m] for m in order]), legend=None)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        chart_title(L("المتوسط ± الانحراف", "Mean ± spread"), L("النقطة = المتوسط، والخط = ± انحراف معياري.", "Dot = mean; line = ± one standard deviation."))
        b = alt.Chart(st_).encode(y=alt.Y("name:N", sort=None, title=None))
        chart(b.mark_rule(strokeWidth=4).encode(x=alt.X("lo:Q", title="Average precision", scale=alt.Scale(domain=[0, 0.7])), x2="hi:Q", color=color)
              + b.mark_point(filled=True, size=320, opacity=1, stroke=SURFACE, strokeWidth=2).encode(x="ap:Q", color=color,
                    tooltip=[alt.Tooltip("name:N", title=""), alt.Tooltip("ap:Q", format=".3f"), alt.Tooltip("sd:Q", format=".3f", title="std")])
              + b.mark_text(dy=-20, color=TEXT, fontWeight=700, fontSize=15).encode(x="ap:Q", text=alt.Text("ap:Q", format=".3f")), 340)
    with c2:
        chart_title(L("كل fold لحاله", "Fold by fold"), L("البنفسجي فوق البرتقالي في كل fold.", "Purple is above orange on every fold."))
        cvv = cv.assign(name=cv["candidate"].map(MODEL_NAMES))
        lc = alt.Color("name:N", scale=alt.Scale(domain=[MODEL_NAMES[m] for m in order], range=[MODEL_COLORS[m] for m in order]), legend=alt.Legend(columns=2))
        base = alt.Chart(cvv).encode(x=alt.X("fold:O", title="Fold", axis=alt.Axis(labelAngle=0)),
                                     y=alt.Y("average_precision:Q", title="AP", scale=alt.Scale(domain=[0, 0.7])), color=lc)
        chart(base.mark_line(strokeWidth=3) + base.mark_point(filled=True, size=120, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
            tooltip=[alt.Tooltip("name:N", title=""), "fold:O", alt.Tooltip("average_precision:Q", format=".3f", title="AP")]), 340)
    chart_title(L("إعدادات gradient boosting اللي جربناها", "Gradient-boosted settings compared"),
                L("آخر ثلاث إعدادات بينهم حوالي 0.001 بس (ضوضاء)، ولا واحد يوصل للموديل الخطي.", "The last three settings are within about 0.001 AP (noise); none reaches the linear model."))
    hg = pd.DataFrame(P["supporting"]["hgb_configurations"])
    dash = lambda v, f: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f(v)
    t = pd.DataFrame({"": hg["configuration"], "leaves": hg["max_leaf_nodes"].map(lambda v: dash(v, lambda x: f"{x:.0f}")),
                      "learning rate": hg["learning_rate"].map(lambda v: dash(v, lambda x: f"{x:g}")),
                      "L2": hg["l2_regularization"].map(lambda v: dash(v, lambda x: f"{x:g}")),
                      "Mean AP": hg["mean_ap"].map(num), "Std": hg["std_ap"].map(num)})
    html_table(t, set(t.columns[1:]), highlight=int(hg.index[hg["configuration"].str.startswith("final")][0]))


def decision_controls() -> None:
    sec(L("🎚️ جرّب بنفسك", "🎚️ Try it yourself"), L("غيّر وشوف الأثر فوراً (سيناريو what-if).", "Change it and see the effect instantly (a what-if)."))
    st.session_state.cap_pct = st.session_state.cap
    st.session_state.w_mode = st.session_state.mode
    st.session_state.w_thr = st.session_state.thr

    def sync(state_key: str, widget_key: str) -> None:
        st.session_state[state_key] = st.session_state[widget_key]

    c1, c2, c3 = st.columns([1.3, 1, 1.3], gap="large")
    with c1:
        st.slider(L("نسبة الأعضاء اللي نقدر نتصل فيهم (capacity)", "Share of members the team can call (capacity)"), 5, 60, step=1, format="%d%%",
                  key="cap_pct", on_change=sync, args=("cap", "cap_pct"))
    with c2:
        st.radio(L("طريقة اختيار الـ threshold", "Threshold"), ["auto", "manual"], key="w_mode", on_change=sync, args=("mode", "w_mode"), horizontal=True,
                 format_func=lambda v: L("تلقائي من التكاليف", "Auto from costs") if v == "auto" else L("يدوي", "Manual"))
    with c3:
        st.slider(L("الـ threshold اليدوي", "Manual threshold"), 0.05, 0.90, step=0.005, format="%.3f", key="w_thr",
                  on_change=sync, args=("thr", "w_thr"), disabled=st.session_state.mode == "auto")


def page_r6() -> None:
    head(6)
    checklist([
        (L("رسم precision-recall", "Precision-recall plot"), L("تحت، على توقعات out-of-fold، والنقطة على الـ threshold الحالي.", "Below, on out-of-fold predictions, with the current threshold marked.")),
        (L("رسم calibration", "Calibration plot"), L("تحت، مع شرح وش يعني.", "Below, with what it means.")),
        (L("threshold من تكاليف القرار", "Threshold from decision costs"), L(f"الاتصال يستاهل لو 0.25 × {iso(int(C['lapse']))} × p > {iso(int(C['call']))}، يعني p > {iso(num(C['breakeven']))}. والـ capacity تحتاج p ≥ {iso(num(cap_thr))}. فالـ threshold = الأكبر = <b>{iso(num(p_star))}</b>.",
                                                                     f"A call pays if 0.25 × {int(C['lapse'])} × p > {int(C['call'])}, so p > {num(C['breakeven'])}; capacity needs p ≥ {num(cap_thr)}. Threshold = the larger = <b>{num(p_star)}</b>.")),
        (L("التغطية", "Coverage"), L(f"{iso(pct(dev_pol['coverage']))} على التحقق، و {iso(pct(test_pol['coverage']))} على الاختبار.", f"{pct(dev_pol['coverage'])} on validation, {pct(test_pol['coverage'])} on test.")),
        (L("التكلفة أو التوفير المتوقع", "Expected cost or saving"), L(f"توفير {sar(dev_pol['net_value_sar'])} على التحقق، و <b>{sar(test_pol['net_value_sar'])}</b> على الاختبار.", f"Saves {sar(dev_pol['net_value_sar'])} on validation and <b>{sar(test_pol['net_value_sar'])}</b> on test.")),
    ])
    decision_controls()
    whatif_banner()
    kpis([
        ("Threshold (p*)", num(p_star), L("أقل احتمال نتصل عنده", "lowest probability we call at")),
        (L("التغطية (اختبار)", "Coverage (test)"), pct(test_pol["coverage"]), L(f"{iso(integer(test_pol['n_called']))} اتصال", f"{integer(test_pol['n_called'])} calls")),
        (L("التوفير (اختبار)", "Saving (test)"), sar(test_pol["net_value_sar"]), L(f"القاعدة: {sar(rule_test_pol['net_value_sar'])}", f"rule: {sar(rule_test_pol['net_value_sar'])}")),
        ("Recall (" + L("اختبار", "test") + ")", pct(test_pol["recall_of_lapsers"]), L(f"إنذارات كاذبة: {iso(integer(test_pol['false_alarms']))}", f"false alarms: {integer(test_pol['false_alarms'])}")),
    ])
    t = policy_df([(L("التحقق (out-of-fold)", "Validation (out-of-fold)"), dev_pol), (L("الاختبار: الموديل", "Test: model"), test_pol),
                   (L("الاختبار: القاعدة", "Test: rule"), rule_test_pol), (L("الاختبار: بدون اتصال", "Test: call nobody"), none_test)], with_rows=True)
    html_table(t, set(t.columns[1:]), highlight=1)

    order_idx = np.argsort(-O["proba"].to_numpy(), kind="mergesort")
    tp = np.cumsum(y_dev[order_idx])
    k = np.arange(1, len(order_idx) + 1)
    curve = pd.DataFrame({"coverage": k / len(k), "value": SAVE * tp - C["call"] * k}).iloc[:: max(1, len(k) // 300)]
    be_cov = float((O["proba"] >= C["breakeven"]).mean())
    c1, c2 = st.columns(2, gap="large")
    with c1:
        chart_title(L("التوفير حسب نسبة الاتصال", "Saving by share called"), L("نتصل بالأعلى خطراً أولاً. النقطة = الإعداد الحالي.", "Highest risk first. Dot = current setting."))
        vl = pd.DataFrame({"x": [capacity, be_cov], "label": [f"capacity {pct(capacity, 0)}", "break-even"]})
        pt = pd.DataFrame({"x": [dev_pol["coverage"]], "y": [dev_pol["net_value_sar"]], "label": [f"{dev_pol['net_value_sar']:,.0f}"]})
        chart(alt.Chart(curve).mark_line(strokeWidth=3, color=S1).encode(
                  x=alt.X("coverage:Q", title="Share called", axis=alt.Axis(format="%")),
                  y=alt.Y("value:Q", title="Net value (SAR)", axis=alt.Axis(format="~s")),
                  tooltip=[alt.Tooltip("coverage:Q", format=".1%"), alt.Tooltip("value:Q", format=",.0f")])
              + alt.Chart(vl).mark_rule(color=TEXT2, strokeWidth=1.5).encode(x="x:Q")
              + alt.Chart(vl).mark_text(align="left", dx=5, baseline="top", color=TEXT, fontWeight=600).encode(x="x:Q", y=alt.value(4), text="label:N")
              + alt.Chart(pt).mark_point(filled=True, size=260, color=S2, opacity=1, stroke=SURFACE, strokeWidth=2).encode(x="x:Q", y="y:Q")
              + alt.Chart(pt).mark_text(align="left", dx=12, dy=14, color=TEXT, fontWeight=700, fontSize=15).encode(x="x:Q", y="y:Q", text="label:N"), 380)
    with c2:
        chart_title("Precision-recall", L("الخط الأفقي = نسبة عدم التجديد الأساسية.", "Horizontal line = base lapse rate."))
        prec, rec, _ = precision_recall_curve(y_dev, O["proba"])
        pr = pd.DataFrame({"recall": rec, "precision": prec}).iloc[:: max(1, len(rec) // 400)]
        cur = pd.DataFrame({"recall": [dev_pol["recall_of_lapsers"]], "precision": [y_dev[dev_called].sum() / max(1, dev_called.sum())], "label": [f"p* = {num(p_star)}"]})
        chart(alt.Chart(pr).mark_line(strokeWidth=3, color=S1).encode(
                  x=alt.X("recall:Q", title="Recall", axis=alt.Axis(format="%")),
                  y=alt.Y("precision:Q", title="Precision", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                  tooltip=[alt.Tooltip("recall:Q", format=".1%"), alt.Tooltip("precision:Q", format=".1%")])
              + alt.Chart(pd.DataFrame({"y": [y_dev.mean()]})).mark_rule(color=AXIS, strokeWidth=1.5).encode(y="y:Q")
              + alt.Chart(cur).mark_point(filled=True, size=260, color=S2, opacity=1, stroke=SURFACE, strokeWidth=2).encode(x="recall:Q", y="precision:Q")
              + alt.Chart(cur).mark_text(align="left", dx=12, dy=-12, color=TEXT, fontWeight=700, fontSize=15).encode(x="recall:Q", y="precision:Q", text="label:N"), 380)
    cal = P["calibration"]
    c1, c2 = st.columns([1.2, 1], gap="large", vertical_alignment="center")
    with c1:
        chart_title(L("Calibration: هل الاحتمالات صادقة؟", "Calibration: are the probabilities honest?"), L("لو النقاط على الخط الرمادي، فالاحتمالات مضبوطة.", "Points on the grey line mean honest probabilities."))
        cd = pd.DataFrame({"pred": cal["mean_pred"], "obs": cal["frac_pos"]})
        chart(alt.Chart(pd.DataFrame({"pred": [0, 0.8], "obs": [0, 0.8]})).mark_line(color=AXIS, strokeWidth=1.5).encode(
                  x=alt.X("pred:Q", title="Predicted probability", scale=alt.Scale(domain=[0, 0.8])),
                  y=alt.Y("obs:Q", title="Observed lapse rate", scale=alt.Scale(domain=[0, 0.8])))
              + alt.Chart(cd).mark_line(color=S1, strokeWidth=3).encode(x="pred:Q", y="obs:Q")
              + alt.Chart(cd).mark_point(filled=True, size=140, color=S1, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
                  x="pred:Q", y="obs:Q", tooltip=[alt.Tooltip("pred:Q", format=".3f"), alt.Tooltip("obs:Q", format=".3f")]), 360)
    with c2:
        callout("info", L(f"الموديل يتوقع <b>أقل من الواقع بشوي</b>: متوسط توقعه {iso(num(cal['mean_proba']))} والفعلي {iso(num(cal['observed']))}، و Brier = {iso(num(cal['brier']))}. السبب إن نسبة عدم التجديد ترتفع مع الوقت. ما يغير القرار لأن الـ capacity هي اللي تحدد الـ threshold، بس هو سبب لتحديث الموديل دورياً.",
                          f"The model <b>under-predicts slightly</b>: mean prediction {num(cal['mean_proba'])} vs observed {num(cal['observed'])}, Brier = {num(cal['brier'])}, because the lapse rate rises over time. It does not change the decision, since capacity sets the threshold, but it is a reason to refresh the model regularly."))


def page_r7() -> None:
    head(7)
    perplan = per_plan_capacity_calls(O, capacity)
    g_rep, p_rep = full_slice_report(O, dev_called), full_slice_report(O, perplan)
    g_all, p_all = g_rep.set_index("slice"), p_rep.set_index("slice")
    vt = P["supporting"]["visits_trend_experiment"]
    checklist([
        (L("3 شرائح على الأقل", "At least three slices"), L(f"ثلاث أنواع: خطة الاشتراك، ومدة العضوية، والنادي. المجموع {iso(N_SLICES)} شريحة.", f"Three families: plan, tenure and club, {N_SLICES} slices in all.")),
        (L("الأعداد ومقاييس الخطأ", "Counts and error measures"), L("لكل شريحة: العدد، ونسبة عدم التجديد، و AP، والـ Recall، والإنذارات الكاذبة، والقيمة.", "Per slice: count, lapse rate, AP, recall, false alarms and value.")),
        (L("دراسة أضعف شريحة", "Investigate the weakest slice"), L(f"<b>الاشتراك الشهري</b>: الموديل يلتقط {iso(pct(g_all.loc['plan=monthly', 'recall']))} بس منهم مقابل {iso(pct(g_all.loc['overall', 'recall']))} للكل، لأن نسبتهم الأساسية أقل فاحتمالاتهم ما توصل للـ threshold.",
                                                                      f"<b>Monthly plans</b>: the model catches only {pct(g_all.loc['plan=monthly', 'recall'])} vs {pct(g_all.loc['overall', 'recall'])} overall; their lower base rate keeps their probabilities under the threshold.")),
        (L("تجربة تغيير واحد", "Test one change"), L(f"threshold لكل خطة لحالها بدل threshold واحد. (وقبلها جربنا ميزة visits_trend وما غيرت شي: AP {iso(num(vt[0]['oof_ap_overall'], 4))} ← {iso(num(vt[1]['oof_ap_overall'], 4))}.)",
                                                     f"A per-plan threshold instead of one global threshold. (A visits_trend feature was tried first and changed nothing: AP {num(vt[0]['oof_ap_overall'], 4)} → {num(vt[1]['oof_ap_overall'], 4)}.)")),
        (L("أثره على كل الشرائح", "Its effect on every slice"), L(f"الرسم والجدول تحت يعرضون الـ {iso(N_SLICES)} شريحة كلها بالسياستين.", f"The chart and table below show all {N_SLICES} slices under both policies.")),
    ])
    whatif_banner()
    kpis([
        (L("Recall الشهري قبل", "Monthly recall before"), pct(g_all.loc["plan=monthly", "recall"]), L("threshold واحد للكل", "global threshold")),
        (L("Recall الشهري بعد", "Monthly recall after"), pct(p_all.loc["plan=monthly", "recall"]), L("threshold لكل خطة", "per-plan threshold")),
        (L("القيمة الإجمالية قبل", "Total value before"), sar(g_all.loc["overall", "net_value_sar"]), L("على التحقق", "on validation")),
        (L("القيمة الإجمالية بعد", "Total value after"), sar(p_all.loc["overall", "net_value_sar"]), L("أقل، فأبقينا الأصل", "lower, so the original stays")),
    ])
    callout("info", L("<b>القرار:</b> أبقينا الـ threshold الواحد لأنه يعطي أعلى توفير. والـ threshold لكل خطة خيار موثق للإدارة لو العدالة بين الخطط أهم من التوفير.",
                      "<b>Decision:</b> keep the global threshold, which saves the most. The per-plan threshold is documented as an option if fairness across plans matters more than SAR."))
    fam = st.segmented_control(L("اختر نوع الشريحة", "Slice by"), ["plan", "tenure_bucket", "club"], default="plan", key="family",
                               format_func=lambda f: {"plan": L("خطة الاشتراك", "Plan"), "tenure_bucket": L("مدة العضوية", "Tenure"), "club": L("النادي", "Club")}[f]) or "plan"
    keep = g_rep["slice"].eq("overall") | g_rep["slice"].str.startswith(fam + "=")
    g, p = g_rep[keep].reset_index(drop=True), p_rep[keep].reset_index(drop=True)
    names = g["slice"].str.replace(fam + "=", "", regex=False).replace("overall", L("الكل", "Overall"))
    pg, pp = L("threshold واحد", "Global threshold"), L("لكل خطة", "Per-plan")
    long = pd.concat([pd.DataFrame({"slice": names, "policy": pg, "recall": g["recall"]}), pd.DataFrame({"slice": names, "policy": pp, "recall": p["recall"]})])
    chart_title(L("Recall لكل شريحة بالسياستين", "Recall per slice under both policies"))
    b = alt.Chart(long).encode(y=alt.Y("slice:N", sort=list(names), title=None), yOffset=alt.YOffset("policy:N", sort=[pg, pp]),
                               x=alt.X("recall:Q", title="Recall", axis=alt.Axis(format="%", values=[0, .25, .5, .75, 1]), scale=alt.Scale(domain=[0, 1.08])))
    chart(b.mark_bar(height=16, cornerRadiusEnd=5).encode(color=alt.Color("policy:N", scale=alt.Scale(domain=[pg, pp], range=[S1, S2])),
                                                           tooltip=[alt.Tooltip("slice:N", title=""), alt.Tooltip("policy:N", title=""), alt.Tooltip("recall:Q", format=".1%")])
          + b.mark_text(align="left", dx=6, fontSize=13, color=TEXT).encode(text=alt.Text("recall:Q", format=".0%")), max(280, 64 * len(names)))
    t = pd.DataFrame({L("الشريحة", "Slice"): names, L("العدد", "n"): g["n"].map(integer), L("نسبة عدم التجديد", "Lapse rate"): g["rate"].map(pct),
                      "AP": g["average_precision"].map(num), L("إنذارات كاذبة", "False alarms"): g["false_alarms"].map(integer),
                      f"Recall ({pg})": g["recall"].map(pct), f"Recall ({pp})": p["recall"].map(pct),
                      L(f"القيمة ({pg})", f"Value ({pg})"): g["net_value_sar"].map(integer), L(f"القيمة ({pp})", f"Value ({pp})"): p["net_value_sar"].map(integer)})
    html_table(t, set(t.columns[1:]), highlight=0)


def page_r8() -> None:
    head(8)
    checklist([
        (L("على نفس الصفوف", "Matched rows"), L(f"الموديلين على نفس الـ {iso(integer(D['test_rows']))} صف من فترة الاختبار، و bootstrap مقترن يسحب نفس الصفوف للاثنين.", f"Both models on the same {integer(D['test_rows'])} test rows; the paired bootstrap resamples the same rows for both.")),
        (L("فترة ثقة 95%", "95% confidence interval"), L(f"10,000 إعادة سحب (seed 201): [{iso(signed(cmp['ci_low']))}, {iso(signed(cmp['ci_high']))}].", f"10,000 resamples (seed 201): [{signed(cmp['ci_low'])}, {signed(cmp['ci_high'])}].")),
        (L("حد أدنى للتحسن محدد مسبقاً", "Predefined minimum worthwhile effect"), L(f"+{iso(cmp['min_worthwhile_effect'])} AP، ثبتناه قبل ما نشوف نتيجة الاختبار.", f"+{cmp['min_worthwhile_effect']} AP, fixed before the test result was seen.")),
        (L("هل نعتمد المنافس؟", "Adopt the challenger?"), L("<b>لا.</b> نبقى على logistic regression.", "<b>No.</b> Keep logistic regression.")),
    ])
    kpis([
        ("AP: Logistic regression", num(cmp["test_ap_logistic_regression"], 4), L("الموديل الحالي", "current model")),
        ("AP: Gradient boosting", num(cmp["test_ap_gradient_boosted_trees"], 4), L("المنافس", "challenger")),
        (L("الفرق", "Difference"), signed(cmp["point_estimate"]), L("المنافس ناقص الحالي", "challenger minus current")),
        (L("المطلوب عشان نعتمده", "Needed to adopt"), f"+{cmp['min_worthwhile_effect']}", L("على الأقل", "at least")),
    ])
    lo_x, hi_x = min(-0.05, cmp["ci_low"] - 0.01), max(0.04, cmp["min_worthwhile_effect"] + 0.015)
    ticks = [round(v, 2) for v in np.arange(np.ceil(lo_x * 100) / 100, hi_x + 1e-9, 0.01)]
    ci = pd.DataFrame({"y": ["CI"], "lo": [cmp["ci_low"]], "hi": [cmp["ci_high"]], "est": [cmp["point_estimate"]]})
    refs = pd.DataFrame({"x": [0, cmp["min_worthwhile_effect"]], "label": ["No difference", "Minimum to adopt"], "c": [TEXT2, GOOD]})
    chart_title(L("الفرق في AP مع فترة الثقة 95%", "Difference in AP with its 95% interval"),
                L("الشريط البرتقالي كله يسار الصفر، يعني المنافس أسوأ بثقة. وعشان نعتمده لازم يكون كله يمين الخط الأخضر.", "The whole orange bar is left of zero: the challenger is confidently worse. To be adopted it would have to sit right of the green line."))
    yax = alt.Y("y:N", axis=None)
    chart(alt.Chart(refs).mark_rule(strokeWidth=3).encode(x=alt.X("x:Q", scale=alt.Scale(domain=[lo_x, hi_x])), color=alt.Color("c:N", scale=None))
          + alt.Chart(refs).mark_text(align="left", dx=7, baseline="top", color=TEXT, fontWeight=700, fontSize=15).encode(x="x:Q", y=alt.value(6), text="label:N")
          + alt.Chart(ci).mark_bar(height=16, cornerRadius=8, color=S2).encode(
              x=alt.X("lo:Q", title="Difference in AP (challenger − current)", scale=alt.Scale(domain=[lo_x, hi_x]), axis=alt.Axis(format="+.2f", values=ticks)), x2="hi:Q", y=yax,
              tooltip=[alt.Tooltip("est:Q", format="+.4f", title="estimate"), alt.Tooltip("lo:Q", format="+.4f", title="2.5%"), alt.Tooltip("hi:Q", format="+.4f", title="97.5%")])
          + alt.Chart(ci).mark_point(filled=True, size=380, color=S2, opacity=1, stroke=SURFACE, strokeWidth=3).encode(x="est:Q", y=yax), 200)
    if cmp["ci_low"] > cmp["min_worthwhile_effect"]:
        callout("good", L("✓ <b>القرار: نعتمد المنافس.</b>", "✓ <b>Decision: adopt the challenger.</b>"))
    elif cmp["ci_high"] < 0:
        callout("bad", L(f"✕ <b>القرار: ما نعتمد المنافس.</b> فترة الثقة كلها تحت الصفر، يعني الـ boosting أسوأ بثقة، وبعيد عن +{iso(cmp['min_worthwhile_effect'])} المطلوبة.",
                         f"✕ <b>Decision: do not adopt the challenger.</b> The whole interval is below zero, so boosting is confidently worse, far from the +{cmp['min_worthwhile_effect']} required."))
    else:
        callout("info", L("<b>القرار: نبقى على الموديل الحالي.</b> الفترة ما تتجاوز الحد الأدنى.", "<b>Decision: keep the current model.</b> The interval does not clear the minimum."))


def page_r9() -> None:
    head(9)
    ab = {r["feature_set"]: r["mean_ap"] for r in P["supporting"]["feature_ablation"]}
    checklist([
        (L("ضرر الحالات اللي تفوتنا", "Harm from missed cases"), L(f"العضو يطلع بدون أي عرض. وادي تخسر {iso(int(C['lapse']))} ريال، والعضو يخسر عرض كان ممكن يبقيه.", f"The member leaves with no offer: Wadi loses SAR {int(C['lapse'])} and the member loses an offer that might have kept them.")),
        (L("ضرر الإنذارات الكاذبة", "Harm from false alarms"), L(f"{iso(int(C['call']))} ريال من وقت الموظف، وعضو مخلص يجيه اتصال «هل بتطلع؟» ممكن يضايقه.", f"SAR {int(C['call'])} of agent time, and a loyal member gets an “are you leaving?” call that may feel unwelcome.")),
        (L("استبعاد البيانات غير الضرورية", "Omit unnecessary data"), L(f"شلنا المعرّفات والتسريب. وجربنا نحذف الأعمدة الشخصية: بدون age يصير AP {iso(num(ab['without age']))}، وبدون joined_channel {iso(num(ab['without joined_channel']))}، وبدون payment_method {iso(num(ab['without payment_method']))} (مقابل {iso(num(ab['final features']))}). كلها تفيد فأبقيناها، بس لازم نتأكد إن الموديل ما يظلم فئة عمرية.",
                                                                     f"Identifiers and leaks removed. Personal columns tested by removal: without age AP {num(ab['without age'])}, without joined_channel {num(ab['without joined_channel'])}, without payment_method {num(ab['without payment_method'])} (vs {num(ab['final features'])}). Each helps, so each stays; recall by age group must be checked before deployment.")),
        (L("حدود التحقق", "Validation limitations"), L(f"(1) ما قسنا الأثر السببي للاتصال. (2) نسبة عدم التجديد ارتفعت من {iso(pct(D['dev_rate']))} إلى {iso(pct(D['test_rate']))}. (3) ما جربنا أندية أو خطط جديدة. (4) فيه 75 صف بمعرّفات متصادمة. (5) فترة اختبار وحدة بس.",
                                                     f"(1) The causal effect of a call is not measured. (2) The lapse rate rose from {pct(D['dev_rate'])} to {pct(D['test_rate'])}. (3) Unseen clubs or plans were not tested. (4) 75 rows have colliding IDs. (5) A single test period.")),
        (L("seed ثابت", "Fixed seed"), "<code>SEED = 201</code>"),
        (L("ملف قفل للبيئة", "Environment lock file"), "<code>uv.lock</code> + <code>.python-version</code> (Python 3.11)"),
        (L("أوامر إعادة التشغيل", "Rerun commands"), L("تحت، وفي الـ README. نسخة نظيفة تطلع نفس الأرقام بالضبط.", "Below and in the README; a clean clone reproduces the exact numbers.")),
    ])
    chart_title(L("أوامر إعادة التشغيل", "Rerun commands"))
    st.code("uv sync\nuv run pytest tests/\nuv run python -m capstone.run_all\nuv run python -m capstone.dashboard", language="bash")
    chart_title(L("أوامر الـ what-if للدفاع", "What-if commands for the defence"))
    st.code("uv run python -m capstone.run_all --capacity 0.30 --out-dir runs/capacity_30\n"
            "uv run python -m capstone.run_all --threshold 0.25 --out-dir runs/threshold_025\n"
            "uv run python -m capstone.run_all --test-start 2026-03-01 --out-dir runs/split_march", language="bash")


def page_submit() -> None:
    md(f'<div class="page-head"><div class="num">📦</div><div><h1>{L("التسليم والتقييم", "Submission and grading")}</h1>'
       f'<div class="en">Guideline sections 03–05</div></div></div>')
    md(f'<div class="pdf"><div class="lbl">📄 {L("المطلوب في ملف الإرشادات (نص حرفي)", "What the guideline asks (verbatim)")}</div>'
       '<div class="quote">“Submit the URL of a public GitHub repository containing runnable scripts or notebooks, a dependency lock file, a fixed seed and a completed README based on the official template. A reviewer must be able to reproduce the results from a clean clone. Keep run logs and commit history as evidence.”</div>'
       + ('<div class="tr">سلّم رابط مستودع GitHub عام فيه سكربتات تشتغل، وملف قفل للمكتبات، و seed ثابت، و README كامل حسب القالب الرسمي. لازم المقيّم يقدر يعيد النتائج من نسخة نظيفة. واحتفظ بسجلات التشغيل وتاريخ الـ commits كدليل.</div>' if LANG == "ar" else "")
       + "</div>")
    submission_table()
    sec(L("توزيع الدرجات", "Assessment rubric"))
    rub = pd.DataFrame([
        ("Framing and baseline", "15%", L("المتطلب 1 و 2", "Requirements 1, 2")),
        ("Pipeline and validation", "25%", L("المتطلب 3 و 5", "Requirements 3, 5")),
        ("Leakage audit", "20%", L("المتطلب 4", "Requirement 4")),
        ("Metrics, threshold and error analysis", "25%", L("المتطلب 6 و 7", "Requirements 6, 7")),
        ("Comparison and reproducibility", "15%", L("المتطلب 8 و 9", "Requirements 8, 9")),
    ], columns=[L("المعيار", "Criterion"), L("الوزن", "Weight"), L("وين تلقاه هنا", "Where it is here")])
    html_table(rub, {L("الوزن", "Weight")})
    sec(L("الدفاع المباشر", "Live defence"))
    callout("warn", L("<b>8 دقائق عرض + 4 دقائق أسئلة.</b> المقيّم ممكن يغير الـ split أو الـ threshold ويطلب منك تتوقع الأثر وتعيد التشغيل. هنا تقدر: الـ threshold والـ capacity في صفحة المتطلب 6، والـ split في صفحة المتطلب 3.",
                      "<b>8 minutes + 4 minutes of questions.</b> The assessor may change a split or threshold and ask you to predict the effect and rerun. Here: threshold and capacity on requirement 6, the split on requirement 3."))


PAGE_FUNCS = {"home": page_home, "r1": page_r1, "r2": page_r2, "r3": page_r3, "r4": page_r4, "r5": page_r5,
              "r6": page_r6, "r7": page_r7, "r8": page_r8, "r9": page_r9, "submit": page_submit}
PAGE_FUNCS[st.session_state.page]()
