"""Streamlit results dashboard for the Wadi renewal capstone.

    uv run python -m capstone.dashboard            # committed results in reports/
    uv run python -m capstone.dashboard runs/xyz   # a what-if run

Reads <run>/dashboard_data.json written by capstone.run_all. Capacity and threshold
changes are recomputed live with the project's own functions (capstone.threshold and
capstone.slices), so the numbers match run_all exactly. A different split or fold count
needs retraining: the sidebar can start that run (it calls capstone.run_all).
"""

from __future__ import annotations

import argparse
import datetime as dt
from decimal import ROUND_HALF_UP, Decimal
import html
import json
import subprocess
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve

from capstone.dashboard import DATA_NAME, ROOT
from capstone.slices import full_slice_report, per_plan_capacity_calls
from capstone.threshold import evaluate_calls


def ev(y: np.ndarray, called: np.ndarray) -> dict:
    """capstone.threshold.evaluate_calls plus the row count."""
    return {**evaluate_calls(y, called), "n": len(y)}

# ----------------------------------------------------------------------------- style
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"   # validated categorical order
MUTED, TEXT, TEXT2, GRID, AXIS = "#c9ced6", "#191919", "#5f6368", "#e7e7e7", "#c2c2c2"
GOOD, BAD = "#006c10", "#b3261e"
FONT = "system-ui, -apple-system, Segoe UI, Tahoma, sans-serif"

CSS = """
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], button, input, textarea, select,
.stMarkdown, [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"], [data-baseweb="tab"] {
  font-family: "Segoe UI", system-ui, -apple-system, Tahoma, "Noto Sans Arabic", sans-serif !important;
}
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; max-width: 1240px; }
[data-testid="stHeading"] h3 { font-size: 1.12rem; font-weight: 650; padding: .6rem 0 .1rem; }
[data-testid="stSidebar"] h3 { font-size: 1rem; }
h1, h2, h3 { letter-spacing: -0.01em; }
.hero-title { font-size: 2rem; font-weight: 700; margin: 0 0 .25rem; line-height: 1.25; }
.hero-sub { color: #5f6368; margin: 0 0 1rem; max-width: 820px; }
.badges { display: flex; gap: 8px; flex-wrap: wrap; margin: 0 0 1rem; }
.badge { font-size: 12.5px; padding: 3px 10px; border-radius: 999px; background: #fff; border: 1px solid #e3e5e8; color: #5f6368; }
.badge.warn { background: #fff6e0; border-color: #f3d58a; color: #191919; }
.kpis { display: grid; grid-template-columns: 1.7fr repeat(4, 1fr); gap: 12px; margin: .25rem 0 .5rem; }
.kpi { background: #fff; border: 1px solid #e3e5e8; border-radius: 16px; padding: 16px 18px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.kpi .lbl { font-size: 13px; color: #5f6368; }
.kpi .val { font-size: 28px; font-weight: 700; margin-top: 2px; unicode-bidi: plaintext; }
.kpi.hero { background: linear-gradient(135deg, #f2f7fe 0%, #ffffff 70%); border-color: #cfe1f8; }
.kpi.hero .val { font-size: 46px; line-height: 1.1; color: #0e3d7e; }
.kpi .sub { font-size: 12.5px; color: #5f6368; margin-top: 2px; }
.kpi .sub b.good { color: #006c10; }
.kpi .sub b.bad { color: #b3261e; }
.card { background: #fff; border: 1px solid #e3e5e8; border-radius: 14px; padding: 14px 16px; height: 100%; }
.card .k { font-size: 12.5px; color: #5f6368; margin-bottom: 2px; }
.card .v { font-size: 14.5px; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.callout { border-radius: 12px; padding: 12px 14px; margin: .5rem 0; font-size: 14.5px; line-height: 1.65; }
.callout.info { background: #eef5fd; }
.callout.bad { background: #fdecea; }
.callout.good { background: #e8f5ea; }
.callout b { font-weight: 650; }
table.t { width: 100%; border-collapse: collapse; font-size: 13.5px; background: #fff; border-radius: 12px; overflow: hidden; }
table.t th, table.t td { padding: 8px 10px; border-bottom: 1px solid #eceef1; text-align: start; }
table.t th { color: #5f6368; font-weight: 500; font-size: 12.5px; background: #fafbfc; }
table.t td.n, table.t th.n { text-align: end; font-variant-numeric: tabular-nums; direction: ltr; }
table.t tr.hl td { background: #eef5fd; font-weight: 600; }
.req { color: #5f6368; font-size: 13px; margin: -.4rem 0 .6rem; }
div[data-testid="stTabs"] button p { font-size: 14.5px; }
.vega-embed { direction: ltr; }
@media (max-width: 900px) { .kpis, .grid3 { grid-template-columns: 1fr 1fr; } }
</style>
"""
RTL_CSS = """
<style>
[data-testid="stMainBlockContainer"] { direction: rtl; text-align: right; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"], [data-testid="stSidebar"] [data-testid="stHeading"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] summary { direction: rtl; text-align: right; }
[data-testid="stMainBlockContainer"] .vega-embed, [data-testid="stCode"], pre, code { direction: ltr; text-align: left; }
div[data-testid="stTabs"] [data-baseweb="tab-list"] { direction: rtl; }
</style>
"""

# ----------------------------------------------------------------------------- text
TXT = {
    "ar": {
        "page": "نتائج مشروع وادي",
        "title": "مين من الأعضاء ما راح يجدد؟ ومين نتصل فيه؟",
        "sub": "نتائج مشروع التنبؤ بعدم تجديد عضويات أندية وادي، مرتبة حسب المتطلبات التسعة. غيّر الـ capacity أو الـ threshold من الشريط الجانبي، وكل الأرقام والرسوم تنحسب من جديد من توقعات الموديل نفسها.",
        "side_view": "العرض", "lang": "اللغة", "run": "نتائج أي تشغيل؟", "run_main": "النتائج الرسمية (reports)",
        "side_decision": "قاعدة القرار", "capacity": "نسبة الأعضاء اللي نقدر نتصل فيهم (capacity)",
        "mode": "طريقة الـ threshold", "mode_auto": "تلقائي من التكاليف", "mode_manual": "يدوي",
        "thr": "الـ threshold (p*)", "reset": "رجوع للإعدادات الأصلية",
        "side_rerun": "إعادة تدريب بإعدادات مختلفة", "rerun_note": "تغيير تاريخ الـ test أو عدد الـ folds يحتاج إعادة تدريب (حوالي 30 ثانية). النتائج تنحفظ في runs/ وما تلمس الرسمية.",
        "test_start": "بداية فترة الاختبار", "folds": "عدد الـ folds", "rerun_btn": "شغّل الـ pipeline", "running": "يتدرب الموديل…",
        "rerun_done": "خلص التشغيل: {d}", "rerun_fail": "فشل التشغيل. التفاصيل:",
        "b_run": "التشغيل: {r}", "b_settings": "test من {t} · {f} folds", "b_whatif": "سيناريو what-if: الأرقام الرسمية بالإعدادات الأصلية",
        "k_hero": "صافي التوفير المتوقع على فترة الاختبار", "k_hero_sub": "مقابل <b class='{c}'>{v}</b> لقاعدة الزيارات البسيطة",
        "k_calls": "عدد الاتصالات", "k_calls_sub": "{p} من العضويات المنتهية",
        "k_recall": "اللي التقطناهم من اللي ما جددوا", "k_recall_sub": "{n} من {m} عضو",
        "k_fa": "اتصالات بدون داعي", "k_fa_sub": "أعضاء كانوا بيجددون أصلاً",
        "k_ap": "جودة الترتيب (AP)", "k_ap_sub": "مقابل {v} لو اخترنا عشوائياً",
        "tabs": ["١ · التأطير", "٢ · خطوط الأساس", "٣ · التحقق", "٤ · التسريب", "٥ · الموديلات", "٦ · الـ threshold", "٧ · الشرائح", "٨ · المقارنة", "٩ · المسؤولية"],
        "req": "المتطلب {n}: {name}",
        "f_decision": "القرار", "f_decision_v": "نتصل بالعضو قبل نهاية اشتراكه بعرض استبقاء أو لا",
        "f_target": "الهدف", "f_target_v": "lapsed = 1 لو ما جدد",
        "f_unit": "وحدة التنبؤ ولحظته", "f_unit_v": "عضوية وحدة قبل period_end، بالمعلومات المتوفرة وقتها بس",
        "f_pop": "المجتمع", "f_pop_v": "كل العضويات اللي تنتهي: {n} صف، {m} عضو",
        "f_costs": "التكاليف", "f_costs_v": "الاتصال {c} ريال · ينجح مرة من 4 · عدم التجديد يخسرنا {l} ريال · نقدر نتصل بـ {cap}",
        "f_excl": "أعمدة مستبعدة", "f_excl_v": "row_id و member_id (معرّفات) · period_end (للتقسيم بس) · exit_survey_score و member_lapse_rate (تسريب)",
        "split_h": "تقسيم البيانات حسب الزمن", "dev": "فترة التطوير (dev)", "test": "فترة الاختبار (test)",
        "split_note": "فترة التطوير تُستخدم لكل القرارات، وفترة الاختبار تنفتح مرة وحدة في النهاية.",
        "base_note": "كل السياسات على نفس صفوف التحقق (out-of-fold)، وتتحدث مع الشريط الجانبي.",
        "p_nobody": "لا نتصل بأحد (no-action)", "p_rule": "قاعدة: زيارات آخر 30 يوم ≤ {k}", "p_model": "الموديل عند p*",
        "rule_why": "<b>ليش ≤ {k} زيارات؟</b> هالمجموعة {s} من الأعضاء ونسبة عدم تجديدهم {r} مقابل {b} للكل، يعني الضعف تقريباً. وهي قاعدة يقدر الموظف يطبقها من ورقة مطبوعة.",
        "c_policy": "السياسة", "c_calls": "اتصالات", "c_cov": "التغطية", "c_recall": "Recall", "c_fa": "إنذارات كاذبة",
        "c_value": "صافي القيمة (ريال)", "c_rows": "الصفوف", "c_ap": "AP",
        "pipe_h": "الـ pipeline",
        "pipe": [
            "الأعمدة الرقمية: تعبئة القيم الناقصة بالوسيط ثم توحيد المقياس (StandardScaler).",
            "الأعمدة الفئوية: تعبئة بالقيمة الأكثر تكراراً ثم one-hot encoding.",
            "كل التجهيز يتدرب على صفوف التدريب بس في كل fold، داخل Pipeline واحد.",
            "الـ gradient boosting يتعامل مع القيم الناقصة والفئات بنفسه.",
            "التحقق زمني وما هو عشوائي: كل fold يتدرب على تواريخ قبل تواريخ التحقق، لأن الاستخدام الحقيقي هو توقع الفترة الجاية من اللي قبلها.",
            "التقسيم على التواريخ مو على الصفوف، فما فيه يوم ينقسم بين التدريب والتحقق.",
        ],
        "folds_h": "الـ folds (expanding window)", "folds_note": "التدريب يكبر مع كل fold، والتحقق دايماً بعده زمنياً.",
        "train": "تدريب", "validation": "تحقق", "fold": "Fold",
        "leak_h": "طريقة الاكتشاف",
        "leak1": "<b>⚠ exit_survey_score</b><br>استبيان خروج، يعني ما يوجد إلا بعد ما يطلع العضو. القيمة 0 في كل الـ {a} صف اللي جددوا، ومن 1 لـ 5 في كل الـ {b} صف اللي ما جددوا: فصل كامل.",
        "leak2": "<b>⚠ member_lapse_rate</b><br>قيمة ثابتة لكل عضو في كل صفوفه مهما تغير التاريخ ({m} عضو). وتطابق بالضبط نسبة عدم التجديد الفعلية عند {e} من الأعضاء (ارتباط {c}). يعني هي الهدف نفسه محسوب على صفوف العضو، ومنها صفوف مستقبلية.",
        "leak_chart": "الدرجة قبل وبعد حذف التسريب", "leak_note": "AP لـ logistic regression على نفس الـ folds. لو AP = 1 فالموديل يغش.",
        "m_mean": "المتوسط ± الانحراف المعياري", "m_mean_note": "النقطة = المتوسط، والخط = ± انحراف معياري واحد.",
        "m_folds": "كل fold لحاله", "m_folds_note": "الـ logistic regression فوق الـ gradient boosting في كل الـ folds، مو بس بالمتوسط.",
        "m_hgb": "إعدادات gradient boosting اللي جربناها", "m_hgb_note": "على نفس الـ folds. الفروق بين آخر ثلاث إعدادات حوالي 0.001 بس (ضوضاء)، وما فيه وحد منها يوصل للموديل الخطي.",
        "thr_explain": "الاتصال يستاهل لو 0.25 × {l} × p > {c}، يعني p > {be}. وعشان ما نتجاوز الـ capacity لازم p ≥ {cap}. فالـ threshold = الأكبر بينهم = <b>{p}</b>.",
        "thr_manual": "الـ threshold مثبت يدوياً على <b>{p}</b>. (نقطة التعادل {be}، وحد الـ capacity {cap}.)",
        "pol_dev": "صفوف التحقق (dev, out-of-fold)", "pol_test": "فترة الاختبار", "pol_test_rule": "فترة الاختبار: القاعدة", "pol_test_none": "فترة الاختبار: لا اتصال",
        "value_h": "صافي القيمة حسب نسبة الاتصال", "value_note": "نتصل بالأعلى خطراً أولاً. الخطوط العمودية = الـ capacity ونقطة التعادل، والنقطة = السياسة الحالية.",
        "pr_h": "Precision-Recall", "pr_note": "على توقعات out-of-fold. الخط الأفقي = نسبة عدم التجديد الأساسية، والنقطة = الـ threshold الحالي.",
        "cal_h": "Calibration: هل الاحتمالات صادقة؟",
        "cal_text": "الموديل يتوقع أقل من الواقع بشوي: متوسط توقعه {m} والفعلي {o} (Brier {b}). السبب إن نسبة عدم التجديد ترتفع مع الوقت، وكل fold يتدرب على فترة أقدم وأقل. ما يغير القرار هنا لأن الـ capacity هي اللي تحدد الـ threshold، بس هو سبب إضافي لتحديث الموديل دورياً.",
        "coverage": "نسبة الاتصال", "net_value": "صافي القيمة (ريال)", "precision": "Precision", "recall": "Recall",
        "predicted": "الاحتمال المتوقع", "observed": "النسبة الفعلية", "capacity_l": "capacity", "breakeven_l": "التعادل", "current": "الحالية",
        "sl_h": "Recall لكل شريحة تحت سياستين", "sl_family": "نوع الشريحة",
        "fam": {"plan": "خطة الاشتراك", "tenure_bucket": "مدة العضوية", "club": "النادي"},
        "sl_note": "الأولى threshold واحد للكل، والثانية (التغيير اللي جربناه) أعلى نسبة داخل كل خطة اشتراك لحالها. نفس التغطية الإجمالية.",
        "pol_global": "threshold واحد للكل", "pol_perplan": "حسب كل خطة",
        "c_slice": "الشريحة", "c_n": "العدد", "c_rate": "نسبة عدم التجديد", "c_rg": "Recall (واحد)", "c_rp": "Recall (لكل خطة)", "c_vg": "القيمة (واحد)", "c_vp": "القيمة (لكل خطة)",
        "weak": "<b>أضعف شريحة: الاشتراك الشهري.</b> الموديل يلتقط {r1} بس منهم مقابل {ro} للكل. جربنا أول شي إضافة visits_trend وما تغير شي (AP {a1} ← {a2})، لأنه مجموع خطي لعمودين موجودين أصلاً. الارتباط بين الزيارات وعدم التجديد متشابه في كل الخطط، فالمشكلة إن نسبتهم الأساسية أقل. لما جربنا الـ threshold لكل خطة، الـ recall الشهري صار {r2}، بس القيمة الإجمالية نزلت من {v1} إلى {v2}، فأبقينا الـ threshold الواحد.",
        "ci_note": "gradient boosting (المنافس) ناقص logistic regression في AP، على نفس صفوف فترة الاختبار. فترة ثقة 95% من 10,000 bootstrap، والحد الأدنى للتحسن اللي يستاهل محدد مسبقاً.",
        "ci_lbl": "فترة الثقة (95٪)", "mwe": "الحد الأدنى للتحسن", "zero": "لا فرق", "diff": "الفرق في AP",
        "ci_bad": "✕ الفرق {d} بفترة ثقة [{lo}, {hi}]. الفترة كلها تحت الصفر، يعني المنافس أسوأ بثقة، وبعيد عن +{m} المطلوبة. <b>القرار: ما نعتمد المنافس ونبقى على logistic regression.</b>",
        "ci_mid": "الفرق {d} بفترة ثقة [{lo}, {hi}]. الفترة ما تتجاوز +{m}، فما فيه دليل كافي. <b>القرار: نبقى على logistic regression.</b>",
        "ci_good": "✓ الفرق {d} بفترة ثقة [{lo}, {hi}]، والفترة كلها فوق +{m}. <b>القرار: نعتمد المنافس.</b>",
        "fn_h": "لو فاتنا عضو (false negative)", "fn": "العضو يطلع بدون أي عرض. وادي تخسر 600 ريال، والعضو يخسر فرصة يبقى بعرض كان ممكن يبيه.",
        "fp_h": "لو اتصلنا بدون داعي (false positive)", "fp": "25 ريال من وقت الموظف، وعضو مخلص يجيه اتصال «هل بتطلع؟» ممكن يضايقه.",
        "min_h": "البيانات الضرورية بس", "min": "استبعدنا المعرّفات والتسريب. تجربة الحذف: بدون age يصير AP {a}، بدون joined_channel {j}، وبدون payment_method {p} (مقابل {f}). كلها تفيد فأبقيناها. بس age معلومة شخصية، فلازم قبل التشغيل نتأكد إن الـ recall ما يظلم فئة عمرية.",
        "lim_h": "حدود التحقق",
        "lims": [
            "ما نعرف الأثر السببي للاتصال: نسبة النجاح 1 من 4 والتكاليف مُعطاة، ما قسناها.",
            "البيانات تتغير: نسبة عدم التجديد ارتفعت من {a} إلى {b}، فالـ threshold الثابت تجاوز الـ capacity في فترة الاختبار ({c}).",
            "ما جربنا أندية أو خطط أو قنوات جديدة ما شافها الموديل.",
            "فيه 75 صف يتكرر فيها نفس العضو بنفس التاريخ وبيانات مختلفة، والأغلب إنه تصادم في المعرّفات. أبقيناها، والتقسيم الزمني يحطها في نفس الجهة دايماً.",
            "فترة اختبار وحدة (3 شهور تقريباً)، وعشان كذا المقارنة فيها فترة ثقة.",
        ],
        "repro_h": "إعادة التشغيل", "repro": "seed ثابت (201) وملف قفل (uv.lock) ونسخة Python مثبتة. نفس الأوامر تطلع نفس الأرقام بالضبط من نسخة نظيفة.",
        "overall": "الكل", "table": "عرض الجدول",
    },
    "en": {
        "page": "Wadi capstone results",
        "title": "Which members won't renew, and who should we call?",
        "sub": "Results of the Wadi Fitness Clubs non-renewal project, ordered by the nine requirements. Change capacity or the threshold in the sidebar and every number and chart is recomputed from the model's own predictions.",
        "side_view": "View", "lang": "Language", "run": "Results of which run?", "run_main": "Official results (reports)",
        "side_decision": "Decision rule", "capacity": "Share of members the team can call (capacity)",
        "mode": "Threshold mode", "mode_auto": "Auto from costs", "mode_manual": "Manual",
        "thr": "Threshold (p*)", "reset": "Reset to original settings",
        "side_rerun": "Retrain with different settings", "rerun_note": "Changing the test start or the number of folds needs retraining (about 30 seconds). Results go to runs/ and leave the official ones untouched.",
        "test_start": "Test block starts", "folds": "Number of folds", "rerun_btn": "Run the pipeline", "running": "Training…",
        "rerun_done": "Run finished: {d}", "rerun_fail": "The run failed. Details:",
        "b_run": "Run: {r}", "b_settings": "test from {t} · {f} folds", "b_whatif": "What-if scenario: official numbers use the original settings",
        "k_hero": "Expected net saving on the test block", "k_hero_sub": "vs <b class='{c}'>{v}</b> for the simple visits rule",
        "k_calls": "Calls made", "k_calls_sub": "{p} of expiring memberships",
        "k_recall": "Share of lapsers caught", "k_recall_sub": "{n} of {m} members",
        "k_fa": "Unneeded calls", "k_fa_sub": "members who would have renewed anyway",
        "k_ap": "Ranking quality (AP)", "k_ap_sub": "vs {v} if we picked at random",
        "tabs": ["1 · Framing", "2 · Baselines", "3 · Validation", "4 · Leakage", "5 · Models", "6 · Threshold", "7 · Slices", "8 · Comparison", "9 · Responsible use"],
        "req": "Requirement {n}: {name}",
        "f_decision": "Decision", "f_decision_v": "Call a member with a retention offer before their membership ends, or not",
        "f_target": "Target", "f_target_v": "lapsed = 1 if not renewed",
        "f_unit": "Unit and moment", "f_unit_v": "One membership just before period_end, using only what is known then",
        "f_pop": "Population", "f_pop_v": "Every expiring membership: {n} rows, {m} members",
        "f_costs": "Costs", "f_costs_v": "Call SAR {c} · works 1 in 4 · a lapse costs SAR {l} · can call {cap}",
        "f_excl": "Excluded columns", "f_excl_v": "row_id, member_id (identifiers) · period_end (split only) · exit_survey_score, member_lapse_rate (leakage)",
        "split_h": "Chronological split", "dev": "Dev period", "test": "Test block",
        "split_note": "The dev period drives every decision; the test block is opened once at the end.",
        "base_note": "All policies on the same out-of-fold validation rows; they follow the sidebar.",
        "p_nobody": "Call nobody (no action)", "p_rule": "Rule: visits in last 30 days ≤ {k}", "p_model": "Model at p*",
        "rule_why": "<b>Why ≤ {k} visits?</b> That group is {s} of members and lapses at {r} against {b} overall, about twice the base rate, and an agent can apply it from a printed list.",
        "c_policy": "Policy", "c_calls": "Calls", "c_cov": "Coverage", "c_recall": "Recall", "c_fa": "False alarms",
        "c_value": "Net value (SAR)", "c_rows": "Rows", "c_ap": "AP",
        "pipe_h": "Pipeline",
        "pipe": [
            "Numeric columns: median imputation, then StandardScaler.",
            "Categorical columns: most-frequent imputation, then one-hot encoding.",
            "All preparation is fit on training rows only in each fold, inside one Pipeline.",
            "Gradient boosting handles missing values and categories natively.",
            "Validation is chronological, not random: each fold trains on dates before the dates it validates on, because real use predicts the next period from the past.",
            "Folds are cut on dates, not rows, so no day is split between training and validation.",
        ],
        "folds_h": "Folds (expanding window)", "folds_note": "Training grows with each fold; validation always comes after it in time.",
        "train": "Train", "validation": "Validation", "fold": "Fold",
        "leak_h": "How each leak was found",
        "leak1": "<b>⚠ exit_survey_score</b><br>An exit survey, so it only exists after a member leaves. It is 0 for all {a} renewed rows and 1–5 for all {b} lapsed rows: perfect separation.",
        "leak2": "<b>⚠ member_lapse_rate</b><br>Constant per member across all their rows regardless of date ({m} members), and exactly equal to the member's observed lapse rate for {e} of members (correlation {c}). It is the target averaged over the member's rows, future ones included.",
        "leak_chart": "Score before and after removing the leaks", "leak_note": "Logistic regression AP on the same folds. AP = 1 means the model is cheating.",
        "m_mean": "Mean ± standard deviation", "m_mean_note": "Dot = mean; whisker = ± one standard deviation.",
        "m_folds": "Fold by fold", "m_folds_note": "Logistic regression beats gradient boosting on every fold, not just on average.",
        "m_hgb": "Gradient-boosted settings compared", "m_hgb_note": "Same folds. The last three settings are within about 0.001 AP (noise), and none reaches the linear model.",
        "thr_explain": "A call pays if 0.25 × {l} × p > {c}, so p > {be}. Staying within capacity needs p ≥ {cap}. The threshold is the larger: <b>{p}</b>.",
        "thr_manual": "Threshold fixed manually at <b>{p}</b>. (Break-even {be}, capacity cut-off {cap}.)",
        "pol_dev": "Validation rows (dev, out-of-fold)", "pol_test": "Test block", "pol_test_rule": "Test block: rule", "pol_test_none": "Test block: call nobody",
        "value_h": "Net value by share called", "value_note": "Highest risk called first. Vertical lines = capacity and break-even; dot = current policy.",
        "pr_h": "Precision-recall", "pr_note": "Out-of-fold predictions. Horizontal line = base lapse rate; dot = current threshold.",
        "cal_h": "Calibration: are the probabilities honest?",
        "cal_text": "The model under-predicts slightly: mean prediction {m} vs observed {o} (Brier {b}). The lapse rate rises over time and each fold trains on earlier, lower-rate periods. It does not change the decision here, because capacity sets the threshold, but it is one more reason to refresh the model regularly.",
        "coverage": "Share called", "net_value": "Net value (SAR)", "precision": "Precision", "recall": "Recall",
        "predicted": "Predicted probability", "observed": "Observed rate", "capacity_l": "capacity", "breakeven_l": "break-even", "current": "current",
        "sl_h": "Recall per slice under two policies", "sl_family": "Slice by",
        "fam": {"plan": "Plan", "tenure_bucket": "Tenure", "club": "Club"},
        "sl_note": "Global = one threshold for everyone. Per-plan (the change tested) = top share within each plan separately. Same total coverage.",
        "pol_global": "Global threshold", "pol_perplan": "Per-plan capacity",
        "c_slice": "Slice", "c_n": "n", "c_rate": "Lapse rate", "c_rg": "Recall (global)", "c_rp": "Recall (per-plan)", "c_vg": "Value (global)", "c_vp": "Value (per-plan)",
        "weak": "<b>Weakest slice: monthly plans.</b> The model catches only {r1} of them against {ro} overall. Adding visits_trend first changed nothing (AP {a1} → {a2}), since it is a linear combination of two existing columns. Visits relate to lapsing the same way in every plan; monthly just has a lower base rate. A per-plan threshold lifts monthly recall to {r2}, but total value falls from {v1} to {v2}, so the global threshold stays.",
        "ci_note": "Gradient boosting (challenger) minus logistic regression in AP, on the same test-block rows. 95% interval from 10,000 paired bootstrap resamples; the minimum worthwhile effect was fixed beforehand.",
        "ci_lbl": "95% interval", "mwe": "Minimum worthwhile effect", "zero": "No difference", "diff": "Difference in AP",
        "ci_bad": "✕ Difference {d}, 95% interval [{lo}, {hi}]. The whole interval is below zero, so the challenger is confidently worse and far from the +{m} required. <b>Decision: do not adopt it; keep logistic regression.</b>",
        "ci_mid": "Difference {d}, 95% interval [{lo}, {hi}]. The interval does not clear +{m}, so the evidence is not enough. <b>Decision: keep logistic regression.</b>",
        "ci_good": "✓ Difference {d}, 95% interval [{lo}, {hi}], entirely above +{m}. <b>Decision: adopt the challenger.</b>",
        "fn_h": "A missed member (false negative)", "fn": "The member leaves with no offer. Wadi loses SAR 600 and the member loses an offer they may have wanted.",
        "fp_h": "An unneeded call (false positive)", "fp": "SAR 25 of agent time, and a loyal member gets an \"are you leaving?\" call that may feel unwelcome.",
        "min_h": "Only the data needed", "min": "Identifiers and leaks are excluded. Ablation: without age AP is {a}, without joined_channel {j}, without payment_method {p} (vs {f}). Each earns its place. Age is personal, so recall by age group should be checked before deployment.",
        "lim_h": "What this validation does not show",
        "lims": [
            "The causal effect of a call: the 1-in-4 success rate and the costs are given, not measured.",
            "Drift: the lapse rate rose from {a} to {b}, so the fixed threshold overshot capacity on the test block ({c}).",
            "Unseen clubs, plans or channels were not tested.",
            "75 rows share a member and date with another row but differ elsewhere, most likely ID collisions. They were kept; date-based splits keep each pair on one side.",
            "A single test period (about 3 months), which is why the comparison reports an interval.",
        ],
        "repro_h": "Rerun", "repro": "Fixed seed (201), lock file (uv.lock) and pinned Python. The same commands reproduce the exact numbers from a clean clone.",
        "overall": "Overall", "table": "Show table",
    },
}
REQ_NAMES = ["Frame the task", "Establish baselines", "Prepare and validate", "Audit leakage",
             "Train and compare models", "Evaluate and set a threshold", "Analyse errors",
             "Compare with uncertainty", "Responsible use and reproducibility"]
MODEL_NAMES = {"logistic_regression": "Logistic regression", "gradient_boosted_trees": "Gradient-boosted trees",
               "card_rule_low_visits": "Card rule", "majority_no_action": "Majority / no action"}
MODEL_COLORS = {"logistic_regression": S1, "gradient_boosted_trees": S2, "card_rule_low_visits": S3, "majority_no_action": S4}


LANG = "ar"   # set once per script run, right after the language radio


def tr(key: str, **kw):
    s = TXT[LANG].get(key, TXT["en"].get(key, key))
    if isinstance(s, str) and kw:
        s = s.format(**{k: f"⁨{v}⁩" for k, v in kw.items()})
    return s


def is_ar() -> bool:
    return LANG == "ar"


def _half_up(v: float, d: int) -> str:
    """Round half away from zero (49.25 -> 49.3), the convention used in the README; Python's
    own formatting rounds halves to even (49.25 -> 49.2)."""
    q = Decimal(1).scaleb(-d)
    return str(Decimal(repr(round(float(v), 10))).quantize(q, rounding=ROUND_HALF_UP))


pct = lambda v, d=1: _half_up(v * 100, d) + "%"
num = lambda v, d=3: _half_up(v, d)
integer = lambda v: f"{v:,.0f}"
signed = lambda v, d=4: ("+" if v > 0 else "−" if v < 0 else "") + _half_up(abs(v), d)


def sar(v: float) -> str:
    return f"{v:,.0f} ريال" if is_ar() else f"SAR {v:,.0f}"


def md(html_text: str) -> None:
    st.markdown(html_text, unsafe_allow_html=True)


def callout(kind: str, html_text: str) -> None:
    md(f'<div class="callout {kind}">{html_text}</div>')


def html_table(df: pd.DataFrame, numeric: set[str], highlight: int | None = None) -> None:
    head = "".join(f'<th class="{"n" if c in numeric else ""}">{html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        cells = "".join(f'<td class="{"n" if c in numeric else ""}">{html.escape(str(r[c]))}</td>' for c in df.columns)
        rows.append(f'<tr class="{"hl" if i == highlight else ""}">{cells}</tr>')
    md(f'<table class="t"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>')


def chart(c: alt.Chart, height: int = 300) -> None:
    c = (
        c.properties(height=height)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelColor=TEXT2, titleColor=TEXT2,
                        labelFontSize=12, titleFontSize=12, titleFontWeight="normal", labelFont=FONT, titleFont=FONT,
                        labelLimit=260)
        .configure_legend(orient="top", labelColor=TEXT2, labelFont=FONT, labelFontSize=12, title=None, symbolStrokeWidth=2)
        .configure_text(font=FONT)
    )
    st.altair_chart(c, use_container_width=True, theme=None)


# ----------------------------------------------------------------------------- data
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


# ----------------------------------------------------------------------------- page
st.set_page_config(page_title="Wadi capstone", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.session_state.setdefault("lang", "ar")
LANG = st.session_state["lang"]
md(CSS)

dirs = run_dirs()
if not dirs:
    st.error("No results yet. Run `uv run python -m capstone.run_all` first.")
    st.stop()
start = cli_run()
if "_pending_run" in st.session_state:          # set by the retrain button on the previous run
    st.session_state.run_dir = st.session_state.pop("_pending_run")
    st.session_state._defaults_for = None
if "run_dir" not in st.session_state:
    st.session_state.run_dir = str((ROOT / start).resolve() if start and not start.is_absolute() else (start or dirs[0]))
label_of = lambda d: tr("run_main") if Path(d).resolve() == (ROOT / "reports").resolve() else Path(d).name

with st.sidebar:
    LANG = st.radio("اللغة · Language", ["ar", "en"], key="lang", horizontal=True,
                    format_func=lambda v: "العربية" if v == "ar" else "English")
    if is_ar():
        md(RTL_CSS)
    options = [str(d) for d in dirs]
    if st.session_state.run_dir not in options:
        options.insert(0, st.session_state.run_dir)
    st.selectbox(tr("run"), options, key="run_dir", format_func=label_of)

_data_file = Path(st.session_state.run_dir) / DATA_NAME
P = load(str(_data_file), _data_file.stat().st_mtime)
C, D, SET = P["costs"], P["data"], P["settings"]
O, TB = P["oof_df"], P["test_df"]
SAVE = C["save_rate"] * C["lapse"]

# per-run defaults for the sliders
if st.session_state.get("_defaults_for") != st.session_state.run_dir:
    st.session_state.cap_pct = int(round(SET["capacity"] * 100))
    st.session_state.mode = "manual" if SET.get("fixed_threshold") is not None else "auto"
    st.session_state.thr_manual = float(SET["fixed_threshold"] or P["threshold"]["chosen_threshold"])
    st.session_state._defaults_for = st.session_state.run_dir


def reset() -> None:
    st.session_state._defaults_for = None


with st.sidebar:
    st.subheader(tr("side_decision"))
    st.slider(tr("capacity"), 5, 60, key="cap_pct", step=1, format="%d%%")
    st.radio(tr("mode"), ["auto", "manual"], key="mode", horizontal=True,
             format_func=lambda v: tr("mode_auto") if v == "auto" else tr("mode_manual"))
    st.slider(tr("thr"), 0.05, 0.90, key="thr_manual", step=0.005, format="%.3f", disabled=st.session_state.mode == "auto")
    st.button(tr("reset"), on_click=reset, use_container_width=True)

    with st.expander(tr("side_rerun")):
        st.caption(tr("rerun_note"))
        lo, hi = dt.date(2025, 6, 1), dt.date(2026, 6, 1)
        ts = st.date_input(tr("test_start"), value=dt.date.fromisoformat(SET["test_start"]), min_value=lo, max_value=hi)
        nf = st.number_input(tr("folds"), min_value=2, max_value=10, value=int(SET["folds"]), step=1)
        if st.button(tr("rerun_btn"), type="primary", use_container_width=True):
            name = f"test{ts.isoformat()}_folds{nf}_cap{st.session_state.cap_pct}"
            out = ROOT / "runs" / name
            with st.spinner(tr("running")):
                res = subprocess.run(
                    [sys.executable, "-m", "capstone.run_all", "--test-start", ts.isoformat(), "--folds", str(nf),
                     "--capacity", str(st.session_state.cap_pct / 100), "--out-dir", str(out)],
                    cwd=ROOT, capture_output=True, text=True,
                )
            if res.returncode == 0:
                st.session_state._pending_run = str(out)
                st.rerun()
            else:
                st.error(tr("rerun_fail"))
                st.code(res.stderr[-2000:])

# ----------------------------------------------------------------------------- live policy
capacity = st.session_state.cap_pct / 100
cap_thr = float(np.quantile(O["proba"], 1 - capacity))
p_star = max(C["breakeven"], cap_thr) if st.session_state.mode == "auto" else float(st.session_state.thr_manual)
is_default = (st.session_state.mode == ("manual" if SET.get("fixed_threshold") is not None else "auto")
              and abs(capacity - SET["capacity"]) < 1e-9
              and (st.session_state.mode == "auto" or abs(p_star - SET["fixed_threshold"]) < 1e-9))

y_dev, y_test = O["y_true"].to_numpy(), TB["y_true"].to_numpy()
dev_called, test_called = O["proba"].to_numpy() >= p_star, TB["proba"].to_numpy() >= p_star
rule_dev = O["visits_last_30d"].to_numpy() <= C["rule_visits"]
rule_test = TB["visits_last_30d"].to_numpy() <= C["rule_visits"]
dev_pol, test_pol = ev(y_dev, dev_called), ev(y_test, test_called)
rule_dev_pol, rule_test_pol = ev(y_dev, rule_dev), ev(y_test, rule_test)
none_dev, none_test = ev(y_dev, np.zeros_like(dev_called)), ev(y_test, np.zeros_like(test_called))

# ----------------------------------------------------------------------------- header + KPIs
md(f'<div class="hero-title">{tr("title")}</div><p class="hero-sub">{tr("sub")}</p>')
badges = [f'<span class="badge">{tr("b_run", r=html.escape(label_of(st.session_state.run_dir)))}</span>',
          f'<span class="badge">{tr("b_settings", t=SET["test_start"], f=SET["folds"])}</span>']
if not is_default:
    badges.append(f'<span class="badge warn">{tr("b_whatif")}</span>')
md(f'<div class="badges">{"".join(badges)}</div>')

tp_test = int(y_test[test_called].sum())
kpis = [
    ("kpi hero", tr("k_hero"), sar(test_pol["net_value_sar"]),
     tr("k_hero_sub", c="good" if test_pol["net_value_sar"] >= rule_test_pol["net_value_sar"] else "bad", v=sar(rule_test_pol["net_value_sar"]))),
    ("kpi", tr("k_calls"), integer(test_pol["n_called"]), tr("k_calls_sub", p=pct(test_pol["coverage"]))),
    ("kpi", tr("k_recall"), pct(test_pol["recall_of_lapsers"]), tr("k_recall_sub", n=integer(tp_test), m=integer(y_test.sum()))),
    ("kpi", tr("k_fa"), integer(test_pol["false_alarms"]), tr("k_fa_sub")),
    ("kpi", tr("k_ap"), num(P["comparison"]["test_ap_logistic_regression"]), tr("k_ap_sub", v=num(D["test_rate"]))),
]
md('<div class="kpis">' + "".join(
    f'<div class="{cls}"><div class="lbl">{lbl}</div><div class="val">{val}</div><div class="sub">{sub}</div></div>'
    for cls, lbl, val, sub in kpis) + "</div>")

tabs = st.tabs(tr("tabs"))


def req(n: int) -> None:
    md(f'<div class="req">{tr("req", n=n, name=REQ_NAMES[n - 1])}</div>')


def policy_rows(items: list[tuple[str, dict]], with_rows: bool = False, ap: list[float] | None = None) -> pd.DataFrame:
    out = []
    for i, (name, pol) in enumerate(items):
        row = {tr("c_policy"): name}
        if with_rows:
            row[tr("c_rows")] = integer(pol["n"])
        if ap is not None:
            row[tr("c_ap")] = num(ap[i])
        row.update({tr("c_calls"): integer(pol["n_called"]), tr("c_cov"): pct(pol["coverage"]),
                    tr("c_recall"): pct(pol["recall_of_lapsers"]), tr("c_fa"): integer(pol["false_alarms"]),
                    tr("c_value"): integer(pol["net_value_sar"])})
        out.append(row)
    return pd.DataFrame(out)


# 1 ----------------------------------------------------------------------------- framing
with tabs[0]:
    req(1)
    cards = [("f_decision", tr("f_decision_v")), ("f_target", tr("f_target_v")), ("f_unit", tr("f_unit_v")),
             ("f_pop", tr("f_pop_v", n=integer(D["rows"]), m=integer(D["members"]))),
             ("f_costs", tr("f_costs_v", c=int(C["call"]), l=int(C["lapse"]), cap=pct(SET["capacity"], 0))),
             ("f_excl", tr("f_excl_v"))]
    md('<div class="grid3">' + "".join(f'<div class="card"><div class="k">{tr(k)}</div><div class="v">{v}</div></div>' for k, v in cards) + "</div>")
    st.subheader(tr("split_h"))
    st.caption(tr("split_note"))
    split = pd.DataFrame([
        {"part": tr("dev"), "start": D["dev_start"], "end": D["dev_end"], "rows": D["dev_rows"], "rate": D["dev_rate"], "c": S1},
        {"part": tr("test"), "start": D["test_start"], "end": D["test_end"], "rows": D["test_rows"], "rate": D["test_rate"], "c": S2},
    ])
    split["label"] = split.apply(lambda r: f'{integer(r["rows"])} · {pct(r["rate"])}', axis=1)
    base = alt.Chart(split).encode(y=alt.Y("part:N", title=None, sort=None))
    bars = base.mark_bar(height=26, cornerRadius=4).encode(
        x=alt.X("start:T", title=None, axis=alt.Axis(format="%Y-%m", tickCount={"interval": "month", "step": 3})), x2="end:T",
        color=alt.Color("c:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("part:N", title=""), alt.Tooltip("start:T", format="%Y-%m-%d"), alt.Tooltip("end:T", format="%Y-%m-%d"),
                 alt.Tooltip("rows:Q", format=","), alt.Tooltip("rate:Q", format=".1%", title="lapse rate")])
    text = base.mark_text(align="left", dx=8, color="white", fontWeight=600).encode(x="start:T", text="label:N")
    chart(bars + text, 110)

# 2 ----------------------------------------------------------------------------- baselines
with tabs[1]:
    req(2)
    st.caption(tr("base_note"))
    ap_rule = average_precision_score(y_dev, rule_dev.astype(float))
    df_base = policy_rows([(tr("p_nobody"), none_dev), (tr("p_rule", k=C["rule_visits"]), rule_dev_pol), (tr("p_model"), dev_pol)],
                          ap=[float(y_dev.mean()), ap_rule, P["oof_ap"]])
    html_table(df_base, set(df_base.columns[1:]), highlight=2)
    r = next(x for x in P["supporting"]["rule_exploration"] if x["rule"].endswith(f"<= {C['rule_visits']}"))
    callout("info", tr("rule_why", k=C["rule_visits"], s=pct(r["share_flagged"]), r=pct(r["lapse_rate_flagged"]), b=pct(D["dev_rate"])))
    cmp = pd.DataFrame([
        {"policy": tr("p_nobody"), "value": none_dev["net_value_sar"], "c": S4},
        {"policy": tr("p_rule", k=C["rule_visits"]), "value": rule_dev_pol["net_value_sar"], "c": S3},
        {"policy": tr("p_model"), "value": dev_pol["net_value_sar"], "c": S1},
    ])
    b = alt.Chart(cmp).encode(y=alt.Y("policy:N", sort=None, title=None),
                              x=alt.X("value:Q", title=tr("c_value"), axis=alt.Axis(format=",.0f")))
    chart(b.mark_bar(height=22, cornerRadiusEnd=4).encode(color=alt.Color("c:N", scale=None), tooltip=[alt.Tooltip("policy:N", title=""), alt.Tooltip("value:Q", format=",.0f")])
          + b.mark_text(align="left", dx=6, color=TEXT).encode(text=alt.Text("value:Q", format=",.0f")), 160)

# 3 ----------------------------------------------------------------------------- validation
with tabs[2]:
    req(3)
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        st.subheader(tr("pipe_h"))
        md("<ul>" + "".join(f"<li>{line}</li>" for line in tr("pipe")) + "</ul>")
    with c2:
        st.subheader(tr("folds_h"))
        st.caption(tr("folds_note"))
        cv = pd.DataFrame(P["cv"])
        lr = cv[cv["candidate"] == "logistic_regression"]
        rows = []
        for _, f in lr.iterrows():
            name = f"{tr('fold')} {f['fold']}"
            rows.append({"row": name, "part": tr("train"), "start": D["dev_start"], "end": f["train_end"], "n": f["n_train"]})
            rows.append({"row": name, "part": tr("validation"), "start": f["val_start"], "end": f["val_end"], "n": f["n_val"]})
        rows.append({"row": "Test", "part": tr("test"), "start": D["test_start"], "end": D["test_end"], "n": D["test_rows"]})
        g = pd.DataFrame(rows)
        chart(alt.Chart(g).mark_bar(height=14, cornerRadius=3).encode(
            y=alt.Y("row:N", sort=None, title=None),
            x=alt.X("start:T", title=None, axis=alt.Axis(format="%Y-%m", tickCount={"interval": "month", "step": 3})), x2="end:T",
            color=alt.Color("part:N", scale=alt.Scale(domain=[tr("train"), tr("validation"), tr("test")], range=[S1, S2, S3])),
            tooltip=[alt.Tooltip("row:N", title=""), alt.Tooltip("part:N", title=""), alt.Tooltip("start:T", format="%Y-%m-%d"),
                     alt.Tooltip("end:T", format="%Y-%m-%d"), alt.Tooltip("n:Q", format=",", title=tr("c_rows"))]), 260)

# 4 ----------------------------------------------------------------------------- leakage
with tabs[3]:
    req(4)
    L = P["leakage"]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader(tr("leak_h"))
        callout("bad", tr("leak1", a=integer(L["exit_survey"]["zero_renewed"]), b=integer(L["exit_survey"]["nonzero_lapsed"])))
        callout("bad", tr("leak2", m=integer(L["member_rate"]["members"]), e=pct(L["member_rate"]["share_exactly_equal"]),
                         c=num(L["member_rate"]["correlation"])))
    with c2:
        st.subheader(tr("leak_chart"))
        st.caption(tr("leak_note"))
        ls = pd.DataFrame(L["scores"])
        ls["final"] = ls.index == len(ls) - 1
        b = alt.Chart(ls).encode(y=alt.Y("version:N", sort=None, title=None), x=alt.X("mean_ap:Q", title="Average precision", scale=alt.Scale(domain=[0, 1.15]), axis=alt.Axis(values=[0, .2, .4, .6, .8, 1])))
        chart(b.mark_bar(height=18, cornerRadiusEnd=4).encode(
                color=alt.condition("datum.final", alt.value(S1), alt.value(MUTED)),
                tooltip=[alt.Tooltip("version:N", title=""), alt.Tooltip("mean_ap:Q", format=".3f", title="mean AP"), alt.Tooltip("std_ap:Q", format=".3f", title="std")])
              + b.mark_text(align="left", dx=6, color=TEXT).encode(text=alt.Text("mean_ap:Q", format=".3f")), 250)
        with st.expander(tr("table")):
            html_table(ls[["version", "mean_ap", "std_ap"]].assign(mean_ap=ls["mean_ap"].map(num), std_ap=ls["std_ap"].map(num)),
                       {"mean_ap", "std_ap"}, highlight=len(ls) - 1)

# 5 ----------------------------------------------------------------------------- models
with tabs[4]:
    req(5)
    cv = pd.DataFrame(P["cv"])
    stats = (cv.groupby("candidate").agg(ap=("average_precision", "mean"), sd=("average_precision", "std"),
                                         auc=("roc_auc", "mean"), aucsd=("roc_auc", "std")).reset_index())
    order = list(MODEL_NAMES)
    stats["name"] = stats["candidate"].map(MODEL_NAMES)
    stats = stats.set_index("candidate").loc[order].reset_index()
    stats["lo"], stats["hi"] = stats["ap"] - stats["sd"], stats["ap"] + stats["sd"]
    color = alt.Color("name:N", scale=alt.Scale(domain=[MODEL_NAMES[m] for m in order], range=[MODEL_COLORS[m] for m in order]), legend=None)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader(tr("m_mean"))
        st.caption(tr("m_mean_note"))
        b = alt.Chart(stats).encode(y=alt.Y("name:N", sort=None, title=None))
        tip = [alt.Tooltip("name:N", title=""), alt.Tooltip("ap:Q", format=".3f", title="mean AP"), alt.Tooltip("sd:Q", format=".3f", title="std"),
               alt.Tooltip("auc:Q", format=".3f", title="ROC-AUC")]
        chart(b.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", title="Average precision", scale=alt.Scale(domain=[0, 0.7])), x2="hi:Q", color=color)
              + b.mark_point(filled=True, size=130, opacity=1, stroke="white", strokeWidth=2).encode(x="ap:Q", color=color, tooltip=tip)
              + b.mark_text(align="left", dx=12, dy=-10, color=TEXT).encode(x="ap:Q", text=alt.Text("ap:Q", format=".3f")), 260)
    with c2:
        st.subheader(tr("m_folds"))
        st.caption(tr("m_folds_note"))
        cv["name"] = cv["candidate"].map(MODEL_NAMES)
        lc = alt.Color("name:N", scale=alt.Scale(domain=[MODEL_NAMES[m] for m in order], range=[MODEL_COLORS[m] for m in order]),
                       legend=alt.Legend(title=None, orient="top", columns=2))
        base = alt.Chart(cv).encode(x=alt.X("fold:O", title=tr("fold"), axis=alt.Axis(labelAngle=0)),
                                    y=alt.Y("average_precision:Q", title="AP", scale=alt.Scale(domain=[0, 0.7])), color=lc)
        chart(base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=70, opacity=1, stroke="white", strokeWidth=1.5).encode(
            tooltip=[alt.Tooltip("name:N", title=""), alt.Tooltip("fold:O"), alt.Tooltip("average_precision:Q", format=".3f", title="AP")]), 260)
    st.subheader(tr("m_hgb"))
    st.caption(tr("m_hgb_note"))
    hg = pd.DataFrame(P["supporting"]["hgb_configurations"])
    dash = lambda v, f: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f(v)
    hgt = pd.DataFrame({
        "": hg["configuration"],
        "leaves": hg["max_leaf_nodes"].map(lambda v: dash(v, lambda x: f"{x:.0f}")),
        "learning rate": hg["learning_rate"].map(lambda v: dash(v, lambda x: f"{x:g}")),
        "L2": hg["l2_regularization"].map(lambda v: dash(v, lambda x: f"{x:g}")),
        "min leaf": hg["min_samples_leaf"].map(lambda v: dash(v, lambda x: f"{x:.0f}")),
        "Mean AP": hg["mean_ap"].map(num), "Std": hg["std_ap"].map(num),
    })
    html_table(hgt, set(hgt.columns[1:]), highlight=int(hg.index[hg["configuration"].str.startswith("final")][0]))

# 6 ----------------------------------------------------------------------------- threshold
with tabs[5]:
    req(6)
    if st.session_state.mode == "auto":
        callout("info", tr("thr_explain", l=int(C["lapse"]), c=int(C["call"]), be=num(C["breakeven"]), cap=num(cap_thr), p=num(p_star)))
    else:
        callout("info", tr("thr_manual", p=num(p_star), be=num(C["breakeven"]), cap=num(cap_thr)))
    pol = policy_rows([(tr("pol_dev"), dev_pol), (tr("pol_test"), test_pol), (tr("pol_test_rule"), rule_test_pol), (tr("pol_test_none"), none_test)],
                      with_rows=True)
    html_table(pol, set(pol.columns[1:]), highlight=1)

    order_idx = np.argsort(-O["proba"].to_numpy(), kind="mergesort")
    tp = np.cumsum(y_dev[order_idx])
    k = np.arange(1, len(order_idx) + 1)
    step = max(1, len(k) // 300)
    curve = pd.DataFrame({"coverage": k / len(k), "value": SAVE * tp - C["call"] * k}).iloc[::step]
    be_cov = float((O["proba"] >= C["breakeven"]).mean())
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader(tr("value_h"))
        st.caption(tr("value_note"))
        line = alt.Chart(curve).mark_line(strokeWidth=2, color=S1).encode(
            x=alt.X("coverage:Q", title=tr("coverage"), axis=alt.Axis(format="%")),
            y=alt.Y("value:Q", title=tr("net_value"), axis=alt.Axis(format="~s")),
            tooltip=[alt.Tooltip("coverage:Q", format=".1%"), alt.Tooltip("value:Q", format=",.0f", title="SAR")])
        vl = pd.DataFrame({"x": [capacity, be_cov], "label": [f"{tr('capacity_l')} {pct(capacity, 0)}", tr("breakeven_l")]})
        rules = alt.Chart(vl).mark_rule(color=TEXT2).encode(x="x:Q")
        rule_txt = alt.Chart(vl).mark_text(align="left", dx=4, dy=-6, color=TEXT, baseline="bottom").encode(x="x:Q", y=alt.value(14), text="label:N")
        pt = pd.DataFrame({"x": [dev_pol["coverage"]], "y": [dev_pol["net_value_sar"]], "label": [sar(dev_pol["net_value_sar"])]})
        dot = alt.Chart(pt).mark_point(filled=True, size=150, color=S2, opacity=1, stroke="white", strokeWidth=2).encode(x="x:Q", y="y:Q")
        dot_txt = alt.Chart(pt).mark_text(align="left", dx=10, dy=-10, color=TEXT, fontWeight=600).encode(x="x:Q", y="y:Q", text="label:N")
        chart(line + rules + rule_txt + dot + dot_txt, 300)
    with c2:
        st.subheader(tr("pr_h"))
        st.caption(tr("pr_note"))
        prec, rec, _ = precision_recall_curve(y_dev, O["proba"])
        pr = pd.DataFrame({"recall": rec, "precision": prec}).iloc[:: max(1, len(rec) // 400)]
        cur = pd.DataFrame({"recall": [dev_pol["recall_of_lapsers"]],
                            "precision": [(y_dev[dev_called].sum() / dev_called.sum()) if dev_called.sum() else 0],
                            "label": [f"p* = {num(p_star)}"]})
        base_rate = pd.DataFrame({"y": [y_dev.mean()]})
        chart(alt.Chart(pr).mark_line(strokeWidth=2, color=S1).encode(
                  x=alt.X("recall:Q", title=tr("recall"), axis=alt.Axis(format="%")),
                  y=alt.Y("precision:Q", title=tr("precision"), axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                  tooltip=[alt.Tooltip("recall:Q", format=".1%"), alt.Tooltip("precision:Q", format=".1%")])
              + alt.Chart(base_rate).mark_rule(color=AXIS).encode(y="y:Q")
              + alt.Chart(cur).mark_point(filled=True, size=150, color=S2, opacity=1, stroke="white", strokeWidth=2).encode(x="recall:Q", y="precision:Q")
              + alt.Chart(cur).mark_text(align="left", dx=10, dy=-10, color=TEXT, fontWeight=600).encode(x="recall:Q", y="precision:Q", text="label:N"), 300)

    st.subheader(tr("cal_h"))
    cal = P["calibration"]
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        cd = pd.DataFrame({"pred": cal["mean_pred"], "obs": cal["frac_pos"]})
        diag = pd.DataFrame({"pred": [0, 0.8], "obs": [0, 0.8]})
        chart(alt.Chart(diag).mark_line(color=AXIS, strokeWidth=1).encode(
                  x=alt.X("pred:Q", title=tr("predicted"), scale=alt.Scale(domain=[0, 0.8])),
                  y=alt.Y("obs:Q", title=tr("observed"), scale=alt.Scale(domain=[0, 0.8])))
              + alt.Chart(cd).mark_line(color=S1, strokeWidth=2) .encode(x="pred:Q", y="obs:Q")
              + alt.Chart(cd).mark_point(filled=True, size=70, color=S1, opacity=1, stroke="white", strokeWidth=1.5).encode(
                  x="pred:Q", y="obs:Q", tooltip=[alt.Tooltip("pred:Q", format=".3f", title=tr("predicted")), alt.Tooltip("obs:Q", format=".3f", title=tr("observed"))]), 300)
    with c2:
        callout("info", tr("cal_text", m=num(cal["mean_proba"]), o=num(cal["observed"]), b=num(cal["brier"])))

# 7 ----------------------------------------------------------------------------- slices
with tabs[6]:
    req(7)
    fam = st.segmented_control(tr("sl_family"), ["plan", "tenure_bucket", "club"], default="plan",
                               format_func=lambda f: tr("fam")[f], key="family") or "plan"
    perplan = per_plan_capacity_calls(O, capacity)
    g_rep, p_rep = full_slice_report(O, dev_called), full_slice_report(O, perplan)
    keep = g_rep["slice"].eq("overall") | g_rep["slice"].str.startswith(fam + "=")
    g, p = g_rep[keep].reset_index(drop=True), p_rep[keep].reset_index(drop=True)
    names = g["slice"].str.replace(fam + "=", "", regex=False).replace("overall", tr("overall"))
    st.subheader(tr("sl_h"))
    st.caption(tr("sl_note"))
    long = pd.concat([pd.DataFrame({"slice": names, "policy": tr("pol_global"), "recall": g["recall"]}),
                      pd.DataFrame({"slice": names, "policy": tr("pol_perplan"), "recall": p["recall"]})])
    pc = alt.Color("policy:N", scale=alt.Scale(domain=[tr("pol_global"), tr("pol_perplan")], range=[S1, S2]), legend=alt.Legend(title=None, orient="top"))
    b = alt.Chart(long).encode(y=alt.Y("slice:N", sort=list(names), title=None), yOffset=alt.YOffset("policy:N", sort=[tr("pol_global"), tr("pol_perplan")]),
                               x=alt.X("recall:Q", title="Recall", axis=alt.Axis(format="%", values=[0, .25, .5, .75, 1]), scale=alt.Scale(domain=[0, 1])))
    chart(b.mark_bar(height=11, cornerRadiusEnd=4).encode(color=pc, tooltip=[alt.Tooltip("slice:N", title=""), alt.Tooltip("policy:N", title=""), alt.Tooltip("recall:Q", format=".1%")])
          + b.mark_text(align="left", dx=5, fontSize=11, color=TEXT2).encode(text=alt.Text("recall:Q", format=".0%")), max(220, 46 * len(names)))
    tbl = pd.DataFrame({
        tr("c_slice"): names, tr("c_n"): g["n"].map(integer), tr("c_rate"): g["rate"].map(pct), "AP": g["average_precision"].map(num),
        tr("c_fa"): g["false_alarms"].map(integer), tr("c_rg"): g["recall"].map(pct), tr("c_rp"): p["recall"].map(pct),
        tr("c_vg"): g["net_value_sar"].map(integer), tr("c_vp"): p["net_value_sar"].map(integer),
    })
    html_table(tbl, set(tbl.columns[1:]), highlight=0)
    m = full_slice_report(O, dev_called).set_index("slice"), full_slice_report(O, perplan).set_index("slice")
    vt = P["supporting"]["visits_trend_experiment"]
    callout("info", tr("weak", r1=pct(m[0].loc["plan=monthly", "recall"]), ro=pct(m[0].loc["overall", "recall"]),
                       r2=pct(m[1].loc["plan=monthly", "recall"]), v1=sar(m[0].loc["overall", "net_value_sar"]),
                       v2=sar(m[1].loc["overall", "net_value_sar"]), a1=num(vt[0]["oof_ap_overall"], 4), a2=num(vt[1]["oof_ap_overall"], 4)))

# 8 ----------------------------------------------------------------------------- comparison
with tabs[7]:
    req(8)
    c = P["comparison"]
    st.caption(tr("ci_note"))
    lo_x = min(-0.05, c["ci_low"] - 0.01)
    hi_x = max(0.04, c["min_worthwhile_effect"] + 0.015)
    ci = pd.DataFrame({"y": [tr("ci_lbl")], "lo": [c["ci_low"]], "hi": [c["ci_high"]], "est": [c["point_estimate"]]})
    refs = pd.DataFrame({"x": [0, c["min_worthwhile_effect"]], "label": [tr("zero"), f'{tr("mwe")} (+{c["min_worthwhile_effect"]})'], "c": [TEXT2, GOOD]})
    ticks = [round(v, 2) for v in np.arange(np.ceil(lo_x * 100) / 100, hi_x + 1e-9, 0.01)]
    xs = alt.X("lo:Q", title=tr("diff"), scale=alt.Scale(domain=[lo_x, hi_x]), axis=alt.Axis(format="+.2f", values=ticks))
    chart(alt.Chart(refs).mark_rule(strokeWidth=2).encode(x=alt.X("x:Q", scale=alt.Scale(domain=[lo_x, hi_x])), color=alt.Color("c:N", scale=None))
          + alt.Chart(refs).mark_text(align="left", dx=6, baseline="top", color=TEXT, fontWeight=600).encode(x="x:Q", y=alt.value(4), text="label:N")
          + alt.Chart(ci).mark_bar(height=10, cornerRadius=5, color=S2).encode(x=xs, x2="hi:Q", y=alt.Y("y:N", title=None, axis=None),
              tooltip=[alt.Tooltip("est:Q", format="+.4f", title="estimate"), alt.Tooltip("lo:Q", format="+.4f", title="2.5%"), alt.Tooltip("hi:Q", format="+.4f", title="97.5%")])
          + alt.Chart(ci).mark_point(filled=True, size=180, color=S2, opacity=1, stroke="white", strokeWidth=2).encode(x="est:Q", y=alt.Y("y:N", axis=None))
          + alt.Chart(ci).mark_text(align="left", dy=-16, color=TEXT).encode(x="lo:Q", y=alt.Y("y:N", axis=None), text="y:N"), 160)
    fmt = dict(d=signed(c["point_estimate"]), lo=signed(c["ci_low"]), hi=signed(c["ci_high"]), m=c["min_worthwhile_effect"])
    if c["ci_low"] > c["min_worthwhile_effect"]:
        callout("good", tr("ci_good", **fmt))
    elif c["ci_high"] < 0:
        callout("bad", tr("ci_bad", **fmt))
    else:
        callout("info", tr("ci_mid", **fmt))
    st.caption(f'AP: logistic regression {c["test_ap_logistic_regression"]:.4f} · gradient-boosted trees {c["test_ap_gradient_boosted_trees"]:.4f}')

# 9 ----------------------------------------------------------------------------- responsible use
with tabs[8]:
    req(9)
    ab = {r["feature_set"]: r["mean_ap"] for r in P["supporting"]["feature_ablation"]}
    md('<div class="grid3">'
       f'<div class="card"><div class="v"><b>{tr("fn_h")}</b></div><div class="k" style="margin-top:6px">{tr("fn")}</div></div>'
       f'<div class="card"><div class="v"><b>{tr("fp_h")}</b></div><div class="k" style="margin-top:6px">{tr("fp")}</div></div>'
       f'<div class="card"><div class="v"><b>{tr("min_h")}</b></div><div class="k" style="margin-top:6px">'
       f'{tr("min", a=num(ab["without age"]), j=num(ab["without joined_channel"]), p=num(ab["without payment_method"]), f=num(ab["final features"]))}</div></div>'
       "</div>")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader(tr("lim_h"))
        vals = dict(a=pct(D["dev_rate"]), b=pct(D["test_rate"]), c=pct(test_pol["coverage"]))
        md("<ul>" + "".join(f"<li>{s.format(**vals)}</li>" for s in tr("lims")) + "</ul>")
    with c2:
        st.subheader(tr("repro_h"))
        st.caption(tr("repro"))
        st.code("uv sync\nuv run pytest tests/\nuv run python -m capstone.run_all\nuv run python -m capstone.dashboard", language="bash")
        st.code("uv run python -m capstone.run_all --test-start 2026-03-01 --out-dir runs/split_march\n"
                "uv run python -m capstone.dashboard runs/split_march", language="bash")
