# ruff: noqa: E501

from __future__ import annotations

import html

import streamlit as st

AR = {
    "app_name": "منصة التحليل الذكي للمستندات",
    "app_description": (
        "حلّل مستنداتك، واستكشف محتواها، واحصل على إجابات موثّقة باستخدام الذكاء الاصطناعي."
    ),
    "formats": "PDF · DOC · DOCX · TXT",
    "ingest": "تحليل المستندات",
    "chat": "المحادثة مع المستندات",
    "benchmark": "تقييم الأداء",
    "no_document": "لم يتم رفع أي مستند بعد.",
    "add_document": "يرجى إضافة مستند للبدء.",
    "searching": "جارٍ البحث في محتوى المستند...",
    "checking_sources": "جارٍ التحقق من المقاطع المرجعية...",
    "insufficient": "لم يتم العثور على معلومات كافية للإجابة.",
    "processing_failed": "تعذّرت معالجة المستند. يرجى المحاولة مرة أخرى.",
    "unsupported": "صيغة الملف غير مدعومة.",
    "analysis_complete": "تم تحليل المستند بنجاح.",
    "no_results": "لا توجد نتائج لعرضها.",
    "copied": "تم نسخ النص.",
    "benchmark_complete": "اكتمل اختبار الأداء.",
    "model_failed": "تعذّر الاتصال بنموذج الذكاء الاصطناعي.",
}

DOCUMENT_TYPES = {
    "literary_story": "قصة أو عمل أدبي",
    "academic_research": "بحث أكاديمي",
    "educational_textbook": "كتاب تعليمي",
    "technical_documentation": "توثيق تقني",
    "business_report": "تقرير أعمال",
    "legal_document": "وثيقة قانونية",
    "general_article": "مقال عام",
    "unknown_mixed": "غير محدد أو مختلط",
}

LANGUAGES = {
    "ar": "العربية",
    "mixed": "عربي وإنجليزي",
    "en": "الإنجليزية",
    "other": "لغة أخرى",
    "unknown": "غير محددة",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Noto+Naskh+Arabic:wght@400;600;700&display=swap');
:root {
  --accent: #d24a5a; --accent-hover: #e15c6c; --surface: #171716;
  --surface-2: #20201f; --border: #353533; --text: #f4f2ee;
  --muted: #aaa7a1; --success: #4fb286; --radius: 14px;
}
html, body, [data-testid="stAppViewContainer"] {
  font-family: "IBM Plex Sans Arabic", "Tajawal", "Segoe UI", sans-serif;
}
[data-testid="stAppViewContainer"] { color: var(--text); }
[data-testid="stMain"] { direction: rtl; min-width: 0; }
.block-container { max-width: 1180px; padding-top: 1.5rem; padding-bottom: 3rem; }
h1, h2, h3, p { text-align: right; }
.app-hero { padding: .35rem 0 1rem; border-bottom: 1px solid var(--border); margin-bottom: 1rem; }
.app-hero h1 { font-size: clamp(1.8rem, 3vw, 2.55rem); margin: 0; letter-spacing: normal; }
.app-hero p { color: var(--muted); margin: .35rem 0 .2rem; font-size: 1.02rem; }
.format-badge { color: var(--muted); font-size: .82rem; direction: ltr; text-align: right; }
.section-head { margin: .4rem 0 1rem; }
.section-head h2 { margin: 0 0 .25rem; font-size: 1.45rem; }
.section-head p { color: var(--muted); margin: 0; }
.surface-card, .answer-card, .source-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 1rem 1.15rem; margin: .65rem 0; box-shadow: 0 1px 2px rgba(0,0,0,.12);
}
.answer-card { border-right: 3px solid var(--accent); }
.metric-grid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: .65rem; margin: .7rem 0 1rem; }
.metric-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: .8rem .9rem; min-height: 76px; }
.metric-label { color: var(--muted); font-size: .78rem; margin-bottom: .25rem; }
.metric-value { font-size: 1rem; font-weight: 650; overflow-wrap: anywhere; }
.arabic { direction: rtl; unicode-bidi: plaintext; text-align: right; line-height: 2.05; white-space: pre-wrap; overflow-wrap: anywhere; letter-spacing: normal; font-family: "Noto Naskh Arabic", "Amiri", "IBM Plex Sans Arabic", serif; }
.concept { padding: .8rem 0; border-bottom: 1px solid var(--border); }
.concept:last-child { border-bottom: 0; }
.concept-title { font-weight: 700; color: var(--text); }
.evidence { color: var(--muted); font-size: .88rem; margin-top: .3rem; }
.suggestion-list { direction: rtl; text-align: right; padding: 0 1.2rem 0 0; margin: .4rem 0; }
.suggestion-list li { direction: rtl; unicode-bidi: plaintext; text-align: right; margin: .55rem 0; padding-right: .2rem; }
.citation { color: var(--accent-hover); font-weight: 700; }
.chat-user, .chat-assistant { border-radius: 14px; padding: .9rem 1rem; margin: .55rem 0; max-width: 88%; }
.chat-user { background: #2a2625; margin-right: auto; border: 1px solid var(--border); }
.chat-assistant { background: var(--surface); margin-left: auto; border: 1px solid var(--border); border-right: 3px solid var(--accent); }
.mode-badge { display: inline-block; border: 1px solid var(--border); color: var(--muted); border-radius: 999px; padding: .15rem .55rem; font-size: .75rem; margin-top: .4rem; }
.stButton > button, .stDownloadButton > button { min-height: 44px; border-radius: 10px; font-weight: 650; }
.stButton > button:focus-visible, input:focus-visible, textarea:focus-visible { outline: 3px solid rgba(210,74,90,.35) !important; outline-offset: 2px; }
.stTextInput input, .stTextArea textarea { border-radius: 10px !important; }
[data-testid="stFileUploader"] { direction: rtl; border-radius: var(--radius); }
[data-testid="stFileUploader"] section { min-height: 130px; border-radius: var(--radius); border-color: var(--border); }
[data-testid="stSidebar"] { direction: rtl; }
[data-testid="stSidebar"] * { text-align: right; }
[data-testid="stTabs"] button { min-height: 44px; font-weight: 650; }
div[data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 12px; }
@media (max-width: 900px) { .metric-grid { grid-template-columns: repeat(2, minmax(0,1fr)); } .block-container { padding: 1rem; } }
@media (max-width: 560px) { .metric-grid { grid-template-columns: 1fr; } .chat-user, .chat-assistant { max-width: 100%; } .app-hero h1 { font-size: 1.65rem; } }
@media (prefers-color-scheme: light) {
  :root { --surface:#fff; --surface-2:#f6f5f2; --border:#dedbd5; --text:#171716; --muted:#66635e; }
}
</style>
"""


def inject_design_system() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def app_header() -> None:
    st.markdown(
        '<header class="app-hero">'
        f"<h1>◈ {AR['app_name']}</h1>"
        f"<p>{AR['app_description']}</p>"
        f'<div class="format-badge">{AR["formats"]}</div>'
        "</header>",
        unsafe_allow_html=True,
    )


def section_header(title: str, description: str) -> None:
    st.markdown(
        f'<div class="section-head"><h2>{html.escape(title)}</h2>'
        f"<p>{html.escape(description)}</p></div>",
        unsafe_allow_html=True,
    )


def metric_grid(items: list[tuple[str, str]]) -> None:
    cards = "".join(
        '<div class="metric-card">'
        f'<div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(value)}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="metric-grid">{cards}</div>', unsafe_allow_html=True)


def safe_arabic(text: str) -> str:
    return html.escape(text).replace("\n", "<br>")


def evidence_quotes(items, limit: int | None = None) -> list[str]:
    """Quote strings from evidence items.

    Analysis evidence is a sequence of ``{"chunk_id", "quote", ...}`` dicts; analyses
    cached by older versions may hold plain strings. Empty quotes are skipped.
    """
    quotes = []
    for item in items or ():
        quote = str(item.get("quote") or "") if isinstance(item, dict) else str(item or "")
        if quote.strip():
            quotes.append(quote)
    return quotes[:limit] if limit is not None else quotes
