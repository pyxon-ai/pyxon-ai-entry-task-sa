# ruff: noqa: E501, E402

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

# Import this repository's package even when it is not installed (or when an
# older copy is installed in the environment): `src/` takes precedence.
_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import streamlit as st

from pyxon_parser import rag_benchmark
from pyxon_parser.arabic import (
    format_arabic_display,
    normalize_for_display,
    truncate_graphemes,
)
from pyxon_parser.embeddings import MultilingualEmbedder
from pyxon_parser.env import load_env_file
from pyxon_parser.extraction import AdaptivePageExtractor, provider_from_config
from pyxon_parser.health import database_health, probe_configured_backend
from pyxon_parser.llm_client import (
    ERROR_MESSAGES_AR,
    ProviderError,
    RequestBudget,
    set_request_budgets,
)
from pyxon_parser.models import AnswerStatus
from pyxon_parser.parsers import DocumentParser
from pyxon_parser.pipeline import (
    INGESTION_STAGES,
    DocumentPipeline,
    IngestionError,
    processing_timings,
    semantic_summary_from_dict,
)
from pyxon_parser.questions import generate_suggested_questions
from pyxon_parser.semantic import SemanticAnalyzer
from pyxon_parser.storage import SQLStore, VectorStore
from pyxon_parser.ui import (
    AR,
    DOCUMENT_TYPES,
    LANGUAGES,
    app_header,
    evidence_quotes,
    inject_design_system,
    metric_grid,
    safe_arabic,
    section_header,
)

st.set_page_config(page_title=AR["app_name"], page_icon="◈", layout="wide")
inject_design_system()

INTENT_LABELS = {
    "factual_qa": "سؤال واقعي",
    "entity_qa": "سؤال عن كيان",
    "relationship_qa": "سؤال عن علاقة",
    "document_summary": "تلخيص المستند",
    "document_metadata": "بيانات المستند",
    "key_concepts": "المفاهيم الرئيسية",
    "central_idea": "الفكرة المحورية",
    "comparison": "مقارنة",
    "multi_hop_qa": "سؤال متعدد الأدلة",
    "general_document_qa": "سؤال عام عن المستند",
    "entity_description": "وصف كيان أو شخصية",
    "character_role": "دور شخصية",
    "definition": "تعريف",
    "causal_qa": "سؤال سببي",
}
STATUS_LABELS = {
    "answer_found": "تم العثور على إجابة موثقة",
    "partial_answer": "إجابة جزئية",
    "evidence_found_synthesis_required": "عُثر على أدلة وتحتاج إلى تركيب دلالي",
    "insufficient_retrieval_confidence": "تغطية الاسترجاع غير كافية",
    "not_found_in_document": "لم يُعثر على إجابة موثقة",
    "capability_unavailable": "الإمكانات المطلوبة غير مفعلة",
    "model_unavailable": "النموذج غير متاح",
    "processing_error": "خطأ في المعالجة",
}
LOGGER = logging.getLogger("pyxon.app")
MODEL_STATUS_LABELS = {
    "available": "متاح",
    "unavailable": "غير متاح",
    "not_configured": "غير مضبوط",
}
ANALYSIS_MODE_LABELS = {
    "document_wide_analysis": "تحليل المستند كاملًا",
    "generative_grounded": "توليدي موثّق بالمصادر",
    "local_extractive": "استخراجي محلي",
    "local_extractive_fallback": "استخراجي محلي (بعد تعذّر النموذج)",
}
PROGRESS_LABELS = {
    "reading": "جارٍ قراءة المستند...",
    "processing": "جارٍ التحقق من النص المستخرج...",
    "structure": "جارٍ تحليل بنية المستند...",
    "chunking": "جارٍ تقسيم المحتوى...",
    "storage": "جارٍ حفظ المستند والمقاطع في قاعدة البيانات...",
    "embedding": "جارٍ إنشاء الفهرس الدلالي (المتجهات)...",
    "semantic": "جارٍ التحليل الدلالي للمستند كاملًا...",
    "validation": "جارٍ التحقق النهائي من اتساق الفهرس...",
    "complete": "اكتملت المعالجة.",
}
STAGE_LABELS = {
    "extraction": "استخراج النص",
    "text_validation": "التحقق من النص",
    "structure": "تحليل البنية",
    "chunking": "التقسيم",
    "sql_storage": "الحفظ في SQL",
    "vector_indexing": "الفهرسة المتجهية",
    "semantic_analysis": "التحليل الدلالي",
    "final_validation": "التحقق النهائي",
}
STAGE_STATUS_LABELS = {
    "ok": "نجحت",
    "complete": "اكتمل",
    "partial": "جزئي",
    "warning": "نجحت مع تحذيرات",
    "failed": "فشلت",
    "skipped": "لم تُنفّذ (لا يوجد نموذج)",
    "deferred": "بانتظار التشغيل (مرحلة منفصلة)",
    "pending": "لم تبدأ",
}
PROCESSING_STATE_LABELS = {
    "indexed_ready": "مفهرس وجاهز للبحث",
    "semantic_pending": "مفهرس؛ التحليل الدلالي لم يكتمل بعد",
    "semantic_complete": "مفهرس؛ التحليل الدلالي مكتمل",
    "semantic_cached": "مفهرس؛ التحليل الدلالي من الذاكرة المؤقتة",
    "semantic_partial": "مفهرس؛ التحليل الدلالي جزئي",
    "semantic_failed": "مفهرس؛ تعذّر التحليل الدلالي",
}
SEMANTIC_FAILED_MESSAGE = "تم استخراج المستند وفهرسته بنجاح، لكن تعذّر إكمال التحليل الدلالي."
ANALYSIS_STATUS_LABELS = {
    "complete": "مكتمل",
    "partial": "جزئي (بعض الأقسام لم تُحلَّل أو رُفضت عناصر غير موثقة)",
    "failed": "فشل",
    "local": "محلي",
}


@st.cache_data(show_spinner=False)
def render_pdf_page(content: bytes, page_number: int) -> bytes:
    import fitz

    with fitz.open(stream=content, filetype="pdf") as document:
        page = document[page_number - 1]
        return page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4), alpha=False).tobytes("png")


@st.cache_resource(show_spinner=False)
def ocr_engine(provider: str, device: str, api_key: str):
    """One lazily loaded OCR adapter per configuration; weights load on first page."""
    return provider_from_config(
        provider,
        device=device,
        api_key=api_key,
        base_url=os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
    )


def make_parser(provider: str, device: str, dpi: int, api_key: str, mode: str) -> DocumentParser:
    return DocumentParser(
        AdaptivePageExtractor(ocr_engine(provider, device, api_key), dpi=dpi, mode=mode)
    )


@st.cache_resource(show_spinner="جارٍ تحميل نموذج التضمين متعدد اللغات...")
def shared_stores() -> tuple[MultilingualEmbedder, SQLStore, VectorStore]:
    """One embedder and one storage connection per process.

    Embedded Qdrant takes an exclusive lock on its folder, so every pipeline
    variant (one per sidebar configuration) must reuse the same client instead
    of opening the folder again.
    """
    embedder = MultilingualEmbedder()
    return embedder, SQLStore(), VectorStore(embedder.dimension)


@st.cache_resource(show_spinner=False)
def shared_daily_llm_budget() -> RequestBudget:
    """Process-wide rolling 24 h cap on server-key model requests (all visitors)."""
    return RequestBudget(
        int(os.getenv("DEMO_MAX_SERVER_LLM_CALLS_PER_DAY", "0") or 0), window_s=24 * 3600
    )


@st.cache_resource(show_spinner=False)
def pipeline(
    semantic_model: str,
    semantic_base_url: str,
    semantic_api_key: str,
    semantic_timeout: int,
    semantic_max_context: int,
    ocr_provider: str,
    ocr_device: str,
    ocr_dpi: int,
    ocr_api_key: str,
    extraction_mode: str = "auto",
) -> DocumentPipeline:
    embedder, sql, vectors = shared_stores()
    return DocumentPipeline(
        embedder=embedder,
        sql=sql,
        vectors=vectors,
        parser=make_parser(ocr_provider, ocr_device, ocr_dpi, ocr_api_key, extraction_mode),
        semantic_analyzer=SemanticAnalyzer(
            model=semantic_model,
            base_url=semantic_base_url,
            api_key=semantic_api_key,
            timeout_seconds=semantic_timeout,
            max_context_chars=semantic_max_context,
        ),
    )


def localize_strategy(reason: str) -> str:
    heading = re.fullmatch(r"detected (\d+) structural headings", reason)
    if heading:
        return f"اكتُشف {heading.group(1)} عنوانًا بنيويًا"
    translations = {
        "long multi-block document": "مستند طويل متعدد المقاطع",
        "mixed narrative and tabular content": "محتوى مختلط من النصوص والجداول",
        "uniform structure and paragraph lengths": "بنية وأطوال فقرات متقاربة",
    }
    return translations.get(reason, reason)


OCR_LABELS = {
    "بدون OCR (طبقة النص فقط)": "native",
    "Nuqta OCR 0.8B محلي": "nuqta",
    "Nuqta OCR 4B محلي (GPU)": "nuqta-4b",
    "PaddleOCR عربي محلي": "paddle",
    "Falcon OCR محلي": "falcon",
    "Qari OCR محلي": "qari",
    "Mistral OCR عبر API": "mistral",
}
EXTRACTION_MODE_LABELS = {
    "طبقة النص فقط (native)": "native",
    "OCR لكل الصفحات (ocr)": "ocr",
    "تلقائي حسب الجودة (auto)": "auto",
    "مقارنة كل المحركات (compare)": "compare",
}

load_env_file()
# Public demo: per-session document visibility and no heavy local OCR models.
DEMO_MODE = os.getenv("DEMO_MODE", "").strip().lower() in {"1", "true", "yes"}
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
SAMPLE_SUFFIXES = {".pdf", ".doc", ".docx", ".txt"}

provider_urls = {
    "OpenAI": "https://api.openai.com/v1",
    "Groq": "https://api.groq.com/openai/v1",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "Gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "Ollama محلي": "http://127.0.0.1:11434/v1",
    "LM Studio محلي": "http://127.0.0.1:1234/v1",
    "مزوّد مخصص (من الإعدادات)": os.getenv("SEMANTIC_BASE_URL", "http://127.0.0.1:8000/v1"),
}
_env_url = os.getenv("SEMANTIC_BASE_URL", "").rstrip("/")
_default_provider = next(
    (index for index, url in enumerate(provider_urls.values()) if url.rstrip("/") == _env_url),
    len(provider_urls) - 1 if _env_url else 0,
)

with st.sidebar:
    st.markdown("### إعدادات نموذج الإجابة")
    st.caption(
        "النموذج اللغوي اختياري: بدونه يعمل الوضع الاستخراجي المحلي بالكامل ولا يلزم أي مزوّد مدفوع."
    )
    provider = st.selectbox("المزوّد", tuple(provider_urls), index=_default_provider)
    semantic_base_url = st.text_input("عنوان الواجهة", value=provider_urls[provider])
    listed_models = st.session_state.get("listed_models", {}).get(semantic_base_url, [])
    env_model = os.getenv("SEMANTIC_MODEL", "")
    if listed_models:
        semantic_model = st.selectbox(
            "النموذج",
            ["(بدون نموذج — الوضع المحلي)", *listed_models],
            index=1 + listed_models.index(env_model) if env_model in listed_models else 0,
        )
        if semantic_model.startswith("("):
            semantic_model = ""
    else:
        semantic_model = st.text_input(
            "اسم النموذج",
            value=env_model,
            placeholder="اسم النموذج المتاح لدى المزوّد",
        )
    display_mode_label = st.selectbox(
        "عرض التشكيل",
        ("تشكيل المصدر (افتراضي)", "تشكيل جزئي", "بلا تشكيل"),
        help="يغيّر العرض فقط؛ لا يغيّر النص المخزن أو الفهرسة أو مواضع الاستشهاد.",
    )
    display_mode = {
        "تشكيل المصدر (افتراضي)": "source",
        "تشكيل جزئي": "partial",
        "بلا تشكيل": "none",
    }[display_mode_label]
    # Server-side keys never enter widget values (they would be sent to the browser), and the
    # environment key is only used with the environment-configured endpoint, so a user-edited
    # base URL cannot receive it.
    entered_api_key = st.text_input(
        "مفتاح API",
        value="",
        type="password",
        placeholder="يُستخدم المفتاح المضبوط على الخادم إن وُجد",
    )
    semantic_api_key = entered_api_key or (
        os.getenv("SEMANTIC_API_KEY", os.getenv("OPENAI_API_KEY", ""))
        if semantic_base_url.rstrip("/")
        == os.getenv("SEMANTIC_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        else ""
    )
    # Public-demo cost control on requests paid with the server key: a per-session cap and
    # a rolling 24-hour cap shared by all visitors (a reload starts a new session, so the
    # per-session cap alone is not a limit). Both count actual HTTP requests and are
    # enforced inside the client before each request, including during long analyses.
    # A visitor's own key is never limited. 0 / unset = unlimited (local use).
    using_server_key = bool(semantic_model) and not entered_api_key and bool(semantic_api_key)
    session_budget = st.session_state.setdefault(
        "server_llm_budget",
        RequestBudget(int(os.getenv("DEMO_MAX_SERVER_LLM_CALLS", "0") or 0)),
    )
    daily_budget = shared_daily_llm_budget()
    if using_server_key and (session_budget.exhausted() or daily_budget.exhausted()):
        st.warning(
            "بلغ العرض الحد المسموح من طلبات النموذج على حساب الخادم؛ "
            "تعمل الآن بالوضع الاستخراجي المحلي. أدخل مفتاحك الخاص للمتابعة بالنموذج."
        )
        semantic_model = ""
        using_server_key = False
    # Set on every run: the script thread may be reused by another session.
    if using_server_key:
        set_request_budgets(session_budget, daily_budget)
    else:
        set_request_budgets()
    semantic_timeout = st.number_input(
        "مهلة الاتصال بالثواني",
        min_value=5,
        max_value=300,
        value=min(300, max(5, int(os.getenv("SEMANTIC_TIMEOUT_SECONDS", "120") or 120))),
        step=5,
    )
    semantic_max_context = st.number_input(
        "الحد الأقصى لسياق النموذج بالحروف",
        min_value=4000,
        max_value=500000,
        value=min(
            500000, max(4000, int(os.getenv("SEMANTIC_MAX_CONTEXT_CHARS", "48000") or 48000))
        ),
        step=4000,
    )
    with st.expander("إعدادات استخراج PDF وOCR"):
        default_mode = os.getenv("EXTRACTION_MODE", "auto")
        extraction_mode = EXTRACTION_MODE_LABELS[
            st.selectbox(
                "نمط الاستخراج",
                tuple(EXTRACTION_MODE_LABELS),
                index=list(EXTRACTION_MODE_LABELS.values()).index(default_mode)
                if default_mode in EXTRACTION_MODE_LABELS.values()
                else 2,
            )
        ]
        default_ocr = os.getenv("OCR_PROVIDER", "native")
        default_index = next(
            (index for index, value in enumerate(OCR_LABELS.values()) if value == default_ocr), 0
        )
        ocr_choices = tuple(OCR_LABELS)[:1] if DEMO_MODE else tuple(OCR_LABELS)
        ocr_label = st.selectbox(
            "محرك OCR",
            ocr_choices,
            index=0 if DEMO_MODE else default_index,
            help="نماذج OCR المحلية معطّلة في العرض العام لاستهلاكها الكبير للذاكرة."
            if DEMO_MODE
            else None,
        )
        ocr_provider = OCR_LABELS[ocr_label]
        ocr_device = st.selectbox(
            "جهاز التنفيذ", ["auto", "cpu", "cuda:0"], index=0, disabled=ocr_provider == "native"
        )
        ocr_dpi = st.select_slider(
            "دقة صورة OCR", options=[200, 250, 300], value=int(os.getenv("OCR_DPI", "300"))
        )
        # The Mistral endpoint comes only from MISTRAL_BASE_URL, so the server key may be
        # used as a fallback, but it is never placed in the widget value.
        ocr_api_key = st.text_input(
            "مفتاح Mistral OCR",
            value="",
            type="password",
            disabled=ocr_provider != "mistral",
            placeholder="يُستخدم المفتاح المضبوط على الخادم إن وُجد",
        ) or ("" if DEMO_MODE else os.getenv("MISTRAL_API_KEY", ""))
        if ocr_provider == "native":
            st.caption("الوضع الخفيف: لا يتم تنزيل أي نموذج OCR.")
        elif ocr_provider in {"nuqta", "nuqta-4b", "falcon", "qari", "paddle"}:
            st.caption(
                "نموذج محلي اختياري يُحمَّل عند أول صفحة تحتاجه. على المعالج وحده يستغرق "
                "Nuqta 0.8B عدة دقائق للصفحة؛ يوصى باستخدام GPU."
            )
    probe = SemanticAnalyzer(
        model=semantic_model,
        base_url=semantic_base_url,
        api_key=semantic_api_key,
        timeout_seconds=int(semantic_timeout),
        max_context_chars=int(semantic_max_context),
    )
    list_col, test_col = st.columns(2)
    if list_col.button("جلب النماذج", width="stretch"):
        try:
            models = probe.list_models()
        except Exception:  # noqa: BLE001 - shown to the user, never the key
            st.error("تعذّر جلب قائمة النماذج من هذا العنوان.")
        else:
            st.session_state.setdefault("listed_models", {})[semantic_base_url] = models
            st.rerun()
    if test_col.button("اختبار الاتصال", width="stretch"):
        connected, connection_message = probe.test_connection()
        st.session_state["model_check"] = {
            "key": (semantic_base_url, semantic_model),
            "ok": connected,
            "message": connection_message,
        }
    check = st.session_state.get("model_check")
    checked = check if check and check["key"] == (semantic_base_url, semantic_model) else None
    if not semantic_model:
        st.info("الوضع الحالي: استخراجي محلي (لا يوجد نموذج توليدي مفعّل).")
    elif checked is None:
        st.warning(
            f"النموذج النشط: {semantic_model} · {semantic_base_url}\n\n"
            "التوفر: لم يُختبر بعد. عند تعذّر الاتصال تُستخدم الإجابة الاستخراجية المحلية."
        )
    elif checked["ok"]:
        st.success(f"النموذج النشط: {semantic_model} · {semantic_base_url}\n\n{checked['message']}")
    else:
        st.error(
            f"النموذج المحدد غير متاح: {semantic_model}\n\n{checked['message']}\n\n"
            "ستُستخدم الإجابة الاستخراجية المحلية."
        )
    with st.expander("إمكانات الوضع الحالي"):
        st.write("الاستخراج والتصنيف والتقسيم والكلمات المفتاحية والاسترجاع: متاحة")
        st.write("التلخيص الاستخراجي والأسئلة الوصفية: متاحة")
        if semantic_model:
            st.write("المفاهيم الدلالية والفكرة المحورية والتوليد متعدد المقاطع: متاحة")
        else:
            st.write("المفاهيم الدلالية والفكرة المحورية: يتطلبان تفعيل نموذج لغوي")
    with st.expander("التفاصيل التقنية"):
        st.caption("SQLite + Qdrant · Hybrid RRF · Multilingual embeddings")
        st.code(os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"))


@st.cache_resource(show_spinner=False)
def sample_document_ids() -> frozenset[str]:
    """Document ids of the bundled samples (the pipeline derives ids from content hashes)."""
    return frozenset(
        str(uuid.uuid5(uuid.NAMESPACE_URL, hashlib.sha256(path.read_bytes()).hexdigest()))
        for path in SAMPLES_DIR.glob("*")
        if path.is_file() and path.suffix.lower() in SAMPLE_SUFFIXES
    )


def visible_documents() -> list[dict]:
    """Documents this visitor may see: all locally; own uploads + samples in demo mode."""
    documents = active_pipeline().documents()
    if not DEMO_MODE:
        return documents
    owned = st.session_state.get("owned_documents", set())
    samples = sample_document_ids()
    return [item for item in documents if item["id"] in owned or item["id"] in samples]


def active_pipeline() -> DocumentPipeline:
    return pipeline(
        semantic_model,
        semantic_base_url,
        semantic_api_key,
        int(semantic_timeout),
        int(semantic_max_context),
        ocr_provider,
        ocr_device,
        int(ocr_dpi),
        ocr_api_key,
        extraction_mode,
    )


with st.sidebar:
    if semantic_model:
        with st.expander("استهلاك النموذج في هذه الجلسة"):
            usage = active_pipeline().semantic_analyzer.usage.summary()
            st.write(f"الطلبات: {usage['requests']} (فاشلة: {usage['failed_requests']})")
            st.write(
                f"رموز الإدخال: {usage['prompt_tokens']:,} · رموز الإخراج: "
                f"{usage['completion_tokens']:,}"
            )
            if usage["latency_ms_mean"] is not None:
                st.write(f"متوسط زمن الطلب: {usage['latency_ms_mean'] / 1000:.1f} ث")
            cost = usage["estimated_cost_usd"]
            st.write(
                f"التكلفة التقديرية: ${cost:.4f}"
                if cost is not None
                else "التكلفة التقديرية: غير متاحة (اضبط SEMANTIC_PRICE_INPUT_PER_1M و"
                "SEMANTIC_PRICE_OUTPUT_PER_1M)"
            )
            if usage["by_operation"]:
                st.json(usage["by_operation"], expanded=False)

for key, default in {
    "messages": [],
    "last_result": None,
    "suggested_questions": [],
    "last_query": "",
}.items():
    st.session_state.setdefault(key, default)


def run_question(
    question: str,
    document_id: str | None,
    top_k: int,
    strategy: str,
    rerank: bool,
) -> None:
    if not question.strip():
        return
    if st.session_state.get("request_in_flight"):
        return
    st.session_state.request_in_flight = True
    current = active_pipeline()
    try:
        if document_id is None:
            return
        with st.spinner(AR["searching"]):
            answer, results, intent = current.respond(
                question,
                document_id=document_id,
                limit=top_k,
                strategy=strategy,
                rerank=rerank,
            )
        st.session_state.messages.extend(
            [
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": answer.text,
                    "answer": answer,
                    "results": results,
                    "intent": intent.value,
                },
            ]
        )
        st.session_state.last_query = question
    finally:
        st.session_state.request_in_flight = False


def run_deferred_analysis(result):
    """Run the semantic stage of a just-indexed document as its own visible step.

    A failure leaves the document indexed and is reported on the stage."""
    stages = dict(result.stage_statuses)
    started = time.perf_counter()
    with st.status(PROGRESS_LABELS["semantic"], expanded=False) as status:
        try:
            payload = active_pipeline().document_analysis(result.document_id)
        except Exception as error:  # noqa: BLE001 - classified and reported below
            if not isinstance(error, ProviderError):
                LOGGER.exception("Semantic analysis failed for %s", result.document_name)
                error = ProviderError("unknown", type(error).__name__)
            stages["semantic_analysis"] = {
                "status": "failed",
                "error": error.as_dict(),
                "ms": round((time.perf_counter() - started) * 1000, 1),
                "run": "separate",
            }
            status.update(label=SEMANTIC_FAILED_MESSAGE, state="error")
            return replace(result, stage_statuses=stages)
        stages["semantic_analysis"] = {
            "status": payload.get("status", "complete"),
            "cache": payload.get("cache"),
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "run": "separate",
        }
        status.update(label=AR["analysis_complete"], state="complete")
    return replace(
        result, stage_statuses=stages, semantic_summary=semantic_summary_from_dict(payload)
    )


def semantic_time_label(timings: dict) -> str:
    if timings["state"] == "semantic_cached":
        return "من الذاكرة المؤقتة (0 طلبات)"
    if timings["state"] in {"semantic_pending", "indexed_ready"}:
        return "—"
    return f"{timings['semantic_ms'] / 1000:.1f} ثانية"


def render_stage_statuses(stages: dict) -> None:
    """Per-stage ingestion status, collapsed; enum values shown in Arabic."""
    with st.expander("حالة مراحل المعالجة"):
        for stage in INGESTION_STAGES:
            state = stages.get(stage, {})
            value = state.get("status", "pending")
            line = f"{STAGE_LABELS.get(stage, stage)}: {STAGE_STATUS_LABELS.get(value, value)}"
            if state.get("ms") is not None:
                line += f" · {state['ms'] / 1000:.1f} ث"
            st.write(line)
            if state.get("error"):
                render_provider_error(state["error"])


def render_provider_error(error: dict) -> None:
    """Arabic message for the user; sanitized technical detail stays collapsed."""
    st.error(error.get("message") or ERROR_MESSAGES_AR.get(error.get("kind", ""), ""))
    with st.expander("تفاصيل تقنية (منقّحة)"):
        st.json({key: value for key, value in error.items() if key != "message"})


def document_summary_view(document_id: str, fallback):
    """The document-level analysis for the active model, from the SQL cache.

    Returns (summary, payload). With a model configured, legacy local results are
    never presented as the model's analysis: payload is None until one is cached."""
    current = active_pipeline()
    if not current.semantic_analyzer.model:
        return fallback, None
    try:
        payload = current.cached_document_analysis(document_id)
    except Exception:  # noqa: BLE001 - a broken cache row must not break the page
        LOGGER.exception("Could not load cached analysis for %s", document_id)
        payload = None
    return (semantic_summary_from_dict(payload), payload) if payload else (None, None)


def build_suggestions(result) -> list[str]:
    summary, _ = document_summary_view(result.document_id, result.semantic_summary)
    unresolved = tuple(result.processing_diagnostics.get("unresolved_pages", ()))
    quality_sufficient = (
        not unresolved or len(unresolved) / max(result.pages_with_extracted_text, 1) <= 0.2
    )
    if not quality_sufficient:
        st.warning(
            "حُجبت الاقتراحات المعتمدة على المحتوى لأن بعض الصفحات لم تجتز "
            "بوابة جودة الاستخراج. راجع الصفحات المعلّمة أو فعّل OCR."
        )
        return ["ما نوع المستند؟", "كم عدد صفحات المستند؟"]
    if summary is not None and summary.model != "local-fallback":
        # Questions produced by the document-level analysis: no extra model calls.
        content = list(summary.suggested_questions[:3])
        return [*content, "ما الفكرة المحورية في المستند؟", "لخّص أهم ما ورد في المستند."]
    current = active_pipeline()
    rows = current.sql.document_chunks(result.document_id)
    accepted = frozenset({AnswerStatus.ANSWER_FOUND, AnswerStatus.PARTIAL_ANSWER})

    def answerable_here(question: str) -> bool:
        # Local mode only (cheap): a suggestion is kept if the local answerer can cite it.
        reply, _, _ = current.respond(question, document_id=result.document_id)
        return reply.status in accepted and bool(reply.citations)

    grounded = generate_suggested_questions(
        [(str(row["text"]), row["page_start"]) for row in rows],
        entities=result.named_entities,
        keyphrases=result.concepts,
        limit=3,
        document_type=getattr(summary, "document_type", None),
        validator=None if current.semantic_analyzer.model else answerable_here,
    )
    return [
        *(item.text for item in grounded),
        "لخّص أهم ما ورد في المستند.",
        "ما نوع المستند؟",
        "كم عدد صفحات المستند؟",
    ]


app_header()
ingest_tab, chat_tab, benchmark_tab, health_tab = st.tabs(
    [f"▣ {AR['ingest']}", f"◉ {AR['chat']}", f"⌁ {AR['benchmark']}", "⛁ صحة قاعدة البيانات"]
)

with ingest_tab:
    section_header(
        "إضافة مستند جديد",
        "أضف مستندًا لتحليل محتواه واستخراج المعلومات والمفاهيم الرئيسية منه.",
    )
    uploads = st.file_uploader(
        "اسحب المستند وأفلته هنا، أو اضغط لاختيار ملف.",
        type=["pdf", "doc", "docx", "txt"],
        accept_multiple_files=True,
        max_upload_size=25,
    )
    sample_files = sorted(
        (path for path in SAMPLES_DIR.glob("*") if path.suffix.lower() in SAMPLE_SUFFIXES),
        key=lambda path: path.name,
    )
    sample_col, sample_button_col = st.columns([3, 1], vertical_alignment="bottom")
    chosen_sample = sample_col.selectbox(
        "أو جرّب مستندًا نموذجيًا (منها نص عربي مشكّل بصيغ PDF وDOC وDOCX وTXT)",
        options=[path.name for path in sample_files],
        index=None,
        placeholder="اختر مستندًا نموذجيًا",
    )
    run_sample = sample_button_col.button(
        "تحليل النموذج", disabled=chosen_sample is None, width="stretch"
    )
    run_uploads = st.button("تحليل المستند", type="primary", disabled=not uploads, width="stretch")
    pending: list[tuple[str, bytes]] = []
    if run_uploads:
        pending = [(upload.name, upload.getvalue()) for upload in uploads or []]
    elif run_sample and chosen_sample:
        pending = [(chosen_sample, (SAMPLES_DIR / chosen_sample).read_bytes())]
    if pending:
        for upload_name, upload_bytes in pending:
            # Ingestion itself: a failure here means the document was NOT indexed.
            try:
                with st.status("جارٍ تحليل المستند...", expanded=True) as status:
                    # Stage 1: extraction, storage and indexing. The document is
                    # searchable as soon as this returns.
                    result = active_pipeline().ingest(
                        upload_name,
                        upload_bytes,
                        progress_callback=lambda stage: status.write(
                            PROGRESS_LABELS.get(stage, stage)
                        ),
                        run_semantic=False,
                    )
                    status.update(
                        label="تم استخراج المستند وفهرسته، وأصبح جاهزًا للبحث.",
                        state="complete",
                        expanded=False,
                    )
                # Stage 2 (optional, separate): document-wide model analysis. It runs in
                # this script thread; only its section requests use worker threads, and
                # those never touch Streamlit elements.
                if result.stage_statuses.get("semantic_analysis", {}).get("status") == "deferred":
                    result = run_deferred_analysis(result)
            except IngestionError as error:
                LOGGER.error("Ingestion failed at stage %s for %s", error.stage, upload_name)
                st.error(
                    f"{AR['processing_failed']} (المرحلة: {STAGE_LABELS.get(error.stage, error.stage)})"
                )
                render_stage_statuses(error.stages)
                continue
            except ValueError as exc:
                LOGGER.exception("Ingestion rejected %s", upload_name)
                st.error(
                    AR["unsupported"] if "Unsupported" in str(exc) else AR["processing_failed"]
                )
                continue
            except Exception:
                LOGGER.exception("Unexpected ingestion failure for %s", upload_name)
                st.error(AR["processing_failed"])
                continue
            st.session_state.last_result = result
            st.session_state.setdefault("owned_documents", set()).add(result.document_id)
            # Post-ingestion extras never turn a successful ingestion into a failure.
            try:
                st.session_state.suggested_questions = build_suggestions(result)
            except Exception:  # noqa: BLE001 - optional; logged, not shown as a failure
                LOGGER.exception("Suggested questions failed for %s", upload_name)
                st.session_state.suggested_questions = []

    result = st.session_state.last_result
    if result:
        summary, analysis_payload = document_summary_view(
            result.document_id, result.semantic_summary
        )
        timings = processing_timings(result.stage_statuses, result.elapsed_ms)
        section_header("نتائج تحليل المستند", "معلومات موجزة ومنظمة مستخلصة من المستند.")
        metric_grid(
            [
                ("اسم المستند", result.document_name),
                ("نوع المستند", DOCUMENT_TYPES.get(result.document_type, result.document_type)),
                ("لغة المستند", LANGUAGES.get(result.language, result.language)),
                ("صفحات PDF الفعلية", str(result.page_count or "—")),
                ("صفحات ذات نص", str(result.pages_with_extracted_text or "—")),
                ("عدد الكلمات", f"{result.word_count:,}"),
                ("عدد المقاطع", str(result.chunks_created)),
                (
                    "استراتيجية التقسيم",
                    "ديناميكية" if result.strategy.value == "dynamic" else "ثابتة",
                ),
                ("جاهز للبحث خلال", f"{timings['ready_for_retrieval_ms'] / 1000:.1f} ثانية"),
                ("التحليل الدلالي", semantic_time_label(timings)),
                ("إجمالي وقت المعالجة", f"{timings['total_ms'] / 1000:.1f} ثانية"),
                ("حالة الفهرسة", "مفهرس" if result.indexed else "غير مكتمل"),
                ("حالة المعالجة", PROCESSING_STATE_LABELS.get(timings["state"], timings["state"])),
            ]
        )
        diagnostics = result.processing_diagnostics
        if diagnostics.get("info"):
            st.success(" ".join(diagnostics["info"]))
        if diagnostics.get("warning"):
            st.warning(" ".join(diagnostics["warning"]))
        if diagnostics.get("error"):
            st.error(" ".join(diagnostics["error"]))
        with st.expander("تفاصيل معالجة المستند"):
            st.write(f"الصفحات المعالجة: {result.pages_with_extracted_text}")
            st.write(
                "الصفحات التي وُحّد ترميزها: "
                + ("، ".join(map(str, diagnostics.get("normalized_pages", ()))) or "لا توجد")
            )
            st.write(
                "الصفحات التي احتاجت إعادة بناء: "
                + ("، ".join(map(str, diagnostics.get("reconstruction_pages", ()))) or "لا توجد")
            )
            st.write(
                "الصفحات المرشحة لـ OCR: "
                + ("، ".join(map(str, diagnostics.get("ocr_candidate_pages", ()))) or "لا توجد")
            )
            st.write(
                "الصفحات الفارغة: "
                + ("، ".join(map(str, diagnostics.get("blank_pages", ()))) or "لا توجد")
            )
            st.write("الصفحات الفاشلة: " + ("، ".join(map(str, result.failed_pages)) or "لا توجد"))
            st.write(f"مدة الاستخراج: {diagnostics.get('parsing_duration_ms', 0) / 1000:.2f} ثانية")
            st.write(
                "زمن كل مرحلة: "
                + "، ".join(
                    f"{STAGE_LABELS.get(stage, stage)} {ms / 1000:.2f} ث"
                    for stage, ms in timings["stage_ms"].items()
                )
            )
            st.write(
                "ذاكرة التحليل الدلالي المؤقتة: "
                + ("مستخدمة" if timings["semantic_cache"] == "hit" else "غير مستخدمة")
                + " · المتجهات: "
                + ("أعيد استخدامها" if timings["vectors_reused"] else "حُسبت من جديد")
            )
            stats = result.chunk_statistics
            if stats:
                st.markdown("**إحصاءات المقاطع**")
                st.write(
                    f"الطول: أدنى {stats['minimum_chars']:.0f}، "
                    f"أقصى {stats['maximum_chars']:.0f}، "
                    f"المتوسط {stats['average_chars']:.0f}، "
                    f"الوسيط {stats['median_chars']:.0f} حرفًا"
                )
                st.write(
                    f"متوسط الكلمات: {stats['average_tokens']:.1f} · "
                    f"نسبة التكرار: {stats['duplicate_ratio']:.1%} · "
                    f"تغطية الصفحات: {stats['page_coverage']:.0f}"
                )
        render_stage_statuses(result.stage_statuses)
        if active_pipeline().semantic_analyzer.model:
            semantic_state = result.stage_statuses.get("semantic_analysis", {})
            if analysis_payload is None:
                if semantic_state.get("status") == "failed":
                    st.warning(SEMANTIC_FAILED_MESSAGE)
                    if semantic_state.get("error"):
                        render_provider_error(semantic_state["error"])
                else:
                    st.info(
                        "لا يوجد تحليل دلالي محفوظ لهذا المستند بإعدادات النموذج الحالية. "
                        "يمكن تشغيله دون إعادة استخراج المستند أو فهرسته."
                    )
            else:
                state = analysis_payload.get("status", "complete")
                st.caption(
                    f"التحليل الدلالي: {ANALYSIS_STATUS_LABELS.get(state, state)} · "
                    f"النموذج: {analysis_payload.get('model')} · "
                    f"محفوظ منذ: {analysis_payload.get('cached_at', '—')}"
                )
            if st.button(
                "إعادة التحليل الدلالي" if analysis_payload else "تشغيل التحليل الدلالي",
                key=f"semantic-refresh-{result.document_id}",
            ):
                with st.spinner("جارٍ التحليل الدلالي للمستند كاملًا..."):
                    try:
                        active_pipeline().document_analysis(result.document_id, force=True)
                    except ProviderError as error:
                        st.session_state.semantic_retry_error = error.as_dict()
                    else:
                        st.session_state.pop("semantic_retry_error", None)
                        try:
                            st.session_state.suggested_questions = build_suggestions(result)
                        except Exception:  # noqa: BLE001 - optional
                            LOGGER.exception("Suggested questions failed after re-analysis")
                        st.rerun()
            if st.session_state.get("semantic_retry_error"):
                render_provider_error(st.session_state.semantic_retry_error)
        if summary:
            local_analysis = summary.model == "local-fallback"
            if local_analysis:
                st.info(
                    "وضع التحليل المحلي مفعّل. لا تُعرض الكلمات المتكررة بوصفها مفاهيم "
                    "دلالية. أضف نموذجًا دلاليًا من الإعدادات لتوليد ملخص وفكرة محورية "
                    "ومفاهيم موثقة."
                )
                if result.named_entities:
                    with st.container(border=True):
                        st.subheader("الأسماء والكيانات")
                        st.caption("مستخرجة من أسماء المتحدثين والأسماء المقتبسة في متن النص.")
                        names = " · ".join(html.escape(item) for item in result.named_entities)
                        st.markdown(f'<div class="arabic">{names}</div>', unsafe_allow_html=True)
                if result.concepts:
                    with st.container(border=True):
                        st.subheader("الكلمات المفتاحية المتكررة")
                        st.caption("عبارات متكررة في متن النص؛ ليست مفاهيم دلالية.")
                        keywords = " · ".join(
                            html.escape(format_arabic_display(item, display_mode))
                            for item in result.concepts
                        )
                        st.markdown(f'<div class="arabic">{keywords}</div>', unsafe_allow_html=True)
            else:
                with st.container(border=True):
                    st.subheader("نظرة عامة")
                    st.markdown(
                        f'<div class="arabic">{safe_arabic(summary.summary or summary.core_idea)}</div>',
                        unsafe_allow_html=True,
                    )
                st.subheader("المفاهيم الرئيسية")
                if not summary.concepts:
                    st.info("لم يُستخرج مفهوم دلالي مدعوم بما يكفي من الأدلة.")
                else:
                    for concept in summary.concepts:
                        pages = "، ".join(map(str, concept.source_pages))
                        with st.expander(concept.name):
                            st.markdown(
                                f'<div class="arabic">{safe_arabic(concept.explanation)}</div>',
                                unsafe_allow_html=True,
                            )
                            if concept.evidence:
                                st.caption(
                                    "الأدلة الداعمة" + (f" · الصفحة {pages}" if pages else "")
                                )
                                for quote in evidence_quotes(concept.evidence):
                                    st.markdown(
                                        f'<div class="evidence arabic">«{safe_arabic(quote)}»</div>',
                                        unsafe_allow_html=True,
                                    )
                with st.container(border=True):
                    st.subheader("الفكرة المحورية")
                    st.markdown(
                        f'<div class="arabic">{safe_arabic(summary.core_idea)}</div>',
                        unsafe_allow_html=True,
                    )
                    for quote in evidence_quotes(summary.central_idea_evidence, limit=3):
                        st.markdown(
                            f'<div class="evidence arabic">«{safe_arabic(quote)}»</div>',
                            unsafe_allow_html=True,
                        )
                for title, items in (
                    ("الشخصيات والكيانات", summary.entities),
                    ("الموضوعات", summary.topics),
                ):
                    if items:
                        with st.expander(f"{title} ({len(items)})"):
                            for item in items:
                                st.markdown(
                                    f'<div class="arabic"><strong>{safe_arabic(item.name)}</strong>: '
                                    f"{safe_arabic(item.explanation)}</div>",
                                    unsafe_allow_html=True,
                                )
                with st.expander("تشخيص التحليل الدلالي"):
                    st.json(summary.diagnostics)
            if st.session_state.suggested_questions:
                with st.container(border=True):
                    st.subheader("الأسئلة المقترحة")
                    questions = "".join(
                        f"<li>{html.escape(question)}</li>"
                        for question in st.session_state.suggested_questions
                    )
                    st.markdown(
                        f'<ul class="suggestion-list" dir="rtl">{questions}</ul>',
                        unsafe_allow_html=True,
                    )
        with st.expander("التفاصيل التقنية"):
            reasons = " • ".join(localize_strategy(reason) for reason in result.strategy_reasons)
            st.write(f"سبب استراتيجية التقسيم: {reasons}")
            st.write(f"نموذج التحليل: {summary.model if summary else 'محلي'}")
            st.write(f"إصدار مسار المعالجة: {result.pipeline_version}")
        pages = active_pipeline().sql.document_pages(result.document_id)
        if pages:
            # Stay open once the user has picked a page: each widget change reruns the
            # script, and a collapsed-by-default expander would close on every selection.
            with st.expander(
                "فاحص الاستخراج لكل صفحة", expanded="inspect-page" in st.session_state
            ):
                page_number = st.selectbox(
                    "اختر الصفحة", [page["page_number"] for page in pages], key="inspect-page"
                )
                page_record = next(page for page in pages if page["page_number"] == page_number)
                page_meta = page_record["metadata"]
                extraction = page_meta.get("extraction", {})
                source_content = active_pipeline().sql.source_content(result.document_id)
                is_pdf = bool(source_content) and result.document_name.lower().endswith(".pdf")
                image_col, text_col = st.columns([2, 3])
                with image_col:
                    st.markdown("**صورة الصفحة الفعلية**")
                    if is_pdf:
                        st.image(render_pdf_page(source_content, page_number), width="stretch")
                    else:
                        st.info("صورة الصفحة غير متاحة لهذا التنسيق.")
                with text_col:
                    shown_text = format_arabic_display(page_record["display_text"], display_mode)
                    views = {
                        f"النص المعروض ({display_mode_label})": shown_text,
                        "النص الأصلي المعاد بناؤه (بتشكيل المصدر)": page_record.get(
                            "reconstructed_native_text"
                        )
                        or page_record["display_text"],
                        "نص الاسترجاع المطبّع (للبحث فقط)": page_record.get(
                            "retrieval_normalized_text"
                        )
                        or page_record["retrieval_text"],
                    }
                    for tab, (label, value) in zip(
                        st.tabs(list(views)), views.items(), strict=True
                    ):
                        tab.text_area(
                            label,
                            value,
                            height=260,
                            disabled=True,
                            key=f"view-{page_number}-{label}",
                        )
                    st.download_button(
                        f"تحميل النص المعروض ({display_mode_label})",
                        shown_text,
                        file_name=f"page-{page_number}.txt",
                        mime="text/plain",
                    )
                    with st.expander("تشخيص: مخرجات المحلل الخام (لا تُنسخ ولا تُعرض للمستخدم)"):
                        st.warning(
                            "هذا خرج طبقة نص PDF كما هو (PyMuPDF) أو خرج OCR قبل التحقق، وقد "
                            "يحتوي محارف عرض توافقية أو علامات منفصلة أو ترتيبًا بصريًا. لا "
                            "يُستخدم في البحث أو الإجابات أو الاستشهادات."
                        )
                        st.text_area(
                            "خام PyMuPDF (تشخيصي)",
                            page_record.get("raw_native_text") or "",
                            height=160,
                            disabled=True,
                            key=f"raw-native-{page_number}",
                        )
                        st.text_area(
                            "OCR خام (تشخيصي)",
                            page_record.get("raw_ocr_text") or "لم يُشغّل OCR لهذه الصفحة.",
                            height=120,
                            disabled=True,
                            key=f"raw-ocr-{page_number}",
                        )
                engine = page_record.get("extraction_engine", "native")
                candidates = extraction.get("candidates", {})
                selected = candidates.get(engine, {})
                final_text = page_record["display_text"]
                metric_grid(
                    [
                        ("المحرك المختار", engine),
                        (
                            "النموذج",
                            str(selected.get("model") or selected.get("engine_version") or "—"),
                        ),
                        ("زمن الاستخراج", f"{(selected.get('elapsed_ms') or 0) / 1000:.2f} ث"),
                        ("الكلمات", str(len(final_text.split()))),
                        ("الحروف", str(len(final_text))),
                        (
                            "درجة بوابة الجودة",
                            f"{extraction.get('quality_signals', {}).get('routing_quality_score', 0):.2f}",
                        ),
                        ("دقة OCR (DPI)", str(extraction.get("dpi") or "—")),
                        ("تحتاج مراجعة", "نعم" if page_meta.get("unresolved") else "لا"),
                    ]
                )
                if extraction.get("selection_reason"):
                    st.caption("سبب الاختيار: " + extraction["selection_reason"])
                if extraction.get("fallback_reason"):
                    st.warning("سبب الرجوع: " + extraction["fallback_reason"])
                for warning in extraction.get("warnings", ()):
                    st.warning(warning)
                with st.expander("تشخيص المرشحين وكتل الصفحة"):
                    st.json(
                        {
                            "candidates": {
                                name: {key: value for key, value in data.items() if key != "text"}
                                for name, data in candidates.items()
                            },
                            "blocks": page_meta.get("blocks", []),
                        }
                    )
                # OCR engines are memory-heavy or paid: never offered in the public demo.
                if is_pdf and not DEMO_MODE:
                    st.markdown("**إعادة معالجة هذه الصفحة بمحرك آخر**")
                    engine_label = st.selectbox(
                        "المحرك",
                        [label for label, value in OCR_LABELS.items() if value != "native"],
                        key=f"reprocess-engine-{page_number}",
                    )
                    reprocess_dpi = st.select_slider(
                        "الدقة",
                        options=[200, 250, 300],
                        value=int(ocr_dpi),
                        key=f"reprocess-dpi-{page_number}",
                    )
                    if st.button(
                        "تشغيل OCR لهذه الصفحة وإعادة الفهرسة",
                        key=f"reprocess-page-{page_number}",
                        width="stretch",
                    ):
                        record = active_pipeline().sql.document_record(result.document_id) or {}
                        previous_ocr = tuple(
                            record.get("document_metadata", {}).get("ocr_processed_pages", ())
                        )
                        with st.spinner("يجري تشغيل OCR وإعادة بناء البنية والمقاطع والفهرس..."):
                            refreshed = active_pipeline().ingest(
                                result.document_name,
                                source_content,
                                force_ocr_pages=tuple(sorted({*previous_ocr, page_number})),
                                extraction_mode="native",
                                parser=make_parser(
                                    OCR_LABELS[engine_label],
                                    ocr_device,
                                    int(reprocess_dpi),
                                    ocr_api_key,
                                    "native",
                                ),
                            )
                        st.session_state.last_result = refreshed
                        st.rerun()
                    st.caption(
                        "تُعاد معالجة المستند كاملًا بنسخة مسار المعالجة الحالية، ويُشغَّل OCR على "
                        "هذه الصفحة وعلى الصفحات التي عولجت بـ OCR سابقًا، ثم تُستبدل المقاطع "
                        "والمتجهات القديمة."
                    )
            with st.expander("معاينة المقاطع النصية"):
                rows = active_pipeline().sql.document_chunks(result.document_id)
                page_filter = st.selectbox(
                    "تصفية حسب الصفحة",
                    ["الكل"] + [str(page["page_number"]) for page in pages],
                )
                short_only = st.toggle("إظهار المقاطع القصيرة أو المشتبه بها فقط")
                max_size = max((len(row["text"]) for row in rows), default=1)
                size_limit = st.slider("الحد الأقصى لطول المقطع", 1, max_size, max_size)
                filtered = [
                    row
                    for row in rows
                    if len(row["text"]) <= size_limit
                    and (
                        page_filter == "الكل"
                        or int(page_filter)
                        in json.loads(row["metadata"]).get(
                            "source_pages",
                            [row["page_start"], row["page_end"]],
                        )
                    )
                    and (not short_only or len(row["text"]) < 360)
                ]
                for row_index, row in enumerate(filtered):
                    token_count = active_pipeline().embedder.token_count(row["text"])
                    with st.expander(
                        f"المقطع {row['position'] + 1} · الصفحة {row['page_start'] or '—'} · "
                        f"{len(row['text'])} حرفًا"
                    ):
                        st.markdown(
                            '<div class="arabic">'
                            + safe_arabic(
                                format_arabic_display(
                                    normalize_for_display(row["text"]), display_mode
                                )
                            )
                            + "</div>",
                            unsafe_allow_html=True,
                        )
                        metadata = json.loads(row["metadata"])
                        st.json(
                            {
                                "chunk_id": row["id"],
                                "page_start": row["page_start"],
                                "page_end": row["page_end"],
                                "all_source_pages": metadata.get("source_pages", []),
                                "source_spans": metadata.get("source_spans", []),
                                "block_kinds": metadata.get("block_kinds", []),
                                "characters": len(row["text"]),
                                "words": len(row["text"].split()),
                                "model_tokens": token_count,
                                "strategy": metadata.get("strategy"),
                                "section": row["section"],
                                "previous_chunk": (
                                    filtered[row_index - 1]["id"] if row_index > 0 else None
                                ),
                                "next_chunk": (
                                    filtered[row_index + 1]["id"]
                                    if row_index + 1 < len(filtered)
                                    else None
                                ),
                            }
                        )
    elif not uploads:
        st.info(f"{AR['no_document']} {AR['add_document']}")

    notice = st.session_state.pop("delete_notice", None)
    if notice:
        st.success(notice)
    manageable = visible_documents()
    if DEMO_MODE:
        # Samples are shared by every visitor; only a visitor's own uploads are deletable.
        # Ids, not names: re-uploading a sample's bytes under another name maps to the
        # same shared record (the id is derived from the content hash).
        owned = st.session_state.get("owned_documents", set())
        samples = sample_document_ids()
        manageable = [
            item for item in manageable if item["id"] in owned and item["id"] not in samples
        ]
    if manageable:
        with st.expander(f"إدارة المستندات ({len(manageable)})"):
            st.caption("الحذف يزيل المستند ومقاطعه من SQLite ومتجهاته من Qdrant معًا.")
            names = {item["id"]: item["name"] for item in manageable}
            to_delete = st.selectbox(
                "المستند المراد حذفه",
                options=list(names),
                format_func=lambda value: names[value],
                index=None,
                placeholder="اختر مستندًا",
                key="delete_choice",
            )
            confirm = st.checkbox("أؤكد حذف هذا المستند نهائيًا", key="delete_confirm")
            if st.button("حذف المستند", disabled=not (to_delete and confirm)):
                try:
                    deleted = active_pipeline().delete_document(to_delete)
                except Exception:  # noqa: BLE001 - shown generically, logged in full
                    LOGGER.exception("Delete failed for %s", to_delete)
                    st.error("تعذّر حذف المستند. لم يُحذف شيء من قاعدة SQL؛ أعد المحاولة.")
                else:
                    st.session_state.get("owned_documents", set()).discard(to_delete)
                    last = st.session_state.get("last_result")
                    if last is not None and last.document_id == to_delete:
                        st.session_state.last_result = None
                    for key in ("delete_choice", "delete_confirm"):
                        st.session_state.pop(key, None)
                    # st.rerun() discards this run's output: show the notice on the next run.
                    st.session_state.delete_notice = (
                        "حُذف المستند من قاعدتي البيانات."
                        if deleted
                        else "المستند غير موجود؛ ربما حُذف مسبقًا."
                    )
                    st.rerun()

with chat_tab:
    section_header(
        "المحادثة مع المستندات",
        "اطرح أسئلتك حول محتوى المستندات، واحصل على إجابات مدعومة بالمراجع.",
    )
    documents = visible_documents()
    document_options = {item["id"]: item["name"] for item in documents}
    selected_document = st.selectbox(
        "المستند",
        options=list(document_options),
        format_func=lambda value: document_options[value],
        placeholder="اختر مستندًا",
        index=0 if document_options else None,
        disabled=not document_options,
    )
    toolbar_left, toolbar_right = st.columns(2)
    if toolbar_left.button("محادثة جديدة", width="stretch"):
        st.session_state.messages = []
        st.session_state.last_query = ""
        st.session_state.pop("question_input", None)
        st.rerun()
    if toolbar_right.button("مسح المحادثة", width="stretch"):
        st.session_state.messages = []
        st.session_state.pop("question_input", None)
        st.rerun()

    with st.expander("إعدادات البحث المتقدمة"):
        top_k = st.slider("عدد المقاطع المسترجعة", 1, 10, 5)
        search_strategy_label = st.selectbox(
            "استراتيجية البحث",
            ["هجين: دلالي + كلمات مفتاحية", "دلالي فقط", "كلمات مفتاحية فقط"],
        )
        strategy_map = {
            "هجين: دلالي + كلمات مفتاحية": "hybrid",
            "دلالي فقط": "dense",
            "كلمات مفتاحية فقط": "sparse",
        }
        rerank = st.toggle("إعادة ترتيب النتائج", value=True)
        st.text_input(
            "نموذج توليد الإجابات",
            value=semantic_model or "الوضع الاستخراجي المحلي",
            disabled=True,
        )
        show_details = st.toggle("إظهار التفاصيل التقنية", value=False)

    if st.session_state.suggested_questions and document_options:
        st.caption("أسئلة مقترحة")
        suggestion_columns = st.columns(min(3, len(st.session_state.suggested_questions)))
        for index, suggestion in enumerate(st.session_state.suggested_questions[:3]):
            if suggestion_columns[index].button(suggestion, key=f"suggestion-{index}"):
                run_question(
                    suggestion,
                    selected_document,
                    top_k,
                    strategy_map[search_strategy_label],
                    rerank,
                )
                st.rerun()

    with st.form("question-form", clear_on_submit=True):
        question = st.text_area(
            "السؤال",
            placeholder="اكتب سؤالك عن محتوى المستند...",
            height=100,
            disabled=not document_options,
            key="question_input",
        )
        submitted = st.form_submit_button(
            "إرسال السؤال",
            type="primary",
            disabled=not document_options,
            width="stretch",
        )
    if submitted and question.strip():
        run_question(
            question,
            selected_document,
            top_k,
            strategy_map[search_strategy_label],
            rerank,
        )
        st.rerun()

    for message_index, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            st.markdown(
                f'<div class="chat-user arabic"><strong>أنت</strong><br>{safe_arabic(message["content"])}</div>',
                unsafe_allow_html=True,
            )
            continue
        answer = message["answer"]
        citations = " ".join(f'<span class="citation">[{i}]</span>' for i in answer.citations)
        local_modes = {
            "local-extractive",
            "local-extractive-summary",
            "local-extractive-after-model-error",
            "local-fallback",
            "local-capability",
            "verified-metadata",
        }
        mode = (
            "وضع الإجابات التوليدية"
            if answer.model not in local_modes
            else "الوضع الاستخراجي المحلي"
        )
        st.markdown(
            '<div class="chat-assistant arabic"><strong>الإجابة</strong><br>'
            f"{safe_arabic(format_arabic_display(message['content'], display_mode))}"
            f"<br>{citations}"
            f'<div class="mode-badge">{mode}</div></div>',
            unsafe_allow_html=True,
        )
        intent_value = message.get("intent", "factual_qa")
        st.caption(
            f"نوع الطلب: {INTENT_LABELS.get(intent_value, intent_value)} · "
            f"حالة الإجابة: {STATUS_LABELS.get(answer.status.value, answer.status.value)} · "
            f"الاسترجاع: {'وُجد دليل' if answer.retrieval_status == 'evidence_found' else 'لا يوجد دليل'} · "
            f"النموذج: {MODEL_STATUS_LABELS.get(answer.generation_model_status, answer.generation_model_status)} · "
            f"النمط: {ANALYSIS_MODE_LABELS.get(answer.analysis_mode, answer.analysis_mode)}"
        )
        if (answer.diagnostics or {}).get("dense_degraded"):
            st.warning(
                "لم يُرجع البحث الدلالي (Qdrant) أي متجه لهذا السؤال؛ النتائج من البحث "
                "بالكلمات المفتاحية فقط. راجع تبويب «صحة قاعدة البيانات»."
            )
        if show_details and answer.diagnostics:
            with st.expander("تشخيص الاسترجاع والإجابة"):
                st.json(answer.diagnostics)
        action_a, action_b = st.columns(2)
        with action_a:
            with st.expander(f"نسخ الإجابة ({display_mode_label})"):
                st.code(format_arabic_display(message["content"], display_mode), language=None)
        if action_b.button("إعادة توليد الإجابة", key=f"regenerate-{message_index}"):
            st.session_state.messages = st.session_state.messages[: max(0, message_index - 1)]
            run_question(
                st.session_state.last_query,
                selected_document,
                top_k,
                strategy_map[search_strategy_label],
                rerank,
            )
            st.rerun()
        if answer.citations:
            st.subheader("المراجع الداعمة للإجابة")
            results = message["results"]
            for citation in answer.citations:
                if not 1 <= citation <= len(results):
                    continue
                source = results[citation - 1]
                page = source.metadata.get("page_start")
                section = source.metadata.get("section")
                document_name = source.metadata.get("document_name", "المستند")
                source_text = normalize_for_display(source.text)
                display_text = format_arabic_display(source_text, display_mode)
                excerpt = truncate_graphemes(display_text.strip(), 360, ellipsis="…")
                with st.expander(
                    f"المرجع [{citation}] · {document_name}" + (f" · الصفحة {page}" if page else "")
                ):
                    if section:
                        st.caption(f"القسم: {section}")
                    st.markdown("**المقتطف الداعم**")
                    st.markdown(
                        f'<div class="arabic">{safe_arabic(excerpt)}</div>',
                        unsafe_allow_html=True,
                    )
                    with st.expander("عرض النص الكامل"):
                        st.markdown(
                            f'<div class="arabic">{safe_arabic(display_text)}</div>',
                            unsafe_allow_html=True,
                        )
                    with st.expander(f"نسخ نص المصدر ({display_mode_label})"):
                        st.code(display_text, language=None)
                    if show_details:
                        st.json(
                            {
                                "score": source.score,
                                "dense_rank": source.dense_rank,
                                "sparse_rank": source.sparse_rank,
                                **source.metadata,
                            }
                        )
    if not document_options:
        st.info(f"{AR['no_document']} {AR['add_document']}")

PREFLIGHT_STATUS_LABELS = {
    "valid": "صالح",
    "partial": "صالح جزئيًا",
    "invalid": "غير صالح للقياس",
}
EXCLUSION_LABELS = {
    "dataset_mismatch": "المستند غير موجود في الفهرس",
    "missing_index_data": "بيانات الفهرس ناقصة أو غير متسقة",
    "missing_annotation": "تعليق توضيحي ناقص",
    "stale_annotation": "الدليل المرجعي غير موجود في المقاطع الحالية",
    "single_chunk_document": "مستند من مقطع واحد (الترتيب غير قابل للقياس)",
    "document_wide_question": "سؤال على مستوى المستند كاملًا",
    "no_evidence_annotation": "لا يوجد دليل مرجعي",
}
FAILURE_LABELS = {
    "ok": "ناجح",
    "dataset_mismatch": "عدم تطابق مجموعة البيانات",
    "missing_index": "فهرس مفقود",
    "retrieval_failure": "فشل الاسترجاع",
    "reranking_failure": "فشل إعادة الترتيب",
    "answer_generation_failure": "فشل توليد الإجابة",
    "citation_failure": "فشل الاستشهاد",
    "evaluation_failure": "فشل التقييم",
}
METRIC_LABELS = {
    "answer_correctness": "صحة الإجابة",
    "grounded_correctness": "صحة موثقة بالمصدر",
    "citation_accuracy": "دقة الاستشهاد",
    "citation_completeness": "اكتمال الاستشهاد",
    "groundedness": "الارتباط بالمصدر (على مستوى الادعاءات)",
    "unanswerable_detection": "اكتشاف الأسئلة غير القابلة للإجابة",
    "answer_latency_ms": "زمن الإجابة (ms)",
}
RETRIEVAL_COLUMNS = (
    "hit_rate_at_1",
    "hit_rate_at_3",
    "hit_rate_at_5",
    "hit_rate_at_10",
    "precision_at_5",
    "recall_at_5",
    "recall_at_10",
    "mrr",
    "ndcg_at_10",
    "latency_ms",
)


def fmt_metric(entry) -> str:
    """Undefined metrics are reported as N/A, never as 0."""
    if not isinstance(entry, dict):
        return "N/A" if entry is None else f"{entry:.3f}"
    if entry.get("mean") is None:
        return "N/A"
    return f"{entry['mean']:.3f} (n={entry['n']})"


def split_label(split: str) -> str:
    return "تطوير" if split == "development" else "محجوز للتقييم"


with benchmark_tab:
    section_header(
        "تقييم أداء النظام",
        "معيار مبني على مجموعات بيانات موثقة بأدلة نصية، مع تحقق مسبق من صلاحية القياس.",
    )
    _, _, dataset_meta = rag_benchmark.load_datasets()
    dataset_files = {
        f"{meta['dataset']} · {split_label(meta['split'])} · {meta['items']} سؤالًا": Path(
            meta["file"]
        )
        for meta in dataset_meta
    }
    chosen = st.multiselect("مجموعات البيانات", list(dataset_files), default=list(dataset_files))
    with_answers = st.toggle(
        "تقييم الإجابات أيضًا (يستدعي النموذج التوليدي إن كان مفعّلًا وقد يكلّف)", value=False
    )
    st.caption(
        "يُقاس المعيار على الفهرس الحالي. أسئلة المستندات غير المرفوعة تُستبعد في التحقق "
        "المسبق ولا تُحتسب أصفارًا. للقياس الكامل في فهرس معزول: "
        "python -m pyxon_parser.rag_benchmark --mode isolated --output report.json"
    )
    if st.button("بدء اختبار الأداء", type="primary", width="stretch", disabled=not chosen):
        documents, items, _ = rag_benchmark.load_datasets([dataset_files[name] for name in chosen])
        with st.status("جارٍ التحقق المسبق ثم تنفيذ الحالات...", expanded=True) as status:
            report = rag_benchmark.run_benchmark(
                active_pipeline(),
                documents,
                items,
                answers=with_answers,
                progress=lambda index, total, _id: status.update(
                    label=f"جارٍ تنفيذ الحالة {index} من {total}..."
                ),
            )
            status.update(label=AR["benchmark_complete"], state="complete", expanded=False)
        st.session_state.benchmark_report = report
    report = st.session_state.get("benchmark_report")
    if report:
        check = report["preflight"]
        notice = {"valid": st.success, "partial": st.warning}.get(check["status"], st.error)
        notice(
            f"حالة المعيار: {PREFLIGHT_STATUS_LABELS.get(check['status'], check['status'])} — "
            f"{check['message']}"
        )
        st.write(
            f"العناصر الصالحة: {check['valid_items']} من {check['total_items']} · "
            f"القابلة لقياس الاسترجاع: {check['retrieval_evaluable_items']}"
        )
        excluded = {**check["excluded_by_reason"], **check.get("retrieval_excluded_by_reason", {})}
        if excluded:
            with st.expander("أسباب الاستبعاد"):
                for reason, count in excluded.items():
                    st.write(f"{EXCLUSION_LABELS.get(reason, reason)}: {count}")
        metrics = report.get("metrics")
        if metrics:
            if metrics["retrieval"]:
                st.subheader("مقارنة استراتيجيات الاسترجاع")
                st.dataframe(
                    [
                        {
                            "الاستراتيجية": name,
                            **{key: fmt_metric(values.get(key)) for key in RETRIEVAL_COLUMNS},
                        }
                        for name, values in metrics["retrieval"].items()
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("لا توجد عناصر قابلة لقياس الاسترجاع؛ المقاييس غير معرّفة (N/A).")
            if metrics.get("answers"):
                st.subheader("جودة الإجابات")
                metric_grid(
                    [
                        (METRIC_LABELS.get(key, key), fmt_metric(value))
                        for key, value in metrics["answers"].items()
                    ]
                )
            st.subheader("تصنيف النتائج")
            st.write(
                " · ".join(
                    f"{FAILURE_LABELS.get(name, name)}: {count}"
                    for name, count in metrics["failures"].items()
                )
            )
            with st.expander("تشخيص كل سؤال"):
                st.dataframe(
                    [
                        {
                            "المعرف": row["id"],
                            "المجموعة": row["dataset"],
                            "النوع": row["type"],
                            "السؤال": row["question"],
                            "الإجابة المتوقعة": row["expected_answer"],
                            "الإجابة": truncate_graphemes(
                                (row["answer"] or {}).get("text", ""), 200
                            ),
                            "MRR (هجين + ترتيب)": fmt_metric(
                                row["retrieval"]
                                .get("hybrid_reranked", {})
                                .get("metrics", {})
                                .get("mrr")
                            ),
                            "التصنيف": FAILURE_LABELS.get(row["failure"], row["failure"]),
                        }
                        for row in report.get("items", [])
                    ],
                    width="stretch",
                    hide_index=True,
                )
            usage = report.get("usage")
            if usage and usage["requests"]:
                st.caption(
                    f"استهلاك النموذج: {usage['requests']} طلبًا · "
                    f"{usage['prompt_tokens']:,} رمز إدخال · "
                    f"{usage['completion_tokens']:,} رمز إخراج"
                )
        st.download_button(
            "تصدير النتائج",
            json.dumps(report, ensure_ascii=False, indent=2),
            file_name="benchmark-results.json",
            mime="application/json",
        )

BACKEND_LABELS = {
    "embedded": "محلي مضمَّن (Local embedded)",
    "server": "خادم Qdrant (Local/self-hosted server)",
    "cloud": "سحابي (Qdrant Cloud)",
    "unknown": "غير معروف",
}
SYNC_LABELS = {
    "synchronized": "متزامنة",
    "out_of_sync": "غير متزامنة",
    "dimension_mismatch": "أبعاد المتجهات لا تطابق نموذج التضمين",
    "collection_missing": "المجموعة غير موجودة",
    "unknown": "غير معروفة (تعذّر الاتصال)",
}


def yes_no(value) -> str:
    return "—" if value is None else ("نعم" if value else "لا")


with health_tab:
    section_header(
        "صحة قاعدة البيانات",
        "فحوص حيّة لـ Qdrant وSQLite عند الضغط على الزر؛ لا تُعرض قيم ثابتة ولا يُعدَّل أي شيء.",
    )
    run_full = st.button("فحص الاتصال والبحث المتجهي", type="primary", width="stretch")
    if run_full:
        embedder_, sql_, vectors_ = shared_stores()
        with st.spinner("جارٍ فحص Qdrant وقاعدة SQL..."):
            try:
                st.session_state.db_health = database_health(sql_, vectors_, embedder_)
            except Exception as error:  # noqa: BLE001 - shown, never hidden
                LOGGER.exception("Database health check failed")
                st.session_state.db_health = {
                    "connected": False,
                    "backend": getattr(vectors_, "backend", "unknown"),
                    "connection_error": f"{type(error).__name__}: {str(error)[:200]}",
                    "sync_status": "unknown",
                }
            configured_url = os.getenv("QDRANT_URL", "")
            if configured_url and getattr(vectors_, "backend", "") == "embedded":
                st.session_state.db_configured_probe = probe_configured_backend(
                    configured_url, os.getenv("QDRANT_API_KEY"), vectors_.collection_name
                )
            else:
                st.session_state.pop("db_configured_probe", None)
    health = st.session_state.get("db_health")
    if not health:
        st.info("اضغط الزر لتشغيل الفحص على قاعدة البيانات الفعلية للتطبيق.")
    else:
        if health.get("connected"):
            st.success(
                f"Qdrant متصل · {BACKEND_LABELS.get(health['backend'], health['backend'])} · "
                f"زمن الاتصال {health.get('connection_latency_ms', 0):.1f} ms"
            )
        else:
            st.error(f"تعذّر الاتصال بـ Qdrant: {health.get('connection_error', '')}")
        search = health.get("search_test") or {}
        metric_grid(
            [
                ("حالة الاتصال", "متصل" if health.get("connected") else "غير متصل"),
                ("الخلفية النشطة", BACKEND_LABELS.get(health["backend"], health["backend"])),
                ("المجموعات", "، ".join(health.get("collections", [])) or "—"),
                ("إجمالي المتجهات", str(health.get("vector_count", "—"))),
                ("نموذج التضمين", str(health.get("embedding_model", "—")).split("/")[-1]),
                (
                    "أبعاد المتجه (النموذج / المجموعة)",
                    f"{health.get('embedding_dimension', '—')} / {health.get('vector_size', '—')}",
                ),
                ("مقياس المسافة", str(health.get("distance", "—"))),
                (
                    "زمن البحث المتجهي",
                    f"{search['qdrant_search_ms']:.1f} ms" if search.get("ran") else "—",
                ),
                ("مستندات SQL", str(health.get("sql_documents", "—"))),
                ("مقاطع SQL", str(health.get("sql_chunks", "—"))),
                ("متجهات مفقودة", str(health.get("missing_vectors", "—"))),
                ("متجهات يتيمة", str(health.get("orphaned_vectors", "—"))),
                ("متجهات قديمة", str(health.get("stale_vectors", "—"))),
                ("تكرارات", str(health.get("duplicate_payload_chunk_ids", "—"))),
                (
                    "حالة التزامن",
                    SYNC_LABELS.get(
                        health.get("sync_status", "unknown"), health.get("sync_status")
                    ),
                ),
            ]
        )
        if health.get("sync_status") == "synchronized":
            st.success("كل مقطع في SQL له متجه في Qdrant بالمعرّف نفسه، ولا توجد متجهات زائدة.")
        elif health.get("connected"):
            st.warning(
                "قاعدتا البيانات غير متزامنتين؛ راجع التفاصيل أدناه. لم يُصلَح أي شيء تلقائيًا."
            )
        # Demo mode: other visitors' file names stay hidden; counts remain global.
        shown_names = {item["name"] for item in visible_documents()} if DEMO_MODE else None
        probe_name = search.get("probe_document")
        if shown_names is not None and probe_name not in shown_names:
            probe_name = "مستند آخر"
        if search.get("ran"):
            (st.success if search.get("passed") else st.error)(
                "اختبار البحث المتجهي: "
                + ("نجح" if search.get("passed") else "فشل")
                + f" — المقطع المرجعي من «{probe_name}» استُرجع في الترتيب "
                f"{search.get('self_retrieved_rank') or 'غير موجود'}، وكل النتائج موجودة في SQL: "
                f"{yes_no(search.get('all_hits_in_sql'))}."
            )
        probe = st.session_state.get("db_configured_probe")
        if probe:
            st.warning(
                "التطبيق يعمل الآن على Qdrant المحلي المضمَّن، لكن QDRANT_URL مضبوط في الإعدادات "
                f"على {BACKEND_LABELS.get(probe['backend'], probe['backend'])}. عند إعادة التشغيل "
                "سيستخدم التطبيق الخلفية المضبوطة: "
                + (
                    f"متصلة، وعدد المتجهات فيها {probe.get('vector_count') if probe.get('vector_count') is not None else '0 (المجموعة غير موجودة)'}."
                    if probe.get("connected")
                    else f"تعذّر الاتصال بها ({probe.get('diagnosis') or probe.get('error')})."
                )
            )
        with st.expander("تفاصيل الفحص (لكل مستند)"):
            per_document = [
                row
                for row in health.get("per_document") or []
                if shown_names is None or row.get("document") in shown_names
            ]
            if per_document:
                st.dataframe(per_document, width="stretch", hide_index=True)
            raw = {key: value for key, value in health.items() if key != "per_document"}
            if shown_names is not None and isinstance(raw.get("search_test"), dict):
                # Same redaction as the summary above: no other visitor's file name.
                raw["search_test"] = {**raw["search_test"], "probe_document": probe_name}
            st.json(raw, expanded=False)
            if probe:
                st.json({"configured_backend_probe": probe}, expanded=False)
