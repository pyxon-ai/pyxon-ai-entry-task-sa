from __future__ import annotations

import base64
import io
import json
import os
import re
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

from rapidfuzz.distance import Levenshtein

from .arabic import ARABIC_MARKS, canonicalize_arabic, normalize_for_search
from .models import TextBlock

EXTRACTION_MODES = ("native", "ocr", "auto", "compare")
NATIVE_ENGINE = "native-glyph-layout"


@dataclass(frozen=True)
class ExtractionCandidate:
    engine: str
    text: str
    elapsed_ms: float
    metadata: dict = field(default_factory=dict)


@dataclass
class NativePage:
    """Native text-layer result for one physical page, before candidate selection."""

    page_number: int
    raw_native_text: str
    blocks: list[TextBlock]
    has_images: bool
    elapsed_ms: float = 0.0

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)


class ExtractionProvider(Protocol):
    name: str

    def extract(self, image: bytes, *, page_number: int, dpi: int) -> ExtractionCandidate: ...


_MARK = re.compile(f"[{ARABIC_MARKS}]")
_LETTER = re.compile("[ء-يٱ-ۓ]")
_SHORT_VOWELS = set("َُِ")
_ALL_VOWELS = _SHORT_VOWELS | set("ًٌٍ")


_WASL_PREFIXES = frozenset({"و", "ف", "ال", "وال", "فال", "بال", "كال", "لل"})


def strip_marks(text: str) -> str:
    return _MARK.sub("", text)


def agreement_error(left: str, right: str) -> float:
    """CER between two candidates after canonicalization, without diacritics."""
    a = strip_marks(canonicalize_arabic(left))
    b = strip_marks(canonicalize_arabic(right))
    if not a and not b:
        return 0.0
    return Levenshtein.distance(a, b) / max(len(a), len(b), 1)


class TextQualityGate:
    """Linguistic and encoding signals that flag corrupted Arabic text.

    Valid Unicode can still be corrupt Arabic, so besides encoding signals
    (replacement / private-use characters) the gate checks orthography that a
    correct transcription cannot violate: a haraka starting a word, two
    vowels or sukun plus a vowel on one letter, short vowels on a bare alef,
    and implausible token lengths. Thresholds were set by contrasting the
    corrupted legacy PyMuPDF output with verified pages (benchmarks/ocr/README.md).
    """

    def assess(self, text: str) -> tuple[dict[str, float], tuple[str, ...]]:
        canonical = canonicalize_arabic(text)
        tokens = canonical.split()
        letters = len(_LETTER.findall(canonical))
        alpha = sum(char.isalpha() for char in canonical)
        violations = 0
        for token in tokens:
            bases: list[str] = []
            groups: list[list[str]] = []
            for char in token:
                if _MARK.fullmatch(char):
                    if groups:
                        groups[-1].append(char)
                else:
                    bases.append(char)
                    groups.append([])
            for position, (base, marks) in enumerate(zip(bases, groups, strict=True)):
                vowels = [m for m in marks if m in _ALL_VOWELS]
                if len(vowels) > 1 or ("ْ" in marks and vowels):
                    violations += 1
                # A written vowel on hamzat al-wasl is legitimate: word-initial
                # (اُدْنُ) or right after the article (الاِسْتِخْراج). Elsewhere a
                # bare alef cannot carry a short vowel.
                elif (
                    base == "ا"
                    and position > 0
                    and "".join(bases[:position]) not in _WASL_PREFIXES
                    and any(m in _SHORT_VOWELS for m in marks)
                ):
                    violations += 1
        plain_tokens = [strip_marks(token) for token in tokens]
        signals = {
            "text_length": float(len(canonical)),
            "arabic_letter_ratio": letters / max(alpha, 1),
            "replacement_character_ratio": (text.count("�") + len(re.findall("[-]", text)))
            / max(len(text), 1),
            "word_initial_mark_ratio": sum(1 for t in tokens if _MARK.match(t))
            / max(len(tokens), 1),
            "orthographic_violation_ratio": violations / max(letters, 1),
            "single_letter_token_ratio": sum(
                len(token) == 1 and bool(_LETTER.match(token)) for token in plain_tokens
            )
            / max(len(plain_tokens), 1),
            # Glued-word signal applies to Arabic tokens only: long Latin tokens
            # (hyphenated terms, URLs, identifiers) are normal in English text.
            "long_token_ratio": sum(
                len(token) >= 16 and bool(_LETTER.search(token)) for token in plain_tokens
            )
            / max(len(plain_tokens), 1),
        }
        penalties = (
            min(signals["replacement_character_ratio"] * 50, 0.4)
            + min(signals["word_initial_mark_ratio"] * 4, 0.4)
            + min(signals["orthographic_violation_ratio"] * 15, 0.4)
            + min(max(signals["single_letter_token_ratio"] - 0.03, 0) * 4, 0.3)
            + min(signals["long_token_ratio"] * 6, 0.3)
        )
        signals["routing_quality_score"] = max(0.0, 1.0 - penalties)
        warnings: list[str] = []
        if signals["word_initial_mark_ratio"] > 0.02:
            warnings.append("علامات تشكيل في بداية كلمات: ترتيب المحارف أو حدود الكلمات غير موثوق.")
        if signals["orthographic_violation_ratio"] > 0.01:
            warnings.append("تشكيل مخالف للإملاء العربي (حركتان على حرف أو حركة على ألف).")
        if signals["long_token_ratio"] > 0.03:
            warnings.append("كلمات طويلة على نحو غير معتاد: يُرجّح التصاق الكلمات.")
        if signals["single_letter_token_ratio"] > 0.08:
            warnings.append("حروف منفردة كثيرة: يُرجّح تفكك الكلمات.")
        if signals["replacement_character_ratio"] > 0.001:
            warnings.append("محارف تالفة أو غير مربوطة بيونيكود في طبقة النص.")
        return signals, tuple(warnings)

    @staticmethod
    def reliable(signals: dict[str, float]) -> bool:
        return (
            signals.get("routing_quality_score", 0.0) >= 0.85
            and signals.get("text_length", 0.0) >= 20
        )


def render_pdf_page(content: bytes, page_number: int, dpi: int) -> bytes:
    """Render one physical page to PNG without binarization or cropping."""
    import fitz

    with fitz.open(stream=content, filetype="pdf") as document:
        pixmap = document[page_number - 1].get_pixmap(dpi=dpi, alpha=False)
        return pixmap.tobytes("png")


class NuqtaOCRExtractor:
    """Nuqta Arabic OCR (Qwen3.5-based, Apache-2.0), loaded lazily on first use.

    Uses the official ``nuqta-ocr`` library so the published prompt
    ("as-written": only visible tashkeel), 2.4 MP page sizing, greedy decoding
    and loop guard match the model card. Runs on CPU in float32 when no
    supported GPU is available.
    """

    MODELS = {
        "nuqta-0.8b": "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B",
        "nuqta-4b": "SalahALHaismawi/Nuqta-Arabic-OCR-4B",
    }

    def __init__(self, model: str = "nuqta-0.8b", device: str = "auto", mode: str = "as-written"):
        self.model = model
        self.name = model
        self.device = device
        self.mode = mode
        self._ocr = None

    def _load(self):
        if self._ocr is None:
            try:
                import torch
                from nuqta import OCR
            except ImportError as exc:
                raise RuntimeError(
                    "Nuqta OCR is optional. Install the 'ocr-nuqta' dependency profile first."
                ) from exc
            cuda = self.device in {"auto", "cuda"} and torch.cuda.is_available()
            bf16 = cuda and torch.cuda.is_bf16_supported()
            self._ocr = OCR(
                self.model,
                backend="transformers",
                device_map="auto" if cuda else "cpu",
                dtype="bfloat16" if bf16 else ("float16" if cuda else "float32"),
            )
            self.resolved_device = "cuda" if cuda else "cpu"
        return self._ocr

    def extract(self, image: bytes, *, page_number: int, dpi: int) -> ExtractionCandidate:
        from PIL import Image

        ocr = self._load()
        started = time.perf_counter()
        result = ocr.read(Image.open(io.BytesIO(image)).convert("RGB"), mode=self.mode)
        page = result.pages[0] if getattr(result, "pages", None) else result
        return ExtractionCandidate(
            self.name,
            str(result.text),
            (time.perf_counter() - started) * 1000,
            {
                "page_number": page_number,
                "dpi": dpi,
                "model": self.MODELS.get(self.model, self.model),
                "mode": self.mode,
                "device": self.resolved_device,
                "looped": bool(getattr(page, "looped", False)),
                "loop_fallback": bool(getattr(page, "fallback", False)),
            },
        )


class PaddleOCRExtractor:
    name = "paddleocr-arabic"

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise RuntimeError(
                    "PaddleOCR is optional. Install the 'ocr-paddle' dependency profile first."
                ) from exc
            self._model = PaddleOCR(
                lang="ar",
                device=self.device,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return self._model

    def extract(self, image: bytes, *, page_number: int, dpi: int) -> ExtractionCandidate:
        started = time.perf_counter()
        # delete=False: Windows cannot reopen a NamedTemporaryFile while it is open.
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            handle.write(image)
        try:
            results = list(self._load().predict(handle.name))
        finally:
            os.unlink(handle.name)
        texts: list[str] = []
        for result in results:
            payload = getattr(result, "json", result)
            if callable(payload):
                payload = payload()
            if isinstance(payload, str):
                payload = json.loads(payload)
            data = payload.get("res", payload) if isinstance(payload, dict) else {}
            texts.extend(str(item) for item in data.get("rec_texts", ()) if str(item).strip())
        return ExtractionCandidate(
            self.name,
            "\n".join(texts),
            (time.perf_counter() - started) * 1000,
            {"page_number": page_number, "dpi": dpi, "device": self.device},
        )


class FalconArabicOCRExtractor:
    name = "falcon-ocr"

    def __init__(self, device: str = "auto", model_name: str = "tiiuae/Falcon-OCR") -> None:
        self.device = device
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM
            except ImportError as exc:
                raise RuntimeError(
                    "Falcon OCR is optional and requires torch>=2.5, transformers, "
                    "Pillow, and einops."
                ) from exc
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map=self.device,
            )
        return self._model

    def extract(self, image: bytes, *, page_number: int, dpi: int) -> ExtractionCandidate:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Falcon OCR requires Pillow.") from exc
        started = time.perf_counter()
        output = self._load().generate(Image.open(io.BytesIO(image)), category="text")
        text = output[0] if isinstance(output, (list, tuple)) else str(output)
        return ExtractionCandidate(
            self.name,
            str(text),
            (time.perf_counter() - started) * 1000,
            {"page_number": page_number, "dpi": dpi, "model": self.model_name},
        )


class QariOCRExtractor:
    name = "qari-ocr"

    def __init__(
        self,
        device: str = "auto",
        model_name: str = "NAMAA-Space/Qari-OCR-0.2.2.1-VL-2B-Instruct",
    ) -> None:
        self.device = device
        self.model_name = model_name
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise RuntimeError(
                    "Qari OCR is optional and requires transformers, accelerate, "
                    "Pillow, and GPU memory."
                ) from exc
            self._pipeline = pipeline(
                "image-text-to-text", model=self.model_name, device_map=self.device
            )
        return self._pipeline

    def extract(self, image: bytes, *, page_number: int, dpi: int) -> ExtractionCandidate:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Qari OCR requires Pillow.") from exc
        started = time.perf_counter()
        prompt = (
            "Return only the complete plain-text transcription in natural reading order. "
            "Preserve Arabic diacritics exactly as visible. Do not infer missing text."
        )
        output = self._load()(
            images=Image.open(io.BytesIO(image)), text=prompt, max_new_tokens=4096
        )
        item = output[0] if isinstance(output, list) else output
        text = item.get("generated_text", "") if isinstance(item, dict) else str(item)
        return ExtractionCandidate(
            self.name,
            str(text),
            (time.perf_counter() - started) * 1000,
            {"page_number": page_number, "dpi": dpi, "model": self.model_name},
        )


class MistralOCRExtractor:
    name = "mistral-ocr"

    def __init__(self, api_key: str, base_url: str = "https://api.mistral.ai/v1") -> None:
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is required for remote OCR")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def extract(self, image: bytes, *, page_number: int, dpi: int) -> ExtractionCandidate:
        started = time.perf_counter()
        encoded = base64.b64encode(image).decode("ascii")
        payload = json.dumps(
            {
                "model": "mistral-ocr-latest",
                "document": {
                    "type": "image_url",
                    "image_url": f"data:image/png;base64,{encoded}",
                },
                "include_image_base64": False,
            }
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/ocr",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
            result = json.loads(response.read())
        text = "\n".join(page.get("markdown", "") for page in result.get("pages", ()))
        return ExtractionCandidate(
            self.name,
            text,
            (time.perf_counter() - started) * 1000,
            {"page_number": page_number, "dpi": dpi, "remote": True},
        )


def _provider(selected: str, device: str, api_key: str, base_url: str) -> ExtractionProvider | None:
    selected = selected.strip().lower()
    if selected in {"", "none", "native"}:
        return None
    if selected in {"nuqta", "nuqta-0.8b"}:
        return NuqtaOCRExtractor("nuqta-0.8b", device)
    if selected == "nuqta-4b":
        return NuqtaOCRExtractor("nuqta-4b", device)
    if selected == "paddle":
        return PaddleOCRExtractor(device)
    if selected == "falcon":
        return FalconArabicOCRExtractor(device)
    if selected == "qari":
        return QariOCRExtractor(device)
    if selected == "mistral":
        return MistralOCRExtractor(api_key, base_url)
    raise ValueError(f"Unknown OCR provider: {selected}")


def provider_from_environment() -> ExtractionProvider | None:
    return _provider(
        os.getenv("OCR_PROVIDER", "native"),
        os.getenv("OCR_DEVICE", "auto"),
        os.getenv("MISTRAL_API_KEY", ""),
        os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
    )


def provider_from_config(
    provider: str,
    *,
    device: str = "auto",
    api_key: str = "",
    base_url: str = "https://api.mistral.ai/v1",
) -> ExtractionProvider | None:
    return _provider(provider, device, api_key, base_url)


def segment_like(reference: list[str], text: str) -> list[str]:
    """Split ``text`` into len(reference) parts aligned with the reference segments.

    Gives an OCR transcription the block structure (kinds, bounding boxes) of
    the native layout of the same page. Alignment runs on base letters; cut
    points snap to the nearest whitespace.
    """
    if len(reference) <= 1:
        return [text.strip()]
    ref_plain = ""
    cuts: list[int] = []
    for segment in reference[:-1]:
        ref_plain += strip_marks(segment) + "\n"
        cuts.append(len(ref_plain))
    ref_plain += strip_marks(reference[-1])
    positions = [i for i, char in enumerate(text) if not _MARK.fullmatch(char)]
    hyp_plain = "".join(text[i] for i in positions)
    mapping: dict[int, int] = {}
    for block in Levenshtein.opcodes(ref_plain, hyp_plain):
        span = max(block.src_end - block.src_start, 1)
        for offset in range(block.src_end - block.src_start + 1):
            dest = block.dest_start + round(offset * (block.dest_end - block.dest_start) / span)
            mapping.setdefault(block.src_start + offset, dest)
    parts: list[str] = []
    previous = 0
    for cut in cuts:
        plain_index = min(mapping.get(cut, len(hyp_plain)), len(hyp_plain))
        index = positions[plain_index] if plain_index < len(positions) else len(text)
        window = range(max(previous, index - 12), min(len(text), index + 12))
        spaces = [i for i in window if text[i].isspace()]
        if spaces:
            index = min(spaces, key=lambda i: abs(i - index))
        index = max(index, previous)
        parts.append(text[previous:index].strip())
        previous = index
    parts.append(text[previous:].strip())
    return parts


def _ocr_blocks(text: str, page_number: int, engine: str) -> list[TextBlock]:
    """Blocks for a page without a usable text layer (scans): one per OCR line."""
    lines = [line.strip() for line in canonicalize_arabic(text, keep_lines=True).splitlines()]
    blocks = []
    for index, line in enumerate(lines):
        if not line:
            continue
        digits_only = bool(re.fullmatch(r"[\s\-–—0-9٠-٩]{1,6}", line))
        kind = "page_number" if digits_only and index in {0, len(lines) - 1} else "body_paragraph"
        blocks.append(
            TextBlock(
                text=line,
                page=page_number,
                kind=kind,
                metadata={
                    "physical_page": page_number,
                    "structural_category": kind,
                    "classification_reasons": ("ocr line without layout",),
                },
            )
        )
    return blocks


def _pymupdf_version() -> str:
    try:
        import fitz

        return f"PyMuPDF {fitz.VersionBind}"
    except Exception:  # pragma: no cover - informational only
        return "PyMuPDF"


class AdaptivePageExtractor:
    """Choose, per physical page, between the native text layer and OCR candidates.

    Modes
    -----
    native   native glyph-layout text only.
    ocr      OCR every page with content, even when a text layer exists.
    auto     OCR only pages whose native text fails the quality gate.
    compare  run native and every configured engine, keep all candidates,
             select as in auto.
    """

    def __init__(
        self,
        provider: ExtractionProvider | None = None,
        dpi: int | None = None,
        *,
        mode: str | None = None,
        compare_providers: tuple[ExtractionProvider, ...] = (),
    ) -> None:
        self.provider = provider
        self.compare_providers = compare_providers
        self.dpi = dpi or int(os.getenv("OCR_DPI", "300"))
        if self.dpi not in {200, 250, 300}:
            raise ValueError("OCR_DPI must be 200, 250 or 300")
        self.mode = (mode or os.getenv("EXTRACTION_MODE", "auto")).strip().lower()
        if self.mode not in EXTRACTION_MODES:
            raise ValueError(f"Extraction mode must be one of {EXTRACTION_MODES}")
        self.gate = TextQualityGate()

    def _engines(self, mode: str) -> list[ExtractionProvider]:
        engines = [self.provider] if self.provider is not None else []
        if mode == "compare":
            engines += [p for p in self.compare_providers if p is not None and p not in engines]
        return engines

    def improve_pdf(
        self,
        content: bytes,
        pages: list[NativePage],
        metadata: dict,
        *,
        force_ocr_pages: tuple[int, ...] = (),
        mode: str | None = None,
    ) -> tuple[list[TextBlock], dict]:
        mode = (mode or self.mode).lower()
        if mode not in EXTRACTION_MODES:
            raise ValueError(f"Extraction mode must be one of {EXTRACTION_MODES}")
        output: list[TextBlock] = []
        records: dict[int, dict] = {}
        ocr_pages: list[int] = []
        unresolved: list[int] = []
        for page in pages:
            record, blocks = self.extract_page(
                content, page, mode, forced=page.page_number in force_ocr_pages
            )
            records[page.page_number] = record
            output.extend(blocks)
            if record["extraction_engine"] != NATIVE_ENGINE:
                ocr_pages.append(page.page_number)
            if record["unresolved"]:
                unresolved.append(page.page_number)
        metadata = {
            **metadata,
            "extraction_mode": mode,
            "ocr_provider": self.provider.name if self.provider else None,
            "ocr_dpi": self.dpi,
            "ocr_processed_pages": tuple(ocr_pages),
            "unresolved_pages": tuple(unresolved),
            "page_extractions": records,
        }
        if unresolved:
            warning = "صفحات تحتاج إلى مراجعة بعد الاستخراج: " + "، ".join(map(str, unresolved))
            metadata["warnings"] = tuple(dict.fromkeys((*metadata.get("warnings", ()), warning)))
        return output, metadata

    def extract_page(
        self, content: bytes, page: NativePage, mode: str, *, forced: bool = False
    ) -> tuple[dict, list[TextBlock]]:
        native_text = page.text
        native_signals, native_warnings = self.gate.assess(native_text)
        native_ok = bool(native_text.strip()) and self.gate.reliable(native_signals)
        has_content = bool(native_text.strip()) or page.has_images
        candidates: dict[str, dict] = {
            NATIVE_ENGINE: {
                "text": native_text,
                "quality_signals": native_signals,
                "warnings": native_warnings,
                "elapsed_ms": page.elapsed_ms,
                "engine_version": _pymupdf_version(),
            }
        }
        wants_ocr = has_content and (
            forced or mode in {"ocr", "compare"} or (mode == "auto" and not native_ok)
        )
        fallback_reason = None
        if wants_ocr and not self._engines(mode):
            fallback_reason = "OCR مطلوب لكن لم يُضبط أي محرك OCR؛ استُخدم النص الأصلي."
        ocr_results: list[ExtractionCandidate] = []
        if wants_ocr:
            for engine in self._engines(mode):
                name = getattr(engine, "name", "ocr")
                try:
                    image = render_pdf_page(content, page.page_number, self.dpi)
                    candidate = engine.extract(image, page_number=page.page_number, dpi=self.dpi)
                except Exception as exc:  # recorded per engine; the page falls back
                    candidates[name] = {"error": f"{type(exc).__name__}: {exc}"}
                    fallback_reason = f"تعذر تشغيل {name}: {exc}"
                    continue
                signals, warnings = self.gate.assess(candidate.text)
                candidates[candidate.engine] = {
                    "text": candidate.text,
                    "quality_signals": signals,
                    "warnings": warnings,
                    "elapsed_ms": candidate.elapsed_ms,
                    "agreement_error_vs_native": (
                        agreement_error(native_text, candidate.text)
                        if native_text.strip()
                        else None
                    ),
                    **candidate.metadata,
                }
                ocr_results.append(candidate)

        def score(engine: str) -> float:
            return candidates[engine]["quality_signals"].get("routing_quality_score", 0.0)

        usable = [
            c
            for c in ocr_results
            if c.text.strip()
            and not candidates[c.engine].get("looped")
            and (
                self.gate.reliable(candidates[c.engine]["quality_signals"])
                # When the text layer itself is unusable, the better-scoring OCR
                # output wins even if imperfect; the page is flagged unresolved.
                or (
                    not native_ok
                    and len(c.text.strip()) > len(native_text.strip())
                    and (
                        score(c.engine) > score(NATIVE_ENGINE)
                        or len(canonicalize_arabic(native_text)) < 20
                    )
                )
            )
        ]
        usable.sort(key=lambda c: -score(c.engine))
        selected, reason = NATIVE_ENGINE, "النص الأصلي اجتاز بوابة الجودة."
        if usable and not native_text.strip():
            selected, reason = usable[0].engine, "لا توجد طبقة نصية؛ استُخدم OCR."
        elif usable and (forced or mode == "ocr"):
            selected, reason = usable[0].engine, "فُرض OCR لهذه الصفحة."
        elif usable and not native_ok:
            selected, reason = usable[0].engine, "النص الأصلي لم يجتز بوابة الجودة؛ اختير OCR."
        elif ocr_results and not usable and (forced or mode == "ocr" or not native_ok):
            fallback_reason = (
                fallback_reason or "مخرجات OCR لم تجتز بوابة الجودة؛ استُخدم النص الأصلي."
            )
        if selected == NATIVE_ENGINE and fallback_reason:
            reason = fallback_reason

        if selected == NATIVE_ENGINE:
            blocks = page.blocks
            raw_ocr = ocr_results[0].text if ocr_results else ""
        else:
            raw_ocr = next(c.text for c in ocr_results if c.engine == selected)
            agreement = candidates[selected]["agreement_error_vs_native"]
            if page.blocks and agreement is not None and agreement < 0.35:
                parts = segment_like([b.text for b in page.blocks], canonicalize_arabic(raw_ocr))
                blocks = [
                    TextBlock(
                        text=part,
                        page=block.page,
                        kind=block.kind,
                        metadata={**block.metadata, "layout_source": NATIVE_ENGINE},
                    )
                    for block, part in zip(page.blocks, parts, strict=True)
                    if part
                ]
            else:
                blocks = _ocr_blocks(raw_ocr, page.page_number, selected)
        blocks = [
            TextBlock(
                text=block.text,
                page=block.page,
                kind=block.kind,
                raw_text=block.raw_text,
                metadata={**block.metadata, "extraction_engine": selected},
            )
            for block in blocks
        ]
        selected_signals = candidates[selected]["quality_signals"]
        disagreeing = [
            c.engine
            for c in ocr_results
            if (candidates[c.engine].get("agreement_error_vs_native") or 0.0) > 0.1
        ]
        unresolved = has_content and (
            not self.gate.reliable(selected_signals)
            or (selected == NATIVE_ENGINE and bool(disagreeing))
        )
        selected_text = "\n".join(block.text for block in blocks)
        record = {
            "raw_native_text": page.raw_native_text,
            "reconstructed_native_text": native_text,
            "raw_ocr_text": raw_ocr,
            "selected_display_text": selected_text,
            "normalized_retrieval_text": normalize_for_search(selected_text),
            "extraction_engine": selected,
            "selection_reason": reason,
            "fallback_reason": fallback_reason,
            "quality_signals": selected_signals,
            "warnings": tuple(candidates[selected].get("warnings", ())),
            "unresolved": bool(unresolved),
            "agreement_error_vs_native": candidates[selected].get("agreement_error_vs_native"),
            "candidates": candidates,
            "dpi": self.dpi if ocr_results else None,
        }
        return record, blocks
