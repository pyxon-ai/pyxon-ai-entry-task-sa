from __future__ import annotations

import re
import unicodedata

# Quranic annotation marks and Arabic harakat. Original text is never modified in storage.
ARABIC_MARKS = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed"
_DIACRITICS = re.compile(f"[{ARABIC_MARKS}]")
_MARKS_ONLY = re.compile(f"[\\s\u0640]*([{ARABIC_MARKS}]+)")


def _compat_char(char: str) -> str:
    """NFKC one character, without the space NFKC puts in front of isolated harakat.

    Presentation forms such as U+FC60 (shadda+fatha, isolated) and U+FE76
    (fatha, isolated) decompose to ``U+0020 + marks``. Inserting that space
    splits the word the mark belongs to, so only the marks are kept.
    """
    if not ("\ufb50" <= char <= "\ufdff" or "\ufe70" <= char <= "\ufeff"):
        return char
    decomposed = unicodedata.normalize("NFKC", char)
    marks_only = _MARKS_ONLY.fullmatch(decomposed)
    return marks_only.group(1) if marks_only else decomposed


def canonicalize_arabic(text: str, *, keep_lines: bool = False) -> str:
    """Canonical text used for comparison and display: logical Unicode, NFC mark order.

    It is lossless for content: letters, harakat, punctuation and digits are
    kept; only encoding variants (presentation forms, bidi controls, tatweel,
    whitespace runs) are unified.
    """
    text = "".join(_compat_char(char) for char in text)
    text = unicodedata.normalize("NFKC", text)
    text = _BIDI_CONTROLS_ANY.sub("", text).replace("\u0640", "")
    text = unicodedata.normalize("NFC", text)
    # Tanween fath written on a final alef / alef maksura and on the letter
    # before it render identically; use the letter-before encoding.
    text = _TANWEEN_ON_ALEF.sub(lambda m: "\u064b" + m.group(1), text)
    if keep_lines:
        lines = (re.sub(r"[^\S\n]+", " ", line).strip() for line in text.splitlines())
        return "\n".join(line for line in lines if line)
    return re.sub(r"\s+", " ", text).strip()


_TANWEEN_ON_ALEF = re.compile("([اى])ً")
_BIDI_CONTROLS_ANY = re.compile("[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_ARABIC = re.compile("[\u0600-\u06ff]")
_WHITESPACE = re.compile(r"\s+")
_BIDI_CONTROLS = re.compile("[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_PRESENTATION_FORMS = re.compile("[\ufb50-\ufdff\ufe70-\ufeff]")
_SPLIT_ARTICLE = re.compile(r"\b(ال[بتثجحخدذرزسشصضطظعغفقكلمنهو])\s+([ء-ي]{2,})\b")
_PARTIAL_DISPLAY_MARKS = re.compile("[\u0610-\u061a\u064b-\u0650\u0652-\u065f\u0670\u06d6-\u06ed]")


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC.search(unicodedata.normalize("NFKC", text)))


def strip_diacritics(text: str) -> str:
    # Canonicalization converts Arabic Presentation Forms commonly embedded in
    # PDFs into normal code points without NFKC's spurious spaces before
    # isolated harakat. The original source text remains untouched.
    return _DIACRITICS.sub("", canonicalize_arabic(text, keep_lines=True))


def normalize_for_search(text: str) -> str:
    """Create a recall-oriented search form while preserving the original elsewhere."""
    text = _BIDI_CONTROLS.sub("", strip_diacritics(text)).replace("ـ", "")
    translation = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"})
    text = text.translate(translation).casefold()
    text = _WHITESPACE.sub(" ", text).strip()
    # Some Arabic PDFs expose the legacy lam-meem ligature as "امل..." and
    # insert a space inside words such as "الص ديق". Repair only the search
    # copy; stored source text remains byte-for-byte attributable to the file.
    text = re.sub(r"\bامل(?=[ء-ي])", "الم", text)
    text = _SPLIT_ARTICLE.sub(r"\1\2", text)
    text = re.sub(r"\bيا(?=[ء-ي]{3,})", "يا ", text)
    return text


_ARABIC_TOKEN = re.compile(r"^[ء-ي]+$")


def clitic_variants(token: str) -> tuple[str, ...]:
    """Search forms of a normalized Arabic token without attached proclitics.

    ``والمحطة`` -> ``المحطة``; ``فالقرار`` -> ``القرار``; ``بالكتاب``/``كالكتاب`` ->
    ``الكتاب``; ``للكتاب`` -> ``الكتاب``. Only used for the sparse index and
    queries, never for stored or displayed text. Stems shorter than three
    letters are not produced and short words keep their first letter, which limits
    false splits (``وجد``, ``ورقة`` and ``فقال`` stay whole).
    """
    if not _ARABIC_TOKEN.match(token):
        return ()
    variants: list[str] = []
    stem = token
    if stem[0] in "وف" and len(stem) >= 5:
        stem = stem[1:]
        variants.append(stem)
    if stem[:3] in {"بال", "كال"} and len(stem) >= 6:
        variants.append("ال" + stem[3:])
    elif stem.startswith("لل") and len(stem) >= 5:
        variants.append("ال" + stem[2:])
    return tuple(dict.fromkeys(v for v in variants if v != token))


def expand_clitics(normalized_text: str) -> str:
    """Normalized text plus clitic-free variants of its tokens (sparse index only)."""
    extra = [v for token in normalized_text.split() for v in clitic_variants(token)]
    return f"{normalized_text} {' '.join(extra)}" if extra else normalized_text


def truncate_graphemes(text: str, limit: int, *, ellipsis: str = "") -> str:
    """Shorten ``text`` to at most ``limit`` characters without splitting a letter from its
    marks (harakat, shadda, Quranic signs) or, where possible, a word.

    Plain slicing (``text[:n]``) can end between a letter and its combining marks, which
    displays the letter bare or leaves a dangling mark at the start of the next segment."""
    if len(text) <= limit:
        return text
    cut = limit
    while cut > 0 and _DIACRITICS.match(text[cut]):
        cut -= 1  # never end inside a letter + marks cluster
    space = text.rfind(" ", 0, cut + 1)
    if space > limit // 2:
        cut = space  # prefer a word boundary when it does not lose much text
    return text[:cut].rstrip() + ellipsis


def normalize_for_display(text: str) -> str:
    """Normalize presentation forms for display without removing Arabic diacritics."""
    return canonicalize_arabic(text, keep_lines=True)


def format_arabic_display(text: str, mode: str = "source") -> str:
    """Return a display-only Arabic representation.

    ``source`` preserves every printed mark, ``partial`` keeps shadda while
    hiding optional vowel marks, and ``none`` hides all Arabic marks.  This
    function must never be used for storage, offsets, retrieval, or embeddings.
    """
    source = normalize_for_display(text)
    if mode == "source":
        return source
    if mode == "partial":
        return _PARTIAL_DISPLAY_MARKS.sub("", source)
    if mode == "none":
        return strip_diacritics(source)
    raise ValueError(f"Unsupported Arabic display mode: {mode}")


def diacritic_diagnostics(text: str) -> dict[str, int]:
    """Observable Unicode mark signals; these are not accuracy claims."""
    normalized = normalize_for_display(text)
    detached = duplicate = order_violations = 0
    previous_base = False
    marks_on_base: set[str] = set()
    previous_class = 0
    for char in normalized:
        combining = unicodedata.combining(char)
        is_mark = bool(_DIACRITICS.fullmatch(char))
        if is_mark:
            if not previous_base:
                detached += 1
            if char in marks_on_base:
                duplicate += 1
            marks_on_base.add(char)
            if previous_class and combining and combining < previous_class:
                order_violations += 1
            previous_class = combining
            continue
        if char.isspace() or not ("\u0600" <= char <= "\u06ff"):
            previous_base = False
        else:
            previous_base = True
        marks_on_base = set()
        previous_class = 0
    return {
        "detached_marks": detached,
        "duplicate_marks": duplicate,
        "combining_order_violations": order_violations,
        "presentation_forms": len(_PRESENTATION_FORMS.findall(text)),
    }


def reconstruct_pdf_line(words: list[tuple]) -> str:
    """Rebuild a visual line, merging glyph fragments only when geometry requires it."""
    if not words:
        return ""
    expanded = [
        (
            float(item[0]),
            float(item[1]) if len(item) >= 3 else float(item[0]),
            str(item[-1]),
        )
        for item in words
    ]
    normalized_words = [unicodedata.normalize("NFKC", word) for _, _, word in expanded]
    arabic_chars = sum(bool(_ARABIC.match(char)) for word in normalized_words for char in word)
    letters = sum(char.isalpha() for word in normalized_words for char in word)
    rtl = letters > 0 and arabic_chars / letters >= 0.5
    ordered = sorted(
        [item for item in expanded if item[2].strip()],
        key=lambda item: item[0],
        reverse=rtl,
    )
    tokens = [normalize_for_display(item[2]) for item in ordered]
    fragment_ratio = (
        sum(len(strip_diacritics(token)) <= 1 for token in tokens) / len(tokens) if tokens else 0.0
    )
    # Healthy word extraction already contains correct word boundaries. The
    # geometric path is reserved for PDFs that expose mostly individual glyphs.
    if fragment_ratio < 0.45 or any(len(item) < 3 for item in words):
        return normalize_for_display(" ".join(tokens))

    widths = [max(right - left, 0.1) for left, right, _ in ordered]
    typical_width = sorted(widths)[len(widths) // 2]
    gap_threshold = max(1.25, typical_width * 0.45)
    output = ""
    previous: tuple[float, float, str] | None = None
    for item, token in zip(ordered, tokens, strict=True):
        if previous is not None:
            gap = previous[0] - item[1] if rtl else item[0] - previous[1]
            if gap > gap_threshold and not _DIACRITICS.fullmatch(token[:1]):
                output += " "
        output += token
        previous = item
    return normalize_for_display(output)


def assess_text_quality(
    raw_text: str, display_text: str
) -> tuple[dict[str, float], tuple[str, ...]]:
    """Return observable extraction signals and warnings, not a claimed accuracy score."""
    raw_length = max(len(raw_text), 1)
    tokens = display_text.split()
    signals = {
        "presentation_form_ratio": len(_PRESENTATION_FORMS.findall(raw_text)) / raw_length,
        "replacement_character_ratio": raw_text.count("\ufffd") / raw_length,
        "long_token_ratio": (
            sum(len(token) >= 24 for token in tokens) / len(tokens) if tokens else 0.0
        ),
        "whitespace_ratio": sum(char.isspace() for char in display_text)
        / max(len(display_text), 1),
        "single_character_token_ratio": (
            sum(len(strip_diacritics(token)) <= 1 for token in tokens) / len(tokens)
            if tokens
            else 0.0
        ),
    }
    warnings: list[str] = []
    if signals["replacement_character_ratio"] > 0.001:
        warnings.append("يحتوي النص المستخرج على محارف تالفة أو غير قابلة للقراءة.")
    if signals["long_token_ratio"] > 0.04 or (tokens and signals["whitespace_ratio"] < 0.04):
        warnings.append("قد تحتوي الصفحة على كلمات متصلة؛ أُعيد بناء المسافات من إحداثيات PDF.")
    return signals, tuple(warnings)


def detect_language(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return "unknown"
    arabic = sum(1 for char in letters if _ARABIC.match(char))
    ratio = arabic / len(letters)
    if ratio >= 0.6:
        return "ar"
    if ratio > 0.1:
        return "mixed"
    words = re.findall(r"[a-z]+", text.casefold())
    if words and sum(word in _ENGLISH_FUNCTION_WORDS for word in words) / len(words) >= 0.08:
        return "en"
    return "other"


# Very frequent English function words: a document whose words are >= 8 % of these
# is English. Other Latin-script languages fall back to "other".
_ENGLISH_FUNCTION_WORDS = frozenset(
    "the of and to a in is it that for on with as was are be by this at from or an "
    "not have has can which you we they their its".split()
)
