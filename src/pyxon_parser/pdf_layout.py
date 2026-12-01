"""Glyph-level PDF text reconstruction for Arabic (and mixed) pages.

Why this exists
---------------
Many born-digital Arabic PDFs (for example Aspose-produced books) write glyphs
in *visual* left-to-right order with no space glyphs: words are separated only
by horizontal gaps and every haraka is a zero-width glyph positioned inside its
base letter. A ligature glyph that represents several letters carries a
multi-code-point ToUnicode entry that is already in *logical* order (``ير``).

Generic text extraction reverses the visual stream code point by code point.
That reverses the inside of every multi-letter ligature (``ير`` -> ``ري``),
moves word-final harakat onto the following word, and loses word gaps that
are below its space heuristic. Unicode normalization cannot repair any of
these because the corruption is in ordering and segmentation.

This module rebuilds logical text from geometry instead:

1. Each glyph *cluster* (a glyph plus its ToUnicode continuation code points)
   is kept intact; clusters, not code points, are reordered.
2. Each mark is attached to the base cluster whose horizontal extent contains
   it (ties broken by content-stream adjacency); inside a multi-letter
   ligature the mark goes to the component under it.
3. Word boundaries come from gaps between neighbouring base clusters relative
   to the font size, plus any explicit space glyphs.
4. Left-to-right runs (digits, Latin) inside right-to-left lines keep their
   left-to-right order.

No dictionary, book-specific string, or regex rewrite is involved.
"""

from __future__ import annotations

import statistics
import unicodedata
from dataclasses import dataclass, field

from .arabic import _compat_char, canonicalize_arabic

_MARK_CATEGORIES = {"Mn", "Me"}
_LTR_CLASSES = {"L", "EN", "AN"}
_LTR_JOINERS = {"ES", "ET", "CS"}
_MIRROR = {"(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{", "«": "»", "»": "«"}
# Gap between neighbouring base glyphs, as a fraction of the font size, that
# separates words. Inner-word gaps in joined Arabic script are ~0.
WORD_GAP_RATIO = 0.12


@dataclass
class Cluster:
    text: str
    x0: float
    x1: float
    baseline: float
    top: float
    bottom: float
    size: float
    bold: bool
    font: str
    seq: int
    is_mark: bool
    is_space: bool
    marks: list[list[str]] = field(default_factory=list)


@dataclass
class Line:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    bold_ratio: float
    rtl: bool
    fonts: tuple[str, ...]
    bold_prefix: int = 0


@dataclass
class LayoutBlock:
    text: str
    lines: list[Line]
    bbox: tuple[float, float, float, float]
    size: float
    bold_ratio: float
    centered: bool
    starts_with_bold: bool
    bold_prefix: int = 0


def _is_mark_text(text: str) -> bool:
    return bool(text) and all(unicodedata.category(char) in _MARK_CATEGORIES for char in text)


# Glyph ids 0-3 are the .notdef / .null / CR / space slots of TrueType fonts.
# Producers use them as invisible positioning glyphs (they appear in pairs that
# advance the pen and move it back); they carry no ToUnicode entry, so MuPDF
# reports U+FFFD. They paint nothing and are dropped and counted.
_INVISIBLE_GLYPH_IDS = range(0, 4)


def page_clusters(page, stats: dict | None = None) -> list[Cluster]:
    clusters: list[Cluster] = []
    seq = 0
    dropped = 0
    for span in page.get_texttrace():
        if span.get("type") == 2:  # clipping text never paints anything
            continue
        size = float(span["size"])
        font = str(span["font"])
        bold = "bold" in font.casefold() or bool(int(span.get("flags", 0)) & 16)
        ascender = float(span.get("ascender", 0.8))
        descender = float(span.get("descender", -0.2))
        chars = span["chars"]
        index = 0
        while index < len(chars):
            code, glyph, origin, bbox = chars[index]
            text = chr(code)
            end = index + 1
            # Continuation code points of a ligature glyph carry glyph id -1.
            while end < len(chars) and chars[end][1] == -1 and glyph != -1:
                text += chr(chars[end][0])
                end += 1
            index = end
            if text == "�" and glyph in _INVISIBLE_GLYPH_IDS:
                dropped += 1
                continue
            normalized = unicodedata.normalize("NFKC", "".join(_compat_char(c) for c in text))
            baseline = float(origin[1])
            clusters.append(
                Cluster(
                    text=normalized,
                    x0=float(bbox[0]),
                    x1=float(bbox[2]),
                    baseline=baseline,
                    top=baseline - ascender * size,
                    bottom=baseline - descender * size,
                    size=size,
                    bold=bold,
                    font=font,
                    seq=seq,
                    is_mark=_is_mark_text(normalized),
                    is_space=normalized.isspace() or not normalized,
                )
            )
            seq += 1
    swapped = _repair_swapped_lam_alef(clusters)
    if stats is not None:
        stats["invisible_unmapped_glyphs_dropped"] = (
            stats.get("invisible_unmapped_glyphs_dropped", 0) + dropped
        )
        if swapped:
            stats["lam_alef_label_swaps_repaired"] = (
                stats.get("lam_alef_label_swaps_repaired", 0) + swapped
            )
    return clusters


_ALEF_SEATS = frozenset("اأإآ")


def _repair_swapped_lam_alef(clusters: list[Cluster]) -> int:
    """Undo a ToUnicode label swap seen in Word-generated vocalized Arabic PDFs.

    Word draws a vocalized lam-alef as one wide ligature glyph plus a zero-width
    mark glyph above it, but labels them the other way round: the mark glyph
    carries the alef (``أ``) and the ligature glyph carries ``ل`` + the mark
    (``لْ``). Geometry exposes the swap: a *zero-width* base letter cannot be
    drawn, and it sits inside the adjacent lam glyph. Swapping the labels back
    yields the ligature ``لأ`` and a mark over it, which the normal mark
    attachment then resolves. Returns the number of repaired pairs.
    """
    repaired = 0
    for index, alef in enumerate(clusters):
        if alef.is_mark or alef.text not in _ALEF_SEATS or alef.x1 - alef.x0 > 0.05:
            continue
        for neighbour_index in (index + 1, index - 1):
            if not 0 <= neighbour_index < len(clusters):
                continue
            lam = clusters[neighbour_index]
            marks = lam.text[1:]
            if (
                lam.text[:1] == "ل"
                and marks
                and _is_mark_text(marks)
                and lam.x0 - 0.5 <= alef.x0 <= lam.x1 + 0.5
                and abs(lam.baseline - alef.baseline) < lam.size  # marks sit above
            ):
                lam.text, alef.text = "ل" + alef.text, marks
                alef.is_mark = True
                repaired += 1
                break
    return repaired


def _group_lines(clusters: list[Cluster]) -> list[list[Cluster]]:
    """Group clusters into lines by the baselines of their *base* glyphs.

    Marks and spaces are placed afterwards. Some producers (e.g. Microsoft Word with bold
    Calibri headings) give each zero-width mark glyph, and the space next to it, its own
    origin raised up to a full line-gap above the letters. Grouping those by baseline
    would put them on a separate line without letters, and the marks would be lost.
    """
    ordered = sorted(
        (c for c in clusters if not c.is_mark and not c.is_space), key=lambda c: (c.baseline, c.seq)
    )
    lines: list[list[Cluster]] = []
    for cluster in ordered:
        if lines:
            current = lines[-1]
            reference = statistics.median(c.baseline for c in current)
            tolerance = 0.45 * max(c.size for c in current)
            if abs(cluster.baseline - reference) <= tolerance:
                current.append(cluster)
                continue
        lines.append([cluster])
    marks = [c for c in clusters if c.is_mark or c.is_space]
    if not lines:
        return [marks] if marks else []
    bands = []
    for line in lines:
        letters = line
        bands.append(
            (
                min(c.top for c in letters),
                max(c.bottom for c in letters),
                statistics.median(c.baseline for c in letters),
                min(c.x0 for c in letters),
                max(c.x1 for c in letters),
            )
        )
    for mark in marks:

        def distance(index: int, mark: Cluster = mark) -> tuple[float, float]:
            top, bottom, baseline, left, right = bands[index]
            vertical = 0.0 if top <= mark.baseline <= bottom else abs(mark.baseline - baseline)
            horizontal = 0.0 if left - mark.size <= mark.x0 <= right + mark.size else 1.0
            return (horizontal, vertical)

        lines[min(range(len(lines)), key=distance)].append(mark)
    return lines


def mark_stream_convention(
    pages: list[list[Cluster]], *, min_votes: int = 30, min_share: float = 0.65
) -> int | None:
    """Learn whether a producer writes each mark before (+1) or after (-1) its base.

    Pass every page of a document: producers are consistent, while a single
    page can be dominated by fonts whose mark origins sit inside the
    neighbouring glyph, which biases geometric votes. Votes come only from
    marks strictly inside exactly one base glyph of the same page. Returns
    None when the evidence is weak, so geometry decides.
    """
    votes = {1: 0, -1: 0}
    for clusters in pages:
        by_seq = {c.seq: c for c in clusters}
        rows: dict[int, list[Cluster]] = {}
        for base in clusters:
            if not base.is_mark and not base.is_space:
                rows.setdefault(int(base.baseline // 4), []).append(base)
        for mark in clusters:
            if not mark.is_mark:
                continue
            row = int(mark.baseline // 4)
            nearby = [b for r in (row - 1, row, row + 1) for b in rows.get(r, ())]
            inside = [
                b
                for b in nearby
                if b.x0 + 0.3 < mark.x0 < b.x1 - 0.3 and abs(b.baseline - mark.baseline) < b.size
            ]
            if len(inside) != 1:
                continue
            for step in (1, -1):
                if by_seq.get(mark.seq + step) is inside[0]:
                    votes[step] += 1
    total = votes[1] + votes[-1]
    if total < min_votes:
        return None
    best = max(votes, key=votes.get)
    return best if votes[best] / total >= min_share else None


def _stream_neighbour(
    mark: Cluster, convention: int, by_seq: dict, mark_seqs: set
) -> Cluster | None:
    """The first base glyph after (or before) a run of stacked marks in the stream."""
    seq = mark.seq + convention
    while seq in mark_seqs:
        seq += convention
    return by_seq.get(seq)


def _has_letter(cluster: Cluster) -> bool:
    return any(unicodedata.category(char).startswith("L") for char in cluster.text)


def _attach_marks(bases: list[Cluster], marks: list[Cluster], convention: int | None) -> None:
    by_seq = {base.seq: base for base in bases}
    mark_seqs = {mark.seq for mark in marks}
    # Harakat belong to letters. Punctuation, digits and brackets are never mark
    # carriers unless a line has no letters at all.
    carriers = [base for base in bases if _has_letter(base)] or bases
    for mark in marks:
        x = mark.x0
        reach = 0.6 * mark.size
        neighbour = _stream_neighbour(mark, convention, by_seq, mark_seqs) if convention else None
        if (
            neighbour is not None
            and neighbour.x0 - reach <= x <= neighbour.x1 + reach
            and (_has_letter(neighbour) or carriers is bases)
        ):
            target = neighbour
        else:
            tolerance = 0.25
            candidates = [b for b in carriers if b.x0 - tolerance <= x <= b.x1 + tolerance]
            if not candidates:
                candidates = [min(carriers, key=lambda b: min(abs(b.x0 - x), abs(b.x1 - x)))]
            target = min(candidates, key=lambda b: abs((b.x0 + b.x1) / 2 - x))
        letters = len(target.text)
        if not target.marks:
            target.marks = [[] for _ in range(letters)]
        width = max(target.x1 - target.x0, 1e-6)
        # Right-to-left: the first logical letter of a ligature is on the right.
        component = min(max(int((target.x1 - x) / width * letters), 0), letters - 1)
        target.marks[component].append(mark.text)
    for base in bases:
        if base.marks and len(base.text) == 2 and base.text[0] == "ل":
            _constrain_lam_ligature(base)


# Short vowels, sukun and shadda (not tanween fath, which may sit on a final alef).
_VOWEL_SIGNS = set("ٌٍَُِ")
_LAM_ONLY = set("ّْ")  # shadda, sukun


_SHORT_VOWEL_SIGNS = frozenset("َُِ")


def _constrain_lam_ligature(base: Cluster) -> None:
    """Resolve marks inside a lam-alef / lam-alef-maksura glyph orthographically.

    The text layer only says a mark lies over the ligature glyph; which letter
    owns it is decided by Arabic orthography, not position:
    * plain alef / alef maksura never carry short vowels, sukun or shadda;
    * sukun and shadda over lam + hamza-alef belong to the lam;
    * one letter carries at most one vowel. When the hamza seat holds two,
      kasra cannot sit on hamza-above (it would be written إ) and fatha cannot
      sit under إ, so that vowel is the lam's; otherwise a fatha/kasra moves
      to the lam and a damma stays on the hamza.
    """
    lam, second = base.marks
    alef = base.text[1]
    if alef in {"ا", "ى", "ٱ"}:
        keep = [m for m in second if m == "ً"]
        lam.extend(m for m in second if m != "ً")
        base.marks[1] = keep
    elif alef in {"أ", "إ"}:
        moved = [m for m in second if m in _LAM_ONLY]
        base.marks[1] = [m for m in second if m not in _LAM_ONLY]
        lam.extend(moved)
        # A lam carrying sukun cannot also carry a vowel: hand it to the hamza seat.
        if "ْ" in lam and not any(m in _VOWEL_SIGNS for m in base.marks[1]):
            vowels = [m for m in lam if m in _VOWEL_SIGNS]
            if vowels:
                lam.remove(vowels[0])
                base.marks[1].append(vowels[0])
        seat = base.marks[1]
        seat_vowels = [m for m in seat if m in _SHORT_VOWEL_SIGNS]
        if len(seat_vowels) > 1 and not any(m in _VOWEL_SIGNS for m in lam):
            impossible = "ِ" if alef == "أ" else "َ"
            if impossible in seat_vowels:
                move = impossible
            else:
                move = next((m for m in seat_vowels if m != "ُ"), seat_vowels[0])
            seat.remove(move)
            lam.append(move)


def _cluster_text(cluster: Cluster) -> str:
    if not cluster.marks:
        return cluster.text
    return "".join(letter + "".join(cluster.marks[i]) for i, letter in enumerate(cluster.text))


def _bidi(text: str) -> str:
    return unicodedata.bidirectional(text[0]) if text else "ON"


def _line_text(clusters: list[Cluster], convention: int | None) -> tuple[str, bool, int]:
    bases = [c for c in clusters if not c.is_mark and not c.is_space]
    marks = [c for c in clusters if c.is_mark]
    spaces = [c for c in clusters if c.is_space]
    if not bases:
        return "", False, 0
    _attach_marks(bases, marks, convention)
    strong = [_bidi(b.text) for b in bases]
    rtl = sum(s in {"R", "AL"} for s in strong) >= sum(s == "L" for s in strong)
    visual = sorted(bases, key=lambda b: (b.x0, b.seq))  # left to right on the page
    tokens: list[str] = []
    bold: list[bool] = []
    for previous, current in zip([None, *visual], visual, strict=False):
        if previous is not None:
            gap = current.x0 - previous.x1
            explicit = any(previous.x1 - 0.5 <= s.x0 <= current.x0 + 0.5 for s in spaces)
            if explicit or gap > WORD_GAP_RATIO * max(previous.size, current.size):
                tokens.append(" ")
                bold.append(previous.bold and current.bold)
        tokens.append(_cluster_text(current))
        bold.append(current.bold)
    order = visual_to_logical([_bidi(t) for t in tokens], rtl)
    logical = [tokens[i] for i in order]
    logical_bold = [bold[i] for i in order]
    prefix = 0
    while prefix < len(logical) and logical_bold[prefix]:
        prefix += 1
    text = canonicalize_arabic("".join(logical))
    bold_prefix = len(canonicalize_arabic("".join(logical[:prefix])))
    return text, rtl, bold_prefix


def visual_to_logical(classes: list[str], rtl: bool) -> list[int]:
    """Indices of visually ordered tokens in logical order (simplified UBA, levels <= 2).

    Strong R/AL take level 1. In an RTL paragraph, L and numbers take level 2;
    in an LTR paragraph, numbers stay at 0 unless Arabic-Indic. Neutrals take
    the level of equal-direction neighbours, else the paragraph level. Runs are
    reversed from the highest level down (rule L2), which maps a visual
    sequence back to logical order for these two-level lines.
    """
    base = 1 if rtl else 0
    strong: list[int | None] = []
    for cls in classes:
        if cls in {"R", "AL"}:
            strong.append(1)
        elif cls == "L":
            strong.append(2 if rtl else 0)
        elif cls in {"EN", "AN"}:
            strong.append(2 if rtl or cls == "AN" else 0)
        else:
            strong.append(None)
    levels: list[int] = []
    for index, level in enumerate(strong):
        if level is not None:
            levels.append(level)
            continue
        left = next((strong[i] for i in range(index - 1, -1, -1) if strong[i] is not None), base)
        right = next(
            (strong[i] for i in range(index + 1, len(strong)) if strong[i] is not None), base
        )
        # Separators inside a number (e.g. 2017/1/26) belong to the number run.
        if classes[index] in _LTR_JOINERS and left == right == 2:
            levels.append(2)
        elif left == right:
            levels.append(left)
        else:
            levels.append(base)
    order = list(range(len(classes)))
    for level in range(max(levels, default=0), 0, -1):
        index = 0
        while index < len(order):
            if levels[order[index]] >= level:
                end = index
                while end < len(order) and levels[order[end]] >= level:
                    end += 1
                order[index:end] = reversed(order[index:end])
                index = end
            else:
                index += 1
    return order


_OPENERS = {"(": ")", "[": "]", "{": "}", "«": "»"}


def brackets_shape_encoded(lines: list[Line]) -> bool:
    """True when RTL lines show closing brackets before their opening partner.

    Some producers map bracket glyphs by drawn shape instead of logical
    meaning; after logical reordering every pair then reads ")...(" .
    """
    shape, logical = 0, 0
    for line in lines:
        if not line.rtl:
            continue
        for opener, closer in _OPENERS.items():
            first_open, first_close = line.text.find(opener), line.text.find(closer)
            if first_open < 0 or first_close < 0:
                continue
            if first_close < first_open:
                shape += 1
            else:
                logical += 1
    return shape >= 3 and shape > 2 * logical


def mirror_brackets(text: str) -> str:
    return "".join(_MIRROR.get(char, char) for char in text)


def page_lines(
    page, *, clusters: list[Cluster] | None = None, convention: int | None = None
) -> list[Line]:
    clusters = page_clusters(page) if clusters is None else clusters
    if convention is None:
        convention = mark_stream_convention([clusters], min_votes=10, min_share=0.8)
    lines: list[Line] = []
    for group in _group_lines(clusters):
        text, rtl, bold_prefix = _line_text(group, convention)
        if not text:
            continue
        visible = [c for c in group if not c.is_space and not c.is_mark]
        lines.append(
            Line(
                text=text,
                x0=min(c.x0 for c in visible),
                y0=min(c.top for c in visible),
                x1=max(c.x1 for c in visible),
                y1=max(c.bottom for c in visible),
                size=statistics.median(c.size for c in visible),
                bold_ratio=sum(c.bold for c in visible) / len(visible),
                rtl=rtl,
                fonts=tuple(dict.fromkeys(c.font for c in visible)),
                bold_prefix=bold_prefix,
            )
        )
    return lines


def document_lines(document) -> tuple[list[list[Line]], dict]:
    """Lines for every page plus document-level decisions recorded for provenance."""
    clusters = [page_clusters(page) for page in document]
    convention = mark_stream_convention(clusters)
    pages = [
        page_lines(page, clusters=page_clusters_, convention=convention)
        for page, page_clusters_ in zip(document, clusters, strict=True)
    ]
    mirrored = brackets_shape_encoded([line for lines in pages for line in lines])
    if mirrored:
        for lines in pages:
            for line in lines:
                if line.rtl:
                    line.text = mirror_brackets(line.text)
    return pages, {"bracket_glyphs_shape_encoded": mirrored, "mark_stream_convention": convention}


def group_blocks(lines: list[Line], page_width: float) -> list[LayoutBlock]:
    """Group lines into paragraphs using font, spacing, and first-line indentation."""
    if not lines:
        return []
    body_size = statistics.median(line.size for line in lines)
    right_edge = max(line.x1 for line in lines)
    left_edge = min(line.x0 for line in lines)
    blocks: list[list[Line]] = []
    for line in lines:
        if blocks:
            previous = blocks[-1][-1]
            height = max(previous.y1 - previous.y0, 1.0)
            gap = line.y0 - previous.y1
            same_style = abs(line.size - previous.size) <= 0.6 and (
                (line.bold_ratio > 0.8) == (previous.bold_ratio > 0.8) or line.bold_ratio < 0.8
            )
            indent = 0.9 * body_size
            starts_paragraph = (line.rtl and right_edge - line.x1 > indent) or (
                not line.rtl and line.x0 - left_edge > indent
            )
            previous_short = (previous.rtl and previous.x0 - left_edge > 2 * body_size) or (
                not previous.rtl and right_edge - previous.x1 > 2 * body_size
            )
            if (
                same_style
                and gap <= 0.9 * height
                and not starts_paragraph
                and not (previous_short and line.size == previous.size and gap > 0.5 * height)
            ):
                blocks[-1].append(line)
                continue
        blocks.append([line])
    result: list[LayoutBlock] = []
    center = page_width / 2
    for group in blocks:
        x0 = min(line.x0 for line in group)
        x1 = max(line.x1 for line in group)
        width = x1 - x0
        sizes = [line.size for line in group]
        first = group[0]
        result.append(
            LayoutBlock(
                text=" ".join(line.text for line in group),
                lines=group,
                bbox=(x0, min(line.y0 for line in group), x1, max(line.y1 for line in group)),
                size=statistics.median(sizes),
                bold_ratio=statistics.fmean(line.bold_ratio for line in group),
                centered=abs((x0 + x1) / 2 - center) < 0.06 * page_width
                and width < 0.75 * (right_edge - left_edge),
                starts_with_bold=first.bold_prefix >= 2 and first.bold_ratio < 0.95,
                bold_prefix=first.bold_prefix,
            )
        )
    return result
