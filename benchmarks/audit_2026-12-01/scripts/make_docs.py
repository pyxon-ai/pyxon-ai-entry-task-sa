# ruff: noqa: E501, B007 - one-off audit harness (see benchmarks/audit_2026-12-01/README.md)
"""Generate audit test documents (original text written for this audit; no third-party content).

Writes DOCX (python-docx) + TXT. DOC and PDF copies are produced afterwards by Microsoft Word
(convert_with_word.ps1) so that .doc files are genuine Word 97-2003 binaries, not renamed DOCX.
"""

import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

DOCS = {
    # Fully vocalized Arabic, chapters, table, Arabic punctuation, Arabic-Indic digits, 2 pages.
    "ar_vocalized": {
        "rtl": True,
        "parts": [
            ("h1", "الْفَصْلُ الْأَوَّلُ: رِحْلَةُ النَّهْرِ"),
            (
                "p",
                "خَرَجَ سَلِيمٌ فِي الصَّبَاحِ الْبَاكِرِ إِلَى ضِفَّةِ النَّهْرِ، وَكَانَ يَحْمِلُ سَلَّةً مِنَ الْخُبْزِ وَالتَّمْرِ. قَالَ لِأَخِيهِ: «سَنَصِلُ إِلَى الْجِسْرِ قَبْلَ الظُّهْرِ؛ فَلَا تَتَأَخَّرْ!»",
            ),
            (
                "p",
                "وَعِنْدَمَا بَلَغَا الْجِسْرَ وَجَدَا شَيْخًا يَبِيعُ الْعَسَلَ، فَاشْتَرَيَا مِنْهُ ٣ جِرَارٍ بِـ ٤٥ دِرْهَمًا. أَلَيْسَ هَذَا ثَمَنًا مُنَاسِبًا؟",
            ),
            ("h1", "الْفَصْلُ الثَّانِي: سُوقُ الْمَدِينَةِ"),
            (
                "p",
                "دَخَلَ الْأَخَوَانِ سُوقَ الْمَدِينَةِ الْكَبِيرَ، فَرَأَيَا تُجَّارًا مِنْ بِلَادٍ بَعِيدَةٍ. اشْتَرَى سَلِيمٌ كِتَابًا عَنِ النُّجُومِ، وَاشْتَرَى أَخُوهُ قَلَمًا مِنَ النُّحَاسِ.",
            ),
            (
                "table",
                [["السِّلْعَةُ", "الثَّمَنُ"], ["كِتَابُ النُّجُومِ", "١٢٠ دِرْهَمًا"], ["قَلَمُ النُّحَاسِ", "٣٠ دِرْهَمًا"]],
            ),
            ("pagebreak", None),
            ("h1", "الْفَصْلُ الثَّالِثُ: الْعَوْدَةُ إِلَى الْبَيْتِ"),
            (
                "p",
                "عَادَ الْأَخَوَانِ عِنْدَ الْغُرُوبِ، وَحَكَيَا لِأُمِّهِمَا مَا رَأَيَاهُ فِي السُّوقِ. فَرِحَتِ الْأُمُّ بِالْكِتَابِ، وَقَالَتْ: «الْعِلْمُ نُورٌ يُضِيءُ الطَّرِيقَ».",
            ),
        ],
    },
    # Arabic without diacritics.
    "ar_plain": {
        "rtl": True,
        "parts": [
            ("h1", "تقرير مختصر عن محطة تحلية المياه"),
            (
                "p",
                "تعمل محطة تحلية المياه في المدينة الساحلية بطاقة يومية تبلغ ٥٠ ألف متر مكعب. وتعتمد المحطة على تقنية التناضح العكسي لفصل الأملاح عن مياه البحر.",
            ),
            ("h2", "استهلاك الطاقة"),
            (
                "p",
                "تستهلك المحطة نحو ٣٫٥ كيلوواط ساعة لكل متر مكعب من المياه المحلاة، وتخطط الإدارة لخفض هذا الرقم باستخدام مضخات استرجاع الطاقة.",
            ),
            ("h2", "الصيانة"),
            (
                "p",
                "تُغسل الأغشية كيميائيا كل ستة أشهر، وتُستبدل كل خمس سنوات تقريبا للمحافظة على كفاءة الترشيح.",
            ),
        ],
    },
    # English technical documentation with sections and a table.
    "en_technical": {
        "rtl": False,
        "parts": [
            ("h1", "Orchid Message Queue - Operator Guide"),
            ("h2", "1. Installation"),
            (
                "p",
                "Orchid ships as a single static binary. Copy the binary to /usr/local/bin and create the data directory /var/lib/orchid owned by the orchid service user.",
            ),
            ("h2", "2. Configuration"),
            (
                "p",
                "The broker reads orchid.toml at start-up. The retention_hours setting controls how long acknowledged messages are kept; the default is 72 hours.",
            ),
            (
                "table",
                [
                    ["Setting", "Default", "Meaning"],
                    ["retention_hours", "72", "Hours acknowledged messages are kept"],
                    ["max_partitions", "64", "Upper bound on partitions per topic"],
                ],
            ),
            ("h2", "3. Troubleshooting"),
            (
                "p",
                "If consumers stall, check the lag metric orchid_consumer_lag. A lag above 10,000 messages usually means a consumer crashed without releasing its lease.",
            ),
        ],
    },
    # Mixed Arabic-English content.
    "mixed_ar_en": {
        "rtl": True,
        "parts": [
            ("h1", "دليل استخدام واجهة Orchid API"),
            (
                "p",
                "تتيح واجهة Orchid API إرسال الرسائل عبر بروتوكول HTTPS. يجب إرفاق رمز التوثيق في الترويسة Authorization لكل طلب.",
            ),
            ("h2", "حدود الاستخدام Rate limits"),
            (
                "p",
                "الحد الأقصى هو 500 طلب في الدقيقة لكل مفتاح. عند تجاوز الحد تعيد الواجهة الرمز 429 Too Many Requests.",
            ),
            (
                "table",
                [
                    ["Endpoint", "الوصف"],
                    ["POST /messages", "إرسال رسالة جديدة"],
                    ["GET /topics", "عرض قائمة المواضيع"],
                ],
            ),
        ],
    },
    # Repetitive form: uniform field/value lines, no headings -> expected FIXED.
    "form_repetitive": {
        "rtl": False,
        "parts": [
            (
                "p",
                f"Applicant {i}: name Sample Person {i}; department Logistics; badge B-{1000 + i}; shift morning; status approved.",
            )
            for i in range(1, 41)
        ],
    },
    # Uniform structured report: equal-length paragraphs, one title -> expected FIXED.
    "report_uniform": {
        "rtl": False,
        "parts": [("h1", "Weekly Warehouse Report")]
        + [
            (
                "p",
                f"Week {w}: the warehouse shipped {1200 + w * 7} parcels, received {900 + w * 5} parcels and recorded {w % 4} damaged items. Average dispatch time was {30 + w % 6} minutes and staff attendance was {95 - w % 3} percent.",
            )
            for w in range(1, 25)
        ],
    },
    # Scientific article with standard sections -> expected DYNAMIC.
    "en_scientific": {
        "rtl": False,
        "parts": [
            ("h1", "Effect of Leaf Litter on Soil Moisture in Dryland Plots"),
            ("h2", "Abstract"),
            (
                "p",
                "We measured volumetric soil moisture in twelve dryland plots with and without leaf-litter cover over one season. Covered plots retained 18 percent more moisture after rainfall events.",
            ),
            ("h2", "Introduction"),
            (
                "p",
                "Surface cover reduces evaporation, but its effect in sandy dryland soils is less documented. This study quantifies the effect at plot scale and discusses its implications for low-cost water conservation in smallholder farms where irrigation is unavailable and rainfall is irregular across the season.",
            ),
            ("h2", "Methods"),
            (
                "p",
                "Six plots received a 5 cm litter layer; six were left bare. Capacitance probes logged moisture at 10 cm depth every hour.",
            ),
            ("h2", "Results"),
            (
                "p",
                "Mean moisture was 14.2 percent in covered plots and 12.0 percent in bare plots (p < 0.01).",
            ),
            ("h2", "Conclusion"),
            (
                "p",
                "Leaf litter is an effective, low-cost moisture conservation measure in sandy dryland soils.",
            ),
        ],
    },
}


def build(name: str, spec: dict) -> None:
    doc = Document()
    lines: list[str] = []
    for kind, value in spec["parts"]:
        if kind in ("h1", "h2"):
            paragraph = doc.add_heading(value, level=1 if kind == "h1" else 2)
            lines.append(value)
        elif kind == "p":
            paragraph = doc.add_paragraph(value)
            lines.append(value)
        elif kind == "table":
            table = doc.add_table(rows=len(value), cols=len(value[0]))
            table.style = "Table Grid"
            for r, row in enumerate(value):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = cell
            lines.append("\n".join(" | ".join(row) for row in value))
            continue
        elif kind == "pagebreak":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            continue
        if spec["rtl"]:
            paragraph.paragraph_format.alignment = 2  # right
    doc.save(OUT / f"{name}.docx")
    (OUT / f"{name}.txt").write_text("\n\n".join(lines), encoding="utf-8")


for name, spec in DOCS.items():
    build(name, spec)
print("written:", sorted(p.name for p in OUT.iterdir()))
