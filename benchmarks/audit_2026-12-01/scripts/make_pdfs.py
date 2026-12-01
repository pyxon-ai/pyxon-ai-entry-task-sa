# ruff: noqa: E501, B007 - one-off audit harness (see benchmarks/audit_2026-12-01/README.md)
"""Collect PDFs for the audit into <out>: regression PDFs (bytes from the live SQL, read-only),
an unseen Arabic PDF, synthetic image-only / mixed / corrupted / empty / invalid files."""

import shutil
import sqlite3
import sys
from pathlib import Path

import fitz

out = Path(sys.argv[1])
docs = Path(sys.argv[2])
unseen = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

db = sqlite3.connect("file:data/pyxon.db?mode=ro", uri=True)
alias = {}
for name, blob in db.execute(
    "SELECT name, source_content FROM documents WHERE media_type='application/pdf'"
):
    if not blob:
        continue
    key = {
        "الْمَلِكُ_النَّجَّارُ.pdf": "reg_king.pdf",
        "الْأَرْنَبُ_الذَكِيُّ.pdf": "reg_rabbit.pdf",
        "غِزْلَانُ_الْغَابَةِ.pdf": "reg_gazelles.pdf",
        "مَسْلَاةٌ_فِي_الْإِصْطَبْلِ.pdf": "reg_stable.pdf",
        "fall25-cme295-lecture7.pdf": "en_lecture7.pdf",
    }.get(name, "other_" + str(len(alias)) + ".pdf")
    alias[key] = name
    (out / key).write_bytes(blob)
db.close()
print("from sql:", alias)
if unseen.exists():
    shutil.copy(unseen, out / "unseen_ar_ethics.pdf")

# Image-only PDF: rasterise the generated vocalized Arabic PDF (no text layer at all).
source = fitz.open(docs / "ar_vocalized.pdf")
image_only = fitz.open()
mixed = fitz.open()
for index, page in enumerate(source):
    pix = page.get_pixmap(dpi=150)
    for target, rasterise in ((image_only, True), (mixed, index == 1)):
        if rasterise:
            new = target.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, pixmap=pix)
        else:
            target.insert_pdf(source, from_page=index, to_page=index)
image_only.save(out / "scan_image_only_ar.pdf")
mixed.save(out / "scan_mixed_native_image_ar.pdf")

good = (docs / "en_technical.pdf").read_bytes()
(out / "bad_truncated.pdf").write_bytes(good[: len(good) // 3])
(out / "bad_random.pdf").write_bytes(b"%PDF-1.7\n" + bytes(range(256)) * 20)
(out / "bad_empty.txt").write_bytes(b"")
(out / "bad_whitespace.txt").write_bytes(b"   \n\n  ")
(out / "bad_random.doc").write_bytes(bytes(range(256)) * 40)
(out / "bad_random.docx").write_bytes(b"PK\x03\x04" + bytes(200))
(out / "bad_extension.xyz").write_bytes(b"hello")
(out / "bad_cp1256.txt").write_bytes("نص عربي بترميز ويندوز 1256 لاختبار الترميز".encode("cp1256"))
(out / "bad_utf16.txt").write_bytes("نص عربي بترميز UTF-16 مع علامة ترتيب البايت".encode("utf-16"))
print(sorted(p.name for p in out.iterdir()))
