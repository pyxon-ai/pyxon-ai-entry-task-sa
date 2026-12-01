"""Regression tests for the P0 defects found in the 2026-12-01 compliance audit."""

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from docx import Document

from pyxon_parser import parsers
from pyxon_parser.models import GeneratedAnswer, RetrievalResult
from pyxon_parser.parsers import DocumentParser, _antiword_paragraphs
from pyxon_parser.pipeline import DocumentPipeline
from pyxon_parser.storage import SQLStore
from pyxon_parser.ui import evidence_quotes

AUDIT_DOCS = Path(__file__).resolve().parents[1] / "benchmarks/audit_2026-12-01/test_documents"


class FakeEmbedder:
    dimension = 3

    def documents(self, texts):
        return np.asarray([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    def query(self, text):
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


class FakeVectors:
    def __init__(self):
        self.ids = []

    def delete_document(self, document_id):
        pass

    def upsert(self, chunks, vectors):
        self.ids = [chunk.id for chunk in chunks]

    def search(self, vector, limit=10, document_id=None):
        return [(chunk_id, 1.0 - index * 0.1) for index, chunk_id in enumerate(self.ids[:limit])]


def _pipeline(tmp_path):
    return DocumentPipeline(
        embedder=FakeEmbedder(), sql=SQLStore(tmp_path / "p0.db"), vectors=FakeVectors()
    )


def _docx_bytes() -> bytes:
    document = Document()
    document.add_heading("الفصل الأول: رحلة النهر", level=1)
    document.add_paragraph("خَرَجَ سَلِيمٌ فِي الصَّبَاحِ إِلَى ضِفَّةِ النَّهْرِ وَاشْتَرَى كِتَابًا عَنِ النُّجُومِ.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "السلعة", "السعر"
    table.cell(1, 0).text, table.cell(1, 1).text = "كتاب النجوم", "45 درهمًا"
    document.add_heading("الفصل الثاني: العودة", level=1)
    document.add_paragraph("عَادَ سَلِيمٌ إِلَى الْبَيْتِ فَفَرِحَتِ الْأُمُّ بِالْكِتَابِ.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _cite_every_chunk(pipeline, document_id):
    """Cite each stored chunk of a document and return the validated answers."""
    results = []
    for row in pipeline.sql.document_chunks(document_id):
        found = [r for r in pipeline.search(row["text"][:40], limit=10) if r.chunk_id == row["id"]]
        assert found, "chunk must be retrievable"
        results.append(found[0])
    return [
        pipeline._validate_answer_citations(GeneratedAnswer("إجابة", (1,), "test"), [result])
        for result in results
    ]


def test_docx_citations_validate_against_parsed_text(tmp_path):
    pipeline = _pipeline(tmp_path)
    ingested = pipeline.ingest("story.docx", _docx_bytes())
    answers = _cite_every_chunk(pipeline, ingested.document_id)
    assert answers
    for answer in answers:
        assert answer.answerable, answer.diagnostics["citation_validation"]
        assert answer.citations == (1,)


def test_non_utf8_txt_citations_validate(tmp_path):
    pipeline = _pipeline(tmp_path)
    text = "تقرير المحطة\n\nتنتج المحطة ألف متر مكعب يوميًا من المياه المحلاة."
    ingested = pipeline.ingest("report.txt", text.encode("cp1256"))
    for answer in _cite_every_chunk(pipeline, ingested.document_id):
        assert answer.answerable


def test_docx_citation_with_text_not_in_source_is_still_rejected(tmp_path):
    pipeline = _pipeline(tmp_path)
    ingested = pipeline.ingest("story.docx", _docx_bytes())
    row = pipeline.sql.document_chunks(ingested.document_id)[0]
    real = next(r for r in pipeline.search(row["text"][:40], limit=10) if r.chunk_id == row["id"])
    forged = RetrievalResult(
        real.chunk_id, real.document_id, "نص مختلق لا يوجد في المستند", 1.0, metadata=real.metadata
    )
    answer = pipeline._validate_answer_citations(GeneratedAnswer("إجابة", (1,), "test"), [forged])
    assert not answer.answerable
    assert not answer.citations


def test_doc_parser_closes_temp_file_and_requests_utf8(monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        path = Path(command[-1])
        # The file must be closed and readable by another process when antiword runs.
        seen["content"] = path.read_bytes()
        with open(path, "rb"):
            pass
        seen["command"] = command
        output = "عنوان\n\nسطر أول\nملفوف\n\n|أ|ب|\n|ج|د|\n".encode()
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr=b"")

    monkeypatch.setattr(parsers.shutil, "which", lambda name: "antiword")
    monkeypatch.setattr(parsers.subprocess, "run", fake_run)
    blocks, media_type = DocumentParser._doc(b"\xd0\xcf\x11\xe0fake")
    assert seen["content"] == b"\xd0\xcf\x11\xe0fake"
    assert seen["command"][1:3] == ["-m", "UTF-8.txt"]
    assert [block.text for block in blocks] == ["عنوان", "سطر أول ملفوف", "|أ|ب|\n|ج|د|"]
    assert media_type == "application/msword"


def test_antiword_paragraphs_strip_alignment_padding():
    text = "        الفصل الأول\n\n  سطر   \n     تكملة\n\n\n\n"
    assert _antiword_paragraphs(text) == ["الفصل الأول", "سطر تكملة"]


@pytest.mark.skipif(
    shutil.which("antiword") is None or not (AUDIT_DOCS / "ar_vocalized.doc").exists(),
    reason="needs antiword and the audit .doc fixtures",
)
def test_real_word97_doc_keeps_arabic_and_harakat(tmp_path):
    content = (AUDIT_DOCS / "ar_vocalized.doc").read_bytes()
    parsed = DocumentParser().parse("ar_vocalized.doc", content)
    text = "\n".join(block.text for block in parsed.blocks)
    assert "سَلِيمٌ" in text
    assert "?" * 3 not in text
    pipeline = _pipeline(tmp_path)
    ingested = pipeline.ingest("ar_vocalized.doc", content)
    for answer in _cite_every_chunk(pipeline, ingested.document_id):
        assert answer.answerable


def test_evidence_quotes_accepts_dicts_and_strings():
    items = (
        {"chunk_id": "a", "quote": "العلم نور", "page": 1},
        {"chunk_id": "b", "quote": ""},
        "اقتباس قديم",
        None,
    )
    assert evidence_quotes(items) == ["العلم نور", "اقتباس قديم"]
    assert evidence_quotes(items, limit=1) == ["العلم نور"]
    assert evidence_quotes(()) == []


class _SchemaClient:
    def __init__(self, schema):
        self.schema, self.created = schema, []

    def get_collection(self, name):
        return type("Info", (), {"payload_schema": self.schema})()

    def create_payload_index(self, **kwargs):
        self.created.append(kwargs["field_name"])


@pytest.mark.parametrize(("schema", "expected"), [({}, ["document_id"]), ({"document_id": 1}, [])])
def test_remote_vector_store_indexes_document_id_once(schema, expected):
    """Qdrant Cloud rejects filters on unindexed payload fields (400 Index required)."""
    from pyxon_parser.storage import VectorStore

    store = VectorStore.__new__(VectorStore)
    store.client = _SchemaClient(schema)
    store.ensure_payload_indexes()
    assert store.client.created == expected
