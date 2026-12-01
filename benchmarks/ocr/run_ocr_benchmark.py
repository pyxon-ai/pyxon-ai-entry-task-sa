"""Run extraction engines on ground-truth pages and score them with pyxon_parser.ocr_eval.

Resumable: every (engine, page) prediction is appended to a JSONL file and
skipped on the next run. Only engines that actually executed are reported;
an engine that fails is recorded with its error, never with a score.

Example:
    python benchmarks/ocr/run_ocr_benchmark.py --pdf-dir path/to/pdfs \
        --engines legacy-pipeline,native-glyph-layout,pymupdf-raw,pypdf,pdfplumber,nuqta-0.8b@200 \
        --pages gazelles_15,king_15
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pyxon_parser.ocr_eval import evaluate_transcription  # noqa: E402

GT_DIR = Path(__file__).with_name("ground_truth")


def _page_spec(name: str) -> tuple[str, int]:
    book, page = name.rsplit("_", 1)
    return book, int(page)


def run_native(engine: str, pdf: Path, page: int) -> str:
    if engine == "pymupdf-raw":
        import pymupdf

        with pymupdf.open(pdf) as document:
            return document[page - 1].get_text("text")
    if engine == "pypdf":
        from pypdf import PdfReader

        return PdfReader(pdf).pages[page - 1].extract_text() or ""
    if engine == "pdfplumber":
        import pdfplumber

        with pdfplumber.open(pdf) as document:
            return document.pages[page - 1].extract_text() or ""
    if engine == "native-glyph-layout":
        from pyxon_parser.parsers import DocumentParser

        pages, _ = DocumentParser.native_pdf_pages(pdf.read_bytes())
        return pages[page - 1].text
    if engine == "legacy-pipeline":
        return _legacy_page(pdf, page)
    raise ValueError(engine)


_LEGACY_CACHE: dict[str, dict[str, str]] = {}
_LEGACY_SCRIPT = """
import json, sys
sys.path.insert(0, sys.argv[1])
from pyxon_parser.parsers import DocumentParser
document = DocumentParser().parse("book.pdf", open(sys.argv[2], "rb").read())
pages = {}
for block in document.blocks:
    pages.setdefault(block.page, []).append(block.text)
print(json.dumps({str(k): chr(10).join(v) for k, v in pages.items()}, ensure_ascii=False))
"""


def _legacy_page(pdf: Path, page: int) -> str:
    """Display text produced by the original (pre-fix) parser for one page.

    The original package runs in a subprocess from LEGACY_SRC so the two
    versions of ``pyxon_parser`` never share an interpreter.
    """
    import os
    import subprocess

    key = str(pdf)
    if key not in _LEGACY_CACHE:
        legacy = os.environ.get("LEGACY_SRC")
        if not legacy:
            raise RuntimeError("set LEGACY_SRC to the original src/ directory")
        env = {**os.environ, "OCR_PROVIDER": "native", "PYTHONIOENCODING": "utf-8"}
        output = subprocess.run(
            [sys.executable, "-c", _LEGACY_SCRIPT, legacy, str(pdf)],
            capture_output=True,
            check=True,
            env=env,
            timeout=600,
        ).stdout.decode("utf-8")
        _LEGACY_CACHE[key] = json.loads(output.strip().splitlines()[-1])
    return _LEGACY_CACHE[key].get(str(page), "")


class NuqtaRunner:
    def __init__(self, model: str) -> None:
        from pyxon_parser.extraction import NuqtaOCRExtractor

        self.extractor = NuqtaOCRExtractor(model=model)

    def run(self, pdf: Path, page: int, dpi: int) -> tuple[str, dict]:
        from pyxon_parser.extraction import render_pdf_page

        image = render_pdf_page(pdf.read_bytes(), page, dpi)
        candidate = self.extractor.extract(image, page_number=page, dpi=dpi)
        return candidate.text, {**candidate.metadata, "elapsed_model_ms": candidate.elapsed_ms}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, default=GT_DIR)
    parser.add_argument("--pages", default="all", help="comma list like gazelles_15 or 'all'")
    parser.add_argument("--engines", required=True)
    parser.add_argument(
        "--predictions", type=Path, default=Path(__file__).with_name("predictions.jsonl")
    )
    parser.add_argument("--report", type=Path, default=Path(__file__).with_name("results.json"))
    args = parser.parse_args()

    names = sorted(p.stem for p in args.gt_dir.glob("*.txt"))
    if args.pages != "all":
        names = [n for n in names if n in set(args.pages.split(","))]
    done: set[tuple[str, str]] = set()
    if args.predictions.exists():
        for line in args.predictions.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["engine"], row["page_id"]))

    runners: dict[str, NuqtaRunner] = {}
    with args.predictions.open("a", encoding="utf-8") as sink:
        for engine in args.engines.split(","):
            for name in names:
                if (engine, name) in done:
                    continue
                book, page = _page_spec(name)
                pdf = args.pdf_dir / f"{book}.pdf"
                row: dict = {"engine": engine, "page_id": name, "page": page}
                tracemalloc.start()
                started = time.perf_counter()
                try:
                    if engine.startswith("nuqta"):
                        model, _, dpi = engine.partition("@")
                        runner = runners.get(model) or runners.setdefault(model, NuqtaRunner(model))
                        started = time.perf_counter()
                        text, meta = runner.run(pdf, page, int(dpi or 200))
                        row["metadata"] = meta
                    else:
                        text = run_native(engine, pdf, page)
                    row["text"] = text
                except Exception as exc:  # recorded, never scored
                    row["error"] = f"{type(exc).__name__}: {exc}"
                row["elapsed_ms"] = (time.perf_counter() - started) * 1000
                row["python_peak_mb"] = tracemalloc.get_traced_memory()[1] / 2**20
                tracemalloc.stop()
                try:
                    import psutil

                    process = psutil.Process()
                    row["process_rss_mb"] = process.memory_info().rss / 2**20
                    peak = getattr(process.memory_info(), "peak_wset", None)  # Windows only
                    if peak:
                        row["process_peak_mb"] = peak / 2**20
                except ImportError:
                    pass
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                status = row.get("error", f"{row['elapsed_ms'] / 1000:.1f}s")
                print(f"{engine:28s} {name:14s} {status}", flush=True)

    rows = [json.loads(x) for x in args.predictions.read_text(encoding="utf-8").splitlines()]
    report: dict = {"pages": names, "engines": {}, "per_page": {}, "errors": []}
    for row in rows:
        if row["page_id"] not in names:
            continue
        if "error" in row:
            report["errors"].append({k: row[k] for k in ("engine", "page_id", "error")})
            continue
        reference = (args.gt_dir / f"{row['page_id']}.txt").read_text(encoding="utf-8")
        metrics = evaluate_transcription(reference, row["text"])
        metrics["elapsed_ms"] = row["elapsed_ms"]
        metrics["process_peak_mb"] = row.get("process_peak_mb", row.get("process_rss_mb", 0.0))
        report["per_page"].setdefault(row["engine"], {})[row["page_id"]] = metrics
    for engine, pages in report["per_page"].items():
        keys = next(iter(pages.values())).keys()
        report["engines"][engine] = {
            "pages_scored": len(pages),
            **{key: statistics.fmean(m[key] for m in pages.values()) for key in keys},
        }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    columns = (
        "cer_with_diacritics",
        "cer_without_diacritics",
        "wer_without_diacritics",
        "word_boundary_precision",
        "word_boundary_recall",
        "der",
        "elapsed_ms",
    )
    print(f"\n{'engine':30s}" + "".join(f"{c[:12]:>13s}" for c in columns))
    for engine, agg in sorted(report["engines"].items()):
        print(
            f"{engine:30s}"
            + "".join(f"{agg[c]:13.3f}" for c in columns)
            + f"  n={agg['pages_scored']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
