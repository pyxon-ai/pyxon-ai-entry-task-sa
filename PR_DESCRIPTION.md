## Summary

Arabic-aware document ingestion and hybrid retrieval pipeline for RAG systems.

## Contact Information

📧 Email: **REPLACE BEFORE SUBMISSION**

## Demo Link

🔗 **REPLACE AFTER DEPLOYMENT**

## Features Implemented

- [x] Document parsing (PDF, DOC, DOCX, TXT)
- [x] Content analysis and explainable chunking strategy selection
- [x] Fixed and dynamic chunking
- [x] Qdrant vector database integration
- [x] SQLite relational database and FTS5 integration
- [x] Arabic language and diacritics support
- [x] Benchmark suite
- [x] RAG-ready retrieval API

## Architecture and Trade-offs

See `README.md`. The MVP uses local multilingual embeddings, Qdrant, SQLite/FTS5, and RRF hybrid fusion. This prioritizes a reproducible, keyless demo while retaining remote Qdrant and future PostgreSQL migration paths.

## Benchmark Results

Local bundled-corpus run (4 bilingual queries, `K=5`):

- Precision@5: **0.200**
- Recall@5: **1.000**
- MRR: **0.750**
- nDCG@5: **0.815**
- Mean retrieval latency: **105.31 ms**
- Chunk-boundary score: **1.000**

Full per-query results and memory measurement: `benchmarks/results.json`.

## How to Run

```bash
pip install -e ".[dev]"
streamlit run app.py
```

## Questions & Assumptions

- Arabic source text preserves exact diacritics; normalization applies only to a search copy.
- The hosted demo targets machine-readable PDFs; scanned PDF OCR is a documented extension.
- Question: should OCR be considered mandatory for “PDF support”?
- Question: must legacy DOC be exercised in the hosted demo, or is Docker-backed support sufficient?

## Future Improvements

- OCR for scanned Arabic PDFs.
- Larger human-graded qrels and statistical chunking comparisons.
- Cross-encoder reranking after measuring its latency/quality trade-off.
- PostgreSQL and tenant filtering for multi-instance production deployments.
- RAPTOR or Graph RAG only when benchmarks show a material improvement.

