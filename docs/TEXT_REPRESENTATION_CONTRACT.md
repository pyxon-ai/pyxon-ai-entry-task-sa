# Arabic text representation contract

The extraction engine is unchanged. The pipeline keeps five explicit views of text:

| Representation | Source | Allowed use |
|---|---|---|
| `raw_text` | `raw_native_text` | extraction diagnostics only; may contain PDF presentation forms |
| `source_text` | `validated_display_text`, then `display_text` | citations, downloads, exact source review |
| `display_text` | render-time view of `source_text` | UI only (`source`, `partial`, or `none` diacritics) |
| `retrieval_text` | `retrieval_normalized_text`, then `retrieval_text` | sparse matching and query normalization |
| `reading_text` | `source_text` | readable passages and local extractive answers |

Display modes never write back to SQLite, Qdrant, chunk offsets, embeddings, or citations. The
default mode preserves all printed diacritics. The raw PyMuPDF view is labeled as diagnostic and
is never used for retrieval or answers.
