# RAG evaluation report

This report records executed local measurements. It does not claim general model quality beyond
the included corpus and annotations. The production pipeline contains no answers or book-specific
rules; relevance and answer terms live only in `benchmarks/rag_cases.json`.

## Corpus and protocol

- 17 document-scoped questions: 13 answerable and 4 unanswerable.
- Categories: factual, entity, causal, relationship, and unanswerable.
- Languages: Arabic and English.
- Existing books: `الْمَلِكُ_النَّجَّارُ.pdf`, `غِزْلانُ_الغَابَةِ.pdf`, and
  `الْأَرْنَبُ_الذَكِيُّ.pdf`.
- Unseen fixtures: `samples/eval_unseen_ar.txt` and `samples/eval_unseen_en.txt`.
- The same qrels and indexed data were used before and after the changes.
- Retrieval was measured independently for dense, sparse, hybrid, and hybrid plus reranking.
- Answer correctness is a deterministic normalized-term check against human-authored expected
  facts. Citation accuracy requires every cited result to resolve to persisted source spans or the
  original UTF-8 source.
- Summary quality below uses structural proxies (boilerplate, complete sentences, disconnected
  dialogue, Arabic character ratio). It is not a human semantic-quality score.

Run the report with:

```powershell
$env:PYTHONPATH='src'
python -m pyxon_parser.rag_evaluation `
  --cases benchmarks/rag_cases.json `
  --output benchmarks/rag_results.json
```

## Executed results

| Retrieval mode | Recall@1 before → after | Recall@5 before → after | Recall@10 before → after | MRR before → after | nDCG@10 before → after |
|---|---:|---:|---:|---:|---:|
| Dense | 0.6923 → 0.7692 | 0.8462 → 0.8462 | 0.8462 → 0.9231 | 0.7333 → 0.8059 | 0.7487 → 0.8119 |
| Sparse | 0.6923 → 0.7692 | 0.9231 → 1.0000 | 0.9231 → 1.0000 | 0.7654 → 0.8487 | 0.7996 → 0.8784 |
| Hybrid | 0.6154 → 0.6923 | 0.8462 → 0.9231 | 0.8462 → 0.9231 | 0.7308 → 0.8077 | 0.7625 → 0.8329 |
| Hybrid + rerank | 0.6923 → 0.8462 | 0.8462 → 1.0000 | 0.9231 → 1.0000 | 0.7628 → 0.9038 | 0.8065 → 0.9077 |

| Downstream metric | Before | After |
|---|---:|---:|
| Answer correctness | 0.5294 | 1.0000 |
| Citation accuracy | 1.0000 | 1.0000 |
| Unanswerable detection | 0.7500 | 1.0000 |
| Mean answer latency | 76.67 ms | 83.28 ms |
| Mean retrieval portion | 43.77 ms | 39.74 ms |
| Mean local generation portion | 8.06 ms | 11.99 ms |
| Summary complete-sentence ratio | 0.9143 | 1.0000 |
| Summary boilerplate-free ratio | 1.0000 | 1.0000 |
| Summary disconnected-dialogue-free ratio | 1.0000 | 1.0000 |

Latency is wall-clock time on one Windows development run and includes normal cold-cache and
process variance. The later summary pass measured 83.03 ms versus 51.97 ms in the earlier run;
this is not presented as a performance improvement.

Raw per-case traces, retrieved text, ranks, scores, spans, answers, and failures are retained in:

- `benchmarks/rag_before.json`
- `benchmarks/rag_after.json`

## Storage audit

The final audit found 371 SQL chunks, 371 FTS rows, and 371 Qdrant points in the green
`document_chunks` collection. There were zero missing vectors, zero orphan vectors, and zero
SQL/Qdrant `document_id` mismatches. Both unseen fixtures use the current pipeline version. The
older English lecture document retains a blank historical pipeline version; it was not used in the
17-case before/after claims and should be reprocessed before a production migration.

## Implemented changes

- Recall-oriented Arabic query variants handle `ة/ه` search differences without altering stored
  source text or diacritics.
- Reranking scores semantic query groups rather than question words.
- Bilingual intent and answer-type handling covers causal and relationship questions.
- The local answerer can extract grounded relationship evidence, reason windows, and explicit
  negative evidence while still abstaining when support is insufficient.
- Every runtime answer citation is checked against persisted source spans or original text. Invalid
  citations are removed; an answer with no remaining valid citation is downgraded to a safe
  abstention.
- Local summaries reject publisher boilerplate, headings, questions, incomplete sentences, and
  disconnected dialogue labels.
- An optional OpenAI-compatible semantic model remains available for grounded key concepts,
  abstractive summaries, central ideas, content-aware question suggestions, multi-passage
  reasoning, and natural Arabic answers. Local retrieval, answering, and summarization require no
  external API.

## Security, configuration, and deployment review

- Source passages are treated as untrusted data in the semantic-model system prompt; embedded
  instructions must be ignored.
- API keys are read only from environment variables. Do not commit `.env`; rotate any credential
  exposed in logs or screenshots.
- Use HTTPS for remote Qdrant/model endpoints and a least-privilege Qdrant API key. Do not expose
  embedded Qdrant or SQLite files publicly.
- The UI limits uploads to 25 MB. Production deployments should also enforce reverse-proxy request
  limits, authentication, rate limiting, malware scanning, and per-tenant document isolation.
- Embedded SQLite/Qdrant are suitable for a single persistent instance. Multi-replica deployment
  requires shared SQL storage and remote Qdrant; ephemeral disks will lose indexes on redeploy.
- Model calls have timeouts and fall back locally. Provider data-retention terms must be reviewed
  before sending confidential documents.

## Remaining limitations

- The benchmark is small and partly term-based; 100% on these 17 cases is not a generalization
  claim. Add independently authored qrels, human Arabic fluency ratings, and adversarial cases.
- No external LLM was invoked in this run, so abstractive quality and remote-model latency were not
  scored. The reported generation metric is the local extractive path.
- The benchmark's Arabic-language proxy measures script ratio, not grammar, style, or factual
  completeness. Human review is still required.
- Dense retrieval still missed one answerable case at Recall@10; sparse and reranked hybrid found
  all annotated needs in this run.
- Embedded persistence is single-node and is not a substitute for production backup, tenancy, and
  disaster-recovery controls.
