# Answer relevance, text representation and model configuration — report (2026-12-01)

All numbers below come from real runs on 2026-12-01. They are stored in
`benchmarks/rag_local_2026-12-01.json` and `benchmarks/rag_generative_2026-12-01.json`.
No number was estimated or hand-edited.

## 1. Where the corrupted copied text came from

**Cause.** The inspector's first, default tab showed `raw_native_text`. This is the raw
PyMuPDF output, with glyph-order and diacritic artefacts.
- Copying from that tab, or downloading it, gave the corrupted representation.
- Storage was clean: SQLite, Qdrant, embeddings and retrieval all hold the
  reconstructed or normalized text.
- So this was a **presentation bug**. It was not stale data and it did not reach the
  index.

**Fix (`app.py`).**
- The default inspector tab now shows the *display* text, in the selected diacritics
  mode. Next to it are the reconstructed text and the retrieval text.
- Raw PyMuPDF and OCR output now live only in a collapsed expander labelled
  «تشخيص: مخرجات المحلل الخام…».
- These surfaces all use `format_arabic_display` with the selected mode:
  - the download;
  - chunk previews;
  - answers;
  - citation cards;
  - the copy boxes.
- Copy labels name the representation, for example «نسخ الإجابة (بلا تشكيل)».

The display modes are تشكيل المصدر, تشكيل جزئي and بدون تشكيل. They are **view-only
transforms**:
- stored text is never modified;
- diacritics are only kept or removed, never generated.

Which text each consumer reads is documented in `docs/TEXT_REPRESENTATION_CONTRACT.md`.

## 2. Why the answers were irrelevant

The example is «ما المقصود بالأرنب كما ورد في المستند؟». Before the fix it returned
«فلم يجبه التمثال، فاشتد غيظ الأرنب منه، ولطمه بيده…». «من هو الأرنب في القصة؟»
returned «الأرنب يعدو إلى بيته…».

There were three causes:

1. **Frame words were scored as content.** Words such as المقصود, كما, ورد and المستند
   were matched against sentences. Any sentence containing «كما» or the entity scored
   as relevant.
2. **No distinction between mention, description and answer.**
   - The extractive answerer took the highest-overlap sentence.
   - A sentence that merely *mentions* «الأرنب» passed as an answer to "what is meant
   by the rabbit".
   - Nothing checked whether the evidence fits the question type, or whether the
     sentence's subject is the entity being asked about.
3. **The running header was used as evidence.** The repeated title «الأرنب الذكي» and
   the section headings matched the entity and outranked narrative sentences.

**Fix.**
- **Question frame** (`question_analysis.py`). It extracts the question kind and the
  content terms, without frame words and with Arabic prefix and ة/ه folding.
- **Validation** (`answer_validation.py`). It checks:
  - description strength: definition vs attribute vs mention;
  - type evidence: cause, process, quantity, time, place;
  - subject attribution: whether the verb's subject is the asked entity;
  - negated statements.
- **The rewritten `_extractive_answer`** in `semantic.py`:
  - drops running headers, repeated sentences and short heading lines;
  - scores sentences by validated evidence.
  - It returns `EVIDENCE_FOUND_SYNTHESIS_REQUIRED` when:
    - an entity or role question has descriptive evidence but no single defining
      sentence; this comes with cited evidence bullets and an explanation;
    - or the evidence is otherwise not a direct answer.
  - It returns `PARTIAL_ANSWER` when a cause is only implicit.
- **Generative answers** go through a support check:
  - support below 0.2 is rejected, and the answer falls back to local;
  - support below 0.4, or a missing entity, is downgraded to partial.

## 3. Active runtime models and paths

| Component | Value | Source |
|---|---|---|
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `EMBEDDING_MODEL` |
| Reranker | Lexical coverage reranker in `retrieval.py` (no model) | code |
| LLM (optional) | `gpt-5.4-mini` via `https://api.openai.com/v1` | `.env` (gitignored) |
| Local fallback | `local-extractive` (no network) | default |
| SQL store | `data/pyxon.db` | `SQLITE_PATH` |
| Vector store | `data/qdrant` (embedded Qdrant) | `QDRANT_PATH` |

**LLM settings in the UI:**
- Providers: OpenAI-compatible, Ollama, LM Studio and the existing ones.
- «جلب النماذج» lists the provider's models. «اختبار الاتصال» checks that the selected
  model exists.
- A status box shows the active model and whether it is available.

**Behaviour:**
- Keys come from the environment or `.env`. They are never written into widget values or
  logs.
- A paid API is never required. With no model configured, everything runs locally, and
  synthesis-only questions say so explicitly.

**Endpoint guard.** The endpoint is user-editable, so it is guarded:
- only http and https are allowed;
- `SEMANTIC_ALLOWED_HOSTS` restricts the allowed hosts;
- `SEMANTIC_BLOCK_PRIVATE_HOSTS=1` (set in `render.yaml`) blocks private, loopback and
  link-local addresses;
- redirects are not followed;
- environment proxies are ignored;
- the address actually connected to is re-checked on every connection, which defeats
  DNS rebinding between the pre-flight check and the connection;
- error messages are generic.

## 4. Intent routing

New intents:
- `entity_description`
- `character_role`
- `definition`
- `causal_qa`

Existing intents are factual, relationship, comparison, summary, central idea,
concepts, metadata and unanswerable.

- Routing uses `analyze_question().kind`, not keyword overlap.
- For description and role questions, retrieval fetches 8 or more passages.

## 5. Keywords and suggested questions

**Keywords for the rabbit story.** Both sides come from the same rebuilt blocks.

| | Keywords | Entities |
|---|---|---|
| Before | الأرنب الذكي, حديقة الذئب, سيد الذئاب, تمثال الصبي, شجيرات الكرنب, فصاح الأرنب, يجبه التمثال, أيضا وهكذا | — |
| After | سيد الذئاب, تمثال الصبي, شجيرات الكرنب, أبا جعدة, حديقة, التمثال, الذكي, الشوك | الأرنب, الذئب |

What changed:
- Weak candidates are gone. These include the running header, verb+object fragments
  («يجبه التمثال», «فصاح الأرنب»), adverbs («أيضا», «هكذا»), «أي» and clitic-led
  tokens.
- Possessives are folded only when the bare form exists in the document («حديقته» →
  «حديقة»).
- «ال» variants of an entity are merged.
- Narrative speakers are classified as **entities**, separate from keywords and concepts.
- There are no per-document word lists.

**Suggested questions** (`questions.py`):
- The question type depends on the genre:
  - character questions only for detected speakers in literary documents;
  - purpose questions only from explicit purpose clauses;
  - «ماذا ورد عن …» for headings and entities.
- Every candidate goes through the real answerer, and only answerable ones are kept.
- In local mode, synthesis-only questions such as «من هو الأرنب» are rejected rather
  than offered.

Rabbit story, local mode, after the fix:
- «لماذا عاد الذئب إلى حديقته؟»
- «لماذا عاد الأرنب إلى حديقة الذئب؟»
- «ماذا ورد عن حديقة الذئب في القصة؟»

## 6. Rabbit questions: before and after (local mode, same data)

| Question | Before | After |
|---|---|---|
| ما المقصود بالأرنب كما ورد في المستند؟ | answer_found: the slap sentence (a mention) | evidence_found_synthesis_required: cited descriptive bullets (جاره الأرنب…, الأرنب الجريء) and an explanation |
| من هو الأرنب في القصة؟ | answer_found: «الأرنب يعدو إلى بيته» | evidence_found_synthesis_required (as above) |
| ماذا كان يزرع الذئب في حديقته؟ | the right sentence | answer: «…يزرع فيها كثيرًا من الكرنب…» |
| كيف عرف الذئب أن الأرنب دخل حديقته؟ | the right sentence | «فرأى آثار أقدام الأرنب، فعرف…» |
| لماذا أراد الذئب الانتقام من الأرنب؟ | not_found | partial_answer: implicit cause (دخل حديقته وأكل من الكرنب), labelled as implicit |
| كيف تمكن الأرنب من النجاة؟ | answer | answer (انخدع الذئب … ألقاه على الشوك) |
| لماذا عاد الذئب إلى حديقته؟ | — | «…ليتعهّد ما فيها من الكرنب» (the wolf, not the rabbit) |
| ما الفكرة المحورية؟ | — | local: capability_unavailable (needs a model); generative: answered |
| كم عمر الأرنب؟ | — | not_found_in_document |

With gpt-5.4-mini, «من هو الأرنب» / «ما المقصود بالأرنب» get a grounded, cited
description of the character.

## 7. Benchmarks: local vs generative, same 32 cases, same code

The cases cover the rabbit story, a novel about Peter the Great, a folk tale and two
unseen documents written for this evaluation:
- one in Arabic: a water-monitoring initiative;
- one in English: an observatory project.

**Answer metrics**

| Metric | Local extractive | gpt-5.4-mini |
|---|---|---|
| answer_correct | 0.781 | 0.875 |
| answered (direct answer given) | 0.656 | 0.812 |
| answer_relevance | 0.952 | 0.885 |
| entity_attribution | 1.000 | 1.000 |
| groundedness (support ≥ 0.5) | 1.000 | 0.960 |
| support_ratio | 0.987 | 0.852 |
| wrong_answer | 0.031 | 0.094 |
| synthesis questions deferred | 1.000 | 0.000 |
| citation_accuracy | 1.000 | 0.969 |
| unanswerable_correct | 1.000 | 1.000 |
| arabic_text_clean | 1.000 | 1.000 |
| total latency (ms, mean) | 134 | 2,485 |
| generation latency (ms, mean) | 37 | 1,970 |

**Retrieval** (24 cases that have relevance labels):

| Mode | MRR | nDCG@10 | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|
| hybrid + rerank (default) | 0.873 | 0.888 | 0.792 | 0.917 | 1.000 | 1.000 |
| hybrid | 0.862 | 0.864 | 0.792 | 0.917 | 0.958 | 0.958 |
| dense | 0.857 | 0.852 | 0.833 | 0.875 | 0.875 | 0.958 |
| sparse | 0.821 | 0.863 | 0.708 | 0.958 | 1.000 | 1.000 |

**Summaries**

| Mode | Citation accuracy | Latency |
|---|---|---|
| Local | 1.0 | 218 ms |
| Generative | 0.8 | 14.6 s |

The generative document-level summary carries no chunk citations.

**Reading the numbers honestly.** The metrics are lexical proxies, and several reported
misses are not real errors:
- **Two generative "wrong" answers are proxy false negatives.**
  `unseen_ar_causal_start` and `unseen_ar_causal_sensors` answer «انخفض», while the
  annotation says «انخفاض». The answers are semantically correct.
- **`rabbit_summary` fails in both modes.** The extractive summary does not mention the
  ending (الشوك). This is the only non-OK local case.
- **`rabbit_central_idea` returned `model_unavailable`** in this generative run. It
  succeeded in the first run, so the on-demand analysis call fails intermittently.
- **`unseen_en_main_idea` has a citation score of 0.** Document-level analysis outputs
  carry no citations. The analysis prompt is Arabic, so this English document got an
  Arabic answer.
- **`king_unanswerable_birthplace` reports `not_found` correctly**, but the generated
  text adds the inference «ولد في روسيا» before it says the place is not stated.

Local mode never guesses, but it defers more often. The generative mode answers more
questions, at about 18× the latency and with slightly lower support.

## 8. Tests

- Full suite: **all pass**, with 1 test skipped. The skipped test needs real books via
  `PYXON_ARABIC_BOOKS`.
- `tests/test_answer_relevance.py` (new, 16 tests) covers:
  - frame words;
  - definition questions vs mentions;
  - running headers;
  - explicit definitions and description strength;
  - causal attribution: right subject, implicit cause marked partial, and a cause of a
    different event rejected;
  - factual and unanswerable questions;
  - intent routing;
  - rejecting ungrounded generation;
  - a missing model;
  - genre-aware suggested questions;
  - entity vs keyword separation;
  - the env loader;
  - the endpoint policy.
- Other test changes: `tests/test_analysis_chunking.py` and `tests/test_semantic.py`.
- Benchmark cases: `benchmarks/rag_cases.json` now has 32 cases, including the rabbit
  and unseen-document cases. Expected answers are used **only by the evaluator**. The
  answerer never sees them, and no answers are hardcoded.

## 9. Modified files

| Status | Files |
|---|---|
| New | `src/pyxon_parser/question_analysis.py`, `src/pyxon_parser/answer_validation.py`, `src/pyxon_parser/env.py`, `tests/test_answer_relevance.py`, `benchmarks/rag_local_2026-12-01.json`, `benchmarks/rag_generative_2026-12-01.json`, this report |
| Changed | `src/pyxon_parser/semantic.py`, `intents.py`, `pipeline.py`, `analysis.py`, `questions.py`, `rag_evaluation.py`, `app.py`, `benchmarks/rag_cases.json`, `tests/test_semantic.py`, `tests/test_analysis_chunking.py`, `.env.example`, `render.yaml` |
| Formatting only (ruff) | `src/pyxon_parser/parsers.py`, `src/pyxon_parser/storage.py` |

Untouched: extraction or glyph reconstruction, chunking, the SQL and Qdrant schemas, and
provenance.

## 10. Limitations

- **Inspector tabs and download were not checked in a browser.** The browser tool cannot
  upload a file. The answer and copy surfaces *were* checked in the running app in
  «بلا تشكيل» mode:
  - the intent showed «وصف كيان أو شخصية»;
  - the status showed «تحتاج إلى تركيب دلالي»;
  - the copied text had no marks.
- **The keyword before/after used blocks rebuilt from stored page text.** This
  approximates ingestion but is not a full re-ingest.
- **Local mode cannot describe an entity in its own words.** It defers with cited
  evidence. Central-idea and concept questions need a model.
- **The answer metrics are lexical proxies.** They under-count paraphrases such as
  inflectional variants, as section 7 shows.
- **Document-level generative outputs have no citations.** This covers summaries,
  central idea and concepts. The analysis prompt is Arabic-only.
- **The on-demand semantic analysis for locally ingested documents is cached in memory
  only.** It is recomputed after a restart.
