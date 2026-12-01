"""Answer relevance: a sentence that mentions the asked entity is not an answer.

Passages are short excerpts of «الأرنب الذكي» (public domain) plus synthetic
documents. No expected answer is looked up by the code under test.
"""

import json

from pyxon_parser.analysis import ContentAnalyzer
from pyxon_parser.answer_validation import description_strength, tokens
from pyxon_parser.arabic import strip_diacritics
from pyxon_parser.env import load_env_file
from pyxon_parser.intents import QueryIntent, QueryIntentRouter
from pyxon_parser.models import AnswerStatus, RetrievalResult
from pyxon_parser.question_analysis import analyze_question
from pyxon_parser.questions import generate_suggested_questions
from pyxon_parser.semantic import SemanticAnalyzer, _stem

GARDEN = "كانَ لِلذِّئْبِ حَدِيقَةٌ صَغِيرَةٌ وَرِثَها عَنْ أُمِّهِ، وكانَ يَزْرَعُ فِيها كَثِيرًا مِنَ الْكُرُنْبِ."
RETURN = (
    "وَبَعْدَ قَلِيلٍ مِنَ الزَّمَنِ عَادَ الذِّئْبُ إلَى حَدِيقَتِهِ، لِيَتَعَهَّدَ مَا فِيهَا مِنَ الْكُرُنْبِ. "
    "وَبَحَثَ الذِّئْبُ فِي أَرْضِ الْحَدِيقَةِ، فَرَأَى آثارَ أَقْدَامِ الْأَرْنَبِ، فَعَرَفَ أَنَّ جَارَهُ "
    "الْأَرْنَبَ هُوَ الَّذِي دَخَلَ حَدِيقَتَهُ، وأَكَلَ مِمَّا فِيها مِنَ الْكُرُنْبِ. ثُمَّ فَكَّرَ الذِّئْبُ "
    "طَوِيلًا فِي الْوَسِيلَةِ الَّتِي يَسْلُكُهَا لِلِانْتِقامِ مِنْ ذَلِكَ الْأَرْنَبِ الْجَرِيءِ."
)
RABBIT_RETURNS = (
    "وَفِي الْيَوْمِ التَّالِي عادَ الْأَرْنَبُ إِلَى حَدِيقَةِ الذِّئْبِ لِيَأْكُلَ مِنَ الْكُرُنْبِ كَمَا أَكَلَ فِي الْيَوْمِ الْمَاضِي."
)
SLAP = (
    "فَلَمْ يُجِبْهُ التِّمْثالُ، فَاشْتَدَّ غَيْظُ الْأَرْنَبِ مِنْهُ، وَلَطَمَهُ بِيَدِهِ الْيُمْنَى، فَالْتَزَقَتْ "
    "بِالتِّمْثالِ — كَما الْتَزَقَتْ يَدُهُ الْيُسْرَى."
)
HEADER = "الْأَرْنَبُ الذَكِيُّ"


def _ask(question, *texts):
    results = [
        RetrievalResult(f"chunk-{i}", "rabbit", text, 1.0 - i / 10)
        for i, text in enumerate(texts, 1)
    ]
    return SemanticAnalyzer(model="").answer(question, results)


def test_frame_words_are_not_content_terms():
    frame = analyze_question("ما المقصود بالأرنب كما ورد في المستند؟")
    assert frame.kind == "entity_description"
    assert frame.content_tokens == ("بالارنب",)
    assert analyze_question("من هو الأرنب في القصة؟").content_tokens == ("الارنب",)
    assert analyze_question("ما علاقة موسكو بأحداث القصة؟").content_tokens == ("موسكو",)


def test_entity_definition_question_never_returns_a_mere_mention():
    for question in ("ما المقصود بالأرنب كما ورد في المستند؟", "من هو الأرنب في القصة؟"):
        answer = _ask(question, f"{HEADER}\n{SLAP}", f"{HEADER}\n{RETURN}")
        # No sentence defines the rabbit, so local mode must not claim an answer...
        assert answer.status == AnswerStatus.EVIDENCE_FOUND_SYNTHESIS_REQUIRED
        assert not answer.answerable
        # ...but it lists descriptive evidence first («جاره الأرنب», «الأرنب الجريء»).
        first_bullet = answer.text.split("•")[1]
        assert "جاره" in strip_diacritics(first_bullet) or "الجريء" in strip_diacritics(
            first_bullet
        )
        assert "لطمه" not in strip_diacritics(first_bullet)
        assert answer.diagnostics["answer_validation"]["synthesis_required"] is True


def test_running_header_is_not_description_evidence():
    answer = _ask("من هو الأرنب في القصة؟", f"{HEADER}\n{SLAP}", f"{HEADER}\n{SLAP}")
    assert HEADER not in answer.text


def test_explicit_definition_is_a_direct_answer():
    answer = _ask(
        "من هو عمر السالم؟",
        "تراجع الدكتورة سلمى التقارير مع المهندس عمر السالم، وهو المسؤول عن صيانة الحساسات.",
    )
    assert answer.status == AnswerStatus.ANSWER_FOUND
    assert "صيانة الحساسات" in answer.text


def test_description_strength_distinguishes_definition_cleft_and_circumstantial():
    def strength(text, entity):
        words = tokens(text)
        focus = {i for i, word in enumerate(words) if _stem(word) == _stem(entity)}
        return description_strength(words, focus, _stem)

    assert strength("بطرس الأكبر هو أعظم قياصرة الروس", "الاكبر") == "definition"
    # «X هو الذي فعل» identifies who acted; it does not say who X is.
    assert strength("فعرف أن جاره الأرنب هو الذي دخل حديقته", "الارنب") == "attribute"
    # «وهو + preposition» is a circumstantial clause, not a predicate.
    assert strength("بطرس الأكبر وهو بملابس النجارين", "الاكبر") == "attribute"
    assert strength("وأسرع الأرنب يعدو إلى بيته", "الارنب") is None


def test_causal_answer_is_attributed_to_the_asked_subject():
    answer = _ask("لماذا عاد الذئب إلى حديقته؟", RABBIT_RETURNS, RETURN)
    assert answer.status == AnswerStatus.ANSWER_FOUND
    assert "ليتعهد" in strip_diacritics(answer.text)
    assert "عاد الأرنب" not in strip_diacritics(answer.text)

    answer = _ask("لماذا عاد الأرنب إلى حديقة الذئب؟", RETURN, RABBIT_RETURNS)
    assert "ليأكل" in strip_diacritics(answer.text)


def test_implicit_narrative_cause_is_partial_not_direct():
    answer = _ask("لماذا أراد الذئب الانتقام من الأرنب؟", RETURN)
    assert answer.status == AnswerStatus.PARTIAL_ANSWER
    assert "دخل حديقته" in strip_diacritics(answer.text)
    assert answer.diagnostics["evidence_status"] == "implicit_evidence"


def test_cause_of_a_different_event_is_rejected():
    answer = _ask(
        "لماذا وافق الملك على الزواج؟",
        "ودهشت الأميرة لأنها لم تر سمية إلى جانب الملك. وغضب الملك على سمية.",
    )
    assert answer.status != AnswerStatus.ANSWER_FOUND


def test_factual_and_unanswerable_rabbit_questions():
    crop = _ask("ماذا كان يزرع الذئب في حديقته؟", SLAP, GARDEN)
    assert crop.answerable and "الكرنب" in strip_diacritics(crop.text)
    # Answers keep the source diacritics (display choice belongs to the UI).
    assert "الْكُرُنْبِ" in crop.text

    age = _ask("كم يبلغ عمر الأرنب؟", GARDEN, RETURN, SLAP)
    assert age.status == AnswerStatus.NOT_FOUND_IN_DOCUMENT and not age.citations


def test_router_covers_new_question_types():
    router = QueryIntentRouter()
    assert router.route("من هو الأرنب في القصة؟") == QueryIntent.ENTITY_DESCRIPTION
    assert router.route("ما المقصود بالأرنب؟") == QueryIntent.ENTITY_DESCRIPTION
    assert router.route("ما دور الذئب في القصة؟") == QueryIntent.CHARACTER_ROLE
    assert router.route("ما هو الاسترجاع الهجين؟") == QueryIntent.DEFINITION
    assert router.route("لماذا عاد الذئب إلى حديقته؟") == QueryIntent.CAUSAL_QA
    assert router.route("What is the main idea of the document?") == QueryIntent.CENTRAL_IDEA


class _Reply:
    def __init__(self, payload):
        self.payload = payload
        self.status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self):
        return json.dumps(self.payload, ensure_ascii=False).encode()


def test_generated_answer_unsupported_by_its_citations_is_rejected():
    content = {"answer": "الأرنب ملك الغابة وعمره عشر سنوات", "citations": [1], "answerable": True}
    analyzer = SemanticAnalyzer(
        model="m",
        base_url="https://example.test/v1",
        api_key="k",
        requester=lambda *_a, **_k: _Reply(
            {"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]}
        ),
    )
    answer = analyzer.answer("من هو الأرنب في القصة؟", [RetrievalResult("c", "d", GARDEN, 1.0)])
    # Ungrounded generation falls back to local evidence instead of being shown.
    assert answer.model == "local-extractive-after-model-error"


def test_connection_test_reports_missing_model():
    analyzer = SemanticAnalyzer(
        model="absent-model",
        base_url="http://127.0.0.1:11434/v1",
        requester=lambda *_a, **_k: _Reply({"data": [{"id": "qwen2.5:7b"}]}),
    )
    ok, message = analyzer.test_connection()
    assert not ok and "absent-model" in message
    assert analyzer.list_models() == ["qwen2.5:7b"]


def test_suggested_questions_are_genre_aware_and_validated():
    passages = [
        (GARDEN, 5),
        (RETURN, 6),
        (RABBIT_RETURNS, 7),
        ("فقال الأرنب: سأعود. وقال الذئب: لن تعود.", 8),
    ]  # noqa: E501
    entities = ("الأرنب", "الذئب")
    asked = []

    def local_validator(question):
        asked.append(question)
        return not question.startswith("من ")  # local mode cannot describe characters

    questions = generate_suggested_questions(
        passages,
        entities=entities,
        document_type="literary_story",
        validator=local_validator,
        limit=3,
    )
    texts = [item.text for item in questions]
    assert "من هو الأرنب في القصة؟" in asked  # proposed, then rejected by the validator
    assert all(not text.startswith("من ") for text in texts)
    assert "لماذا عاد الذئب إلى حديقته؟" in texts
    assert all(item.evidence for item in questions)


def test_keywords_and_entities_are_separate_for_narrative_characters():
    from pyxon_parser.models import ParsedDocument, TextBlock

    blocks = [TextBlock(strip_diacritics(text)) for text in (GARDEN, RETURN, RABBIT_RETURNS)] * 3
    blocks += [TextBlock("فقال الأرنب للذئب: سأعود. فصاح الذئب غاضبا.")] * 2
    analysis = ContentAnalyzer().analyze(ParsedDocument("s.txt", "text/plain", blocks, "e" * 64))
    assert {"الأرنب", "الذئب"} <= set(analysis.named_entities)
    assert all(
        word not in {"الأرنب", "الذئب", "فصاح"}
        for keyword in analysis.key_concepts
        for word in keyword.split()
    )


def test_env_loader_never_overrides_the_real_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("PYXON_TEST_A=file\nPYXON_TEST_B='quoted'\n# comment\n", encoding="utf-8")
    monkeypatch.setenv("PYXON_TEST_A", "process")
    monkeypatch.delenv("PYXON_TEST_B", raising=False)
    loaded = load_env_file(env)
    import os

    assert os.environ["PYXON_TEST_A"] == "process"
    assert os.environ["PYXON_TEST_B"] == "quoted"
    assert loaded == ["PYXON_TEST_B"]
    monkeypatch.delenv("PYXON_TEST_B")


def test_endpoint_policy_blocks_private_hosts_when_enabled(monkeypatch):
    from pyxon_parser.semantic import EndpointNotAllowed, check_endpoint

    check_endpoint("http://127.0.0.1:11434/v1")  # default: local Ollama allowed
    monkeypatch.setenv("SEMANTIC_BLOCK_PRIVATE_HOSTS", "1")
    for url in ("http://127.0.0.1:11434/v1", "http://169.254.169.254/latest", "file:///etc"):
        try:
            check_endpoint(url)
        except EndpointNotAllowed:
            continue
        raise AssertionError(f"{url} should be rejected")
    monkeypatch.setenv("SEMANTIC_ALLOWED_HOSTS", "127.0.0.1")
    check_endpoint("http://127.0.0.1:11434/v1")  # explicitly allow-listed
    try:
        check_endpoint("https://example.org/v1")
    except EndpointNotAllowed:
        pass
    else:
        raise AssertionError("host outside the allowlist should be rejected")


def test_endpoint_guard_checks_the_connected_peer(monkeypatch):
    """DNS rebinding: even if the pre-flight resolution looked public, a connection
    that lands on a private address is refused."""
    import http.server
    import threading

    from pyxon_parser.semantic import _NO_REDIRECT_OPENER, EndpointNotAllowed

    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/v1/models"
    monkeypatch.setenv("SEMANTIC_BLOCK_PRIVATE_HOSTS", "1")
    try:
        _NO_REDIRECT_OPENER.open(url, timeout=5)
    except EndpointNotAllowed:
        pass
    else:
        raise AssertionError("connection to a loopback peer should be refused")
    finally:
        server.server_close()


def test_endpoint_guard_is_on_by_default_in_demo_mode(monkeypatch):
    """A public demo must not depend on remembering SEMANTIC_BLOCK_PRIVATE_HOSTS."""
    import pytest

    from pyxon_parser.semantic import EndpointNotAllowed, check_endpoint

    monkeypatch.delenv("SEMANTIC_BLOCK_PRIVATE_HOSTS", raising=False)
    monkeypatch.delenv("SEMANTIC_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("DEMO_MODE", "1")
    with pytest.raises(EndpointNotAllowed):
        check_endpoint("http://169.254.169.254/latest")
    monkeypatch.setenv("SEMANTIC_BLOCK_PRIVATE_HOSTS", "0")  # explicit opt-out
    check_endpoint("http://127.0.0.1:11434/v1")


def test_link_local_metadata_endpoint_is_always_refused(monkeypatch):
    import pytest

    from pyxon_parser.semantic import EndpointNotAllowed, check_endpoint

    monkeypatch.setenv("SEMANTIC_BLOCK_PRIVATE_HOSTS", "0")
    monkeypatch.delenv("SEMANTIC_ALLOWED_HOSTS", raising=False)
    with pytest.raises(EndpointNotAllowed):
        check_endpoint("http://169.254.169.254/latest")
    check_endpoint("http://127.0.0.1:11434/v1")  # local Ollama still allowed
