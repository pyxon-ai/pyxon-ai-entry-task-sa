from pyxon_parser.questions import generate_suggested_questions


def test_questions_are_grounded_in_complete_source_sentences():
    questions = generate_suggested_questions(
        [("عاش الأرنب الذكي في الغابة، وكان معروفًا بحسن التدبير.", 3)],
        entities=("الأرنب الذكي", "شخص غير موجود"),
        keyphrases=("فيها الكرنب",),
    )
    assert [item.text for item in questions] == ["ماذا ورد عن الأرنب الذكي في المستند؟"]
    assert questions[0].page == 3
    assert "الأرنب الذكي" in questions[0].evidence


def test_definitional_keyphrase_question_requires_explicit_evidence():
    questions = generate_suggested_questions(
        [("الاسترجاع الهجين هو دمج البحث الدلالي والبحث بالكلمات المفتاحية.", 1)],
        keyphrases=("الاسترجاع الهجين", "البحث"),
    )
    assert questions[0].text.startswith("ما المقصود بـالاسترجاع الهجين")
    assert all(item.evidence for item in questions)
