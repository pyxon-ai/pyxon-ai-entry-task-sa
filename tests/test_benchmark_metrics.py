from pyxon_parser.benchmark import (
    arabic_fragmentation_ratio,
    character_error_rate,
    chunk_boundary_score,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    repeated_line_ratio,
    whitespace_boundary_accuracy,
    word_error_rate,
)


def test_retrieval_metrics():
    flags = [False, True, False, True]
    assert precision_at_k(flags, 2) == 0.5
    assert recall_at_k(flags, 1) == 0.0
    assert recall_at_k(flags, 2) == 1.0
    assert reciprocal_rank(flags) == 0.5
    assert 0 < ndcg_at_k(flags, 4) <= 1


def test_chunk_boundary_score():
    assert chunk_boundary_score(["Complete sentence.", "سؤال؟", "broken"]) == 2 / 3


def test_arabic_extraction_quality_metrics_prefer_repaired_text():
    reference = "بطرس الأكبر وهو بملابس النجارين في ساحة بناء السفن"
    previous = "بطرس الأكبر وهو بملابس النجارينفيساحةبناء السفن"
    oversegmented = "ب ط ر س ا ل أ ك ب ر و ه و ب م ل ا ب س"
    repaired = "بطرس الأكبر وهو بملابس النجارين في ساحة بناء السفن"

    assert character_error_rate(reference, repaired) == 0.0
    assert word_error_rate(reference, repaired) == 0.0
    assert word_error_rate(reference, previous) > word_error_rate(reference, repaired)
    assert whitespace_boundary_accuracy(reference, repaired) == 1.0
    assert arabic_fragmentation_ratio(oversegmented) > arabic_fragmentation_ratio(repaired)
    assert repeated_line_ratio("سطر\nسطر\nسطر مختلف") > 0.0
