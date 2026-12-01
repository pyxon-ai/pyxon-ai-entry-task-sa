from pyxon_parser.embeddings import MultilingualEmbedder


def test_multilingual_e5_uses_required_query_and_passage_prefixes():
    embedder = MultilingualEmbedder("intfloat/multilingual-e5-base")

    assert embedder._format_query("أين تقع موسكو؟") == "query: أين تقع موسكو؟"
    assert embedder._format_documents(["نص عربي"]) == ["passage: نص عربي"]


def test_non_e5_model_keeps_input_unchanged():
    embedder = MultilingualEmbedder("BAAI/bge-m3")

    assert embedder._format_query("query") == "query"
    assert embedder._format_documents(["passage"]) == ["passage"]
