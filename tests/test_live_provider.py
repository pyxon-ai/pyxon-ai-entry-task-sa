"""LIVE tests against the configured provider (SEMANTIC_* in .env).

They make real, billed API calls and are skipped unless RUN_LIVE_TESTS=1.
Mocked equivalents live in test_llm_client.py / test_ingestion_stages.py."""

import os

import pytest

from pyxon_parser.env import load_env_file
from pyxon_parser.models import Chunk, ParsedDocument, TextBlock

pytestmark = pytest.mark.live

STORY = (
    "كان في قرية صغيرة ساعٍ اسمه سالم، يحمل الرسائل بين القرية والمدينة مرتين في الأسبوع. "
    "وفي يوم شديد المطر قال له صاحب الخان: ابق عندنا حتى يهدأ المطر. فأجابه سالم: في حقيبتي "
    "دواء لطفل مريض، ولا يحتمل الانتظار. فمشى ست ساعات تحت المطر حتى وصل إلى بيت الطفل. "
    "ولما سأله أهل القرية عن سر صبره قال: الأمانة لا تؤدى في الأيام السهلة وحدها."
)


@pytest.fixture(scope="module")
def analyzer():
    load_env_file(".env")
    if not os.getenv("SEMANTIC_MODEL"):
        pytest.skip("SEMANTIC_MODEL is not configured")
    from pyxon_parser.semantic import SemanticAnalyzer

    return SemanticAnalyzer()


def test_live_health_check(analyzer):
    result = analyzer.health_check()

    assert result["ok"], result.get("error")
    assert result["usage"]["prompt_tokens"] > 0


def test_live_hierarchical_analysis_is_grounded(analyzer):
    chunks = [
        Chunk(
            "c0",
            "live-doc",
            0,
            STORY,
            STORY,
            page_start=1,
            page_end=1,
            metadata={"content_role": "body"},
        )
    ]
    parsed = ParsedDocument("live.txt", "text/plain", [TextBlock(STORY, page=1)], "f" * 64)

    summary = analyzer.analyze_document(parsed, chunks)

    assert summary.status in {"complete", "partial"}
    assert summary.core_idea
    assert summary.concepts
    for concept in summary.concepts:  # every kept concept quotes the source
        assert concept.evidence
    assert summary.diagnostics["usage"]["requests"] >= 2
    assert summary.diagnostics["coverage"]["analysed_char_ratio"] == 1.0
