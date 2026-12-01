"""Regression tests for the security-audit findings (server-key request budgets)."""

import json
import threading

import pytest

from pyxon_parser.document_analysis import HierarchicalDocumentAnalyzer, Section
from pyxon_parser.llm_client import (
    LLMClient,
    ProviderError,
    RequestBudget,
    set_request_budgets,
)
from pyxon_parser.models import RetrievalResult
from pyxon_parser.semantic import SemanticAnalyzer


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self):
        return json.dumps(self.payload, ensure_ascii=False).encode()


class CountingRequester:
    """Fake transport: counts requests that actually reached the network layer."""

    def __init__(self, content="{}"):
        self.calls = 0
        self.content = content
        self._lock = threading.Lock()

    def __call__(self, *_args, **_kwargs):
        with self._lock:
            self.calls += 1
        return _Reply({"choices": [{"message": {"content": self.content}}]})


@pytest.fixture(autouse=True)
def _clear_budgets():
    set_request_budgets()
    yield
    set_request_budgets()


def _client(requester):
    return LLMClient(
        model="m",
        base_url="https://example.test/v1",
        api_key="k",
        timeout_seconds=5,
        requester=requester,
    )


def test_budget_refuses_before_any_network_request():
    requester = CountingRequester()
    client = _client(requester)
    budget = RequestBudget(2)
    set_request_budgets(budget)
    client.chat_json([{"role": "user", "content": "a"}], operation="t")
    client.chat_json([{"role": "user", "content": "b"}], operation="t")
    with pytest.raises(ProviderError) as error:
        client.chat_json([{"role": "user", "content": "c"}], operation="t")
    assert error.value.kind == "budget_exhausted"
    assert requester.calls == 2  # the refused request never left the process
    assert budget.exhausted()


def test_all_budgets_must_have_room_and_none_is_charged_on_refusal():
    requester = CountingRequester()
    client = _client(requester)
    session, daily = RequestBudget(5), RequestBudget(1, window_s=3600)
    set_request_budgets(session, daily)
    client.chat_json([{"role": "user", "content": "a"}], operation="t")
    with pytest.raises(ProviderError):
        client.chat_json([{"role": "user", "content": "b"}], operation="t")
    assert (session.used, daily.used) == (1, 1)


def test_zero_limit_is_unlimited_and_no_budget_means_no_cap():
    requester = CountingRequester()
    client = _client(requester)
    for _ in range(3):
        client.chat_json([{"role": "user", "content": "x"}], operation="t")
    set_request_budgets(RequestBudget(0))
    for _ in range(3):
        client.chat_json([{"role": "user", "content": "x"}], operation="t")
    assert requester.calls == 6


def test_rolling_window_frees_capacity(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("pyxon_parser.llm_client.time.monotonic", lambda: now[0])
    budget = RequestBudget(1, window_s=60)
    set_request_budgets(budget)
    client = _client(CountingRequester())
    client.chat_json([{"role": "user", "content": "x"}], operation="t")
    with pytest.raises(ProviderError):
        client.chat_json([{"role": "user", "content": "x"}], operation="t")
    now[0] += 61
    client.chat_json([{"role": "user", "content": "x"}], operation="t")


def test_budget_applies_inside_section_analysis_worker_threads():
    """One action (a long document) must not exceed the cap through parallel sections."""
    requester = CountingRequester(json.dumps({"section_summary": "s"}))
    analyzer = HierarchicalDocumentAnalyzer(_client(requester), parallel_requests=4)
    sections = [Section(str(i), [], [], f"نص القسم {i}", ()) for i in range(10)]
    set_request_budgets(RequestBudget(3))
    results = analyzer._run_sections(sections, [])
    assert requester.calls == 3
    refused = [r for r in results.values() if r.get("error", {}).get("kind") == "budget_exhausted"]
    assert len(refused) == 7


def test_exhausted_budget_falls_back_to_local_answer():
    requester = CountingRequester()
    analyzer = SemanticAnalyzer(
        model="m", base_url="https://example.test/v1", api_key="k", requester=requester
    )
    budget = RequestBudget(1)
    set_request_budgets(budget)
    budget._stamps.append(0.0)  # already used up
    answer = analyzer.answer(
        "ما الفكرة؟", [RetrievalResult("c", "d", "نص المصدر عن الفكرة الأساسية.", 1.0)]
    )
    assert requester.calls == 0
    assert answer.model.startswith("local")
