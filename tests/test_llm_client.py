"""Mocked tests for the OpenAI-compatible client: error taxonomy, retries, usage.

No network: every request goes to an injected ``requester``."""

import io
import json
import urllib.error

import pytest

from pyxon_parser.llm_client import (
    LLMClient,
    ProviderError,
    UsageTracker,
    classify_http_error,
    estimate_cost,
)

SECRET = "sk-test-secret-value-1234567890"


class Reply:
    def __init__(self, payload):
        self.body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self):
        return self.body


def ok(content, prompt=10, completion=5, finish="stop"):
    return Reply(
        {
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        }
    )


def http_error(status, body):
    return urllib.error.HTTPError(
        "https://example.test/v1/chat/completions", status, "err", {}, io.BytesIO(body.encode())
    )


def client(requester):
    return LLMClient(
        model="m",
        base_url="https://example.test/v1",
        api_key=SECRET,
        timeout_seconds=5,
        requester=requester,
    )


@pytest.mark.parametrize(
    ("status", "body", "kind"),
    [
        (
            401,
            '{"error": {"code": "invalid_api_key", "message": "Incorrect API key"}}',
            "invalid_api_key",
        ),
        (403, '{"error": {"message": "forbidden"}}', "permission_denied"),
        (
            404,
            '{"error": {"code": "model_not_found", "message": "no such model"}}',
            "model_unavailable",
        ),
        (429, '{"error": {"code": "rate_limit_exceeded", "message": "slow down"}}', "rate_limited"),
        (
            429,
            '{"error": {"code": "insufficient_quota", "message": "quota"}}',
            "insufficient_quota",
        ),
        (
            400,
            '{"error": {"message": "Unsupported parameter: temperature", "param": "temperature"}}',
            "unsupported_parameter",
        ),
        (
            400,
            '{"error": {"code": "context_length_exceeded", "message": "too long"}}',
            "context_too_long",
        ),
        (500, "upstream exploded", "server_error"),
    ],
)
def test_http_errors_are_classified(status, body, kind):
    error = classify_http_error(status, body)

    assert error.kind == kind
    assert error.status == status
    assert error.message_ar  # every kind has an Arabic message


def test_unsupported_parameter_is_dropped_and_retried_once():
    sent = []

    def requester(request, timeout):
        payload = json.loads(request.data)
        sent.append(payload)
        if "temperature" in payload:
            raise http_error(
                400,
                '{"error": {"message": "Unsupported value: temperature", "param": "temperature"}}',
            )
        return ok('{"ok": true}')

    llm = client(requester)
    assert llm.chat_json([{"role": "user", "content": "x"}], operation="t") == {"ok": True}
    assert len(sent) == 2 and "temperature" not in sent[1]
    assert llm.dropped_parameters == {"temperature"}
    llm.chat_json([{"role": "user", "content": "x"}], operation="t")
    assert len(sent) == 3  # the dropped parameter is not sent again


def test_timeout_and_network_errors():
    def timeout(*_a, **_k):
        raise TimeoutError()

    def offline(*_a, **_k):
        raise urllib.error.URLError(ConnectionRefusedError())

    with pytest.raises(ProviderError) as caught:
        client(timeout).chat([{"role": "user", "content": "x"}], operation="t")
    assert caught.value.kind == "timeout"
    with pytest.raises(ProviderError) as caught:
        client(offline).chat([{"role": "user", "content": "x"}], operation="t")
    assert caught.value.kind == "network_error"


@pytest.mark.parametrize(
    "reply",
    [
        Reply(b"<html>not json</html>"),
        ok("this is not json"),
        ok("[1, 2]"),
        Reply({"no": "choices"}),
    ],
)
def test_malformed_responses_are_invalid_structured_response(reply):
    with pytest.raises(ProviderError) as caught:
        client(lambda *_a, **_k: reply).chat_json([{"role": "user", "content": "x"}], operation="t")
    assert caught.value.kind == "invalid_structured_response"


def test_truncated_json_output_is_rejected():
    with pytest.raises(ProviderError) as caught:
        client(lambda *_a, **_k: ok('{"a": ', finish="length")).chat_json(
            [{"role": "user", "content": "x"}], operation="t"
        )
    assert caught.value.kind == "invalid_structured_response"


def test_api_key_never_appears_in_error_payloads():
    def leaky(*_a, **_k):
        raise http_error(
            401, '{"error": {"message": "Incorrect API key provided: ' + SECRET + '"}}'
        )

    with pytest.raises(ProviderError) as caught:
        client(leaky).chat([{"role": "user", "content": "x"}], operation="t")
    rendered = json.dumps(caught.value.as_dict(), ensure_ascii=False) + str(caught.value)
    assert SECRET not in rendered


def test_usage_is_tracked_per_request_including_failures():
    replies = iter(
        [ok('{"a": 1}', 100, 20), http_error(429, '{"error": {"code": "rate_limit_exceeded"}}')]
    )

    def requester(*_a, **_k):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    llm = client(requester)
    llm.chat_json([{"role": "user", "content": "x"}], operation="section")
    with pytest.raises(ProviderError):
        llm.chat_json([{"role": "user", "content": "x"}], operation="merge")
    summary = llm.usage.summary()

    assert summary["requests"] == 2 and summary["failed_requests"] == 1
    assert summary["prompt_tokens"] == 100 and summary["completion_tokens"] == 20
    assert set(summary["by_operation"]) == {"section", "merge"}


def test_cost_is_not_guessed_without_configured_prices(monkeypatch):
    monkeypatch.delenv("SEMANTIC_PRICE_INPUT_PER_1M", raising=False)
    monkeypatch.delenv("SEMANTIC_PRICE_OUTPUT_PER_1M", raising=False)
    assert estimate_cost(1000, 1000) is None
    assert UsageTracker().summary()["estimated_cost_usd"] is None

    monkeypatch.setenv("SEMANTIC_PRICE_INPUT_PER_1M", "1.0")
    monkeypatch.setenv("SEMANTIC_PRICE_OUTPUT_PER_1M", "4.0")
    assert estimate_cost(1_000_000, 500_000) == pytest.approx(3.0)


def test_health_check_reports_classified_failure():
    def invalid(*_a, **_k):
        raise http_error(401, '{"error": {"code": "invalid_api_key"}}')

    result = client(invalid).health_check()

    assert result["ok"] is False
    assert result["error"]["kind"] == "invalid_api_key"
    assert client(lambda *_a, **_k: ok('{"ok": true}')).health_check()["ok"] is True
