"""OpenAI-compatible chat client shared by answering and document analysis.

* One configuration (model, base URL, key, timeout) for every caller.
* Typed provider errors with Arabic explanations; nothing is swallowed silently.
* Usage accounting: request count, latency, prompt/completion/cached tokens and an
  estimated cost when prices are configured (never guessed).
* Endpoint guard against SSRF (see ``check_endpoint``).
The API key is only ever placed in the Authorization header; it is never logged,
stored in diagnostics or returned in error messages.
"""

from __future__ import annotations

import contextvars
import http.client
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

LOGGER = logging.getLogger("pyxon.llm")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


# --------------------------------------------------------------------- endpoint guard
class EndpointNotAllowed(ValueError):
    """The model endpoint is outside the operator's policy (SSRF guard)."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):  # never follow redirects
        raise urllib.error.URLError("redirects are not followed for model endpoints")


_TRUE = {"1", "true", "yes"}


def _blocking_private() -> bool:
    """Block non-public endpoints when explicitly enabled or in public-demo mode.

    An explicit ``SEMANTIC_BLOCK_PRIVATE_HOSTS=0`` opts out; otherwise ``DEMO_MODE`` turns the
    guard on, so a public deployment cannot run without it by omission.
    """
    explicit = os.getenv("SEMANTIC_BLOCK_PRIVATE_HOSTS", "").strip().lower()
    if explicit:
        return explicit in _TRUE
    return os.getenv("DEMO_MODE", "").strip().lower() in _TRUE


def _allowed_hosts() -> set[str]:
    return {item.strip().lower() for item in os.getenv("SEMANTIC_ALLOWED_HOSTS", "").split(",")} - {
        ""
    }


def _non_public(raw_address: str) -> bool:
    address = ipaddress.ip_address(raw_address.split("%")[0])
    return (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_unspecified
        or address.is_multicast
    )


def _link_local(raw_address: str) -> bool:
    """Link-local (169.254.0.0/16, fe80::/10, incl. cloud metadata) is never a model
    endpoint, so it is refused even when the private-host guard is off."""
    return ipaddress.ip_address(raw_address.split("%")[0]).is_link_local


def _check_peer(connection: http.client.HTTPConnection) -> None:
    """Validate the address actually connected to (defeats DNS rebinding between
    the pre-flight check and urllib's own resolution)."""
    if connection.host.rstrip(".").lower() in _allowed_hosts():
        return
    peer = connection.sock.getpeername()[0]
    if _link_local(peer) or (_blocking_private() and _non_public(peer)):
        connection.close()
        raise EndpointNotAllowed("connected to a non-public address")


class _GuardedHTTPConnection(http.client.HTTPConnection):
    def connect(self):
        super().connect()
        _check_peer(self)


class _GuardedHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        super().connect()  # TLS (SNI + certificate) still verified against the hostname
        _check_peer(self)


class _GuardedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_GuardedHTTPConnection, req)


class _GuardedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_GuardedHTTPSConnection, req, context=self._context)


# No redirects, no environment proxies (a proxy would hide the real peer), and a
# peer-address check on every connection.
_NO_REDIRECT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), _NoRedirect, _GuardedHTTPHandler, _GuardedHTTPSHandler
)


def check_endpoint(base_url: str) -> None:
    """Server-side guard for the user-editable model endpoint.

    * Only http/https.
    * ``SEMANTIC_ALLOWED_HOSTS`` (comma-separated): when set, only these hosts.
    * ``SEMANTIC_BLOCK_PRIVATE_HOSTS=1`` (set it on any public deployment): reject
      hosts that resolve to loopback, private, link-local, reserved or unspecified
      addresses, unless the host is explicitly allow-listed (e.g. a local Ollama).
    Local single-user runs keep both unset, so Ollama/LM Studio on 127.0.0.1 work.
    """
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").rstrip(".").lower()
    if parsed.scheme not in {"http", "https"} or not host:
        raise EndpointNotAllowed("unsupported endpoint")
    try:
        literal_link_local = _link_local(host.strip("[]"))
    except ValueError:
        literal_link_local = False  # a host name: checked at connect time (_check_peer)
    if literal_link_local and host not in _allowed_hosts():
        raise EndpointNotAllowed("link-local addresses are never model endpoints")
    allowed = _allowed_hosts()
    if allowed and host not in allowed:
        raise EndpointNotAllowed("host not in SEMANTIC_ALLOWED_HOSTS")
    if _blocking_private():
        if host in allowed:
            return
        try:
            infos = socket.getaddrinfo(
                host, parsed.port or (443 if parsed.scheme == "https" else 80)
            )
        except OSError as error:
            raise EndpointNotAllowed("host does not resolve") from error
        if any(_non_public(info[4][0]) for info in infos):
            raise EndpointNotAllowed("host resolves to a non-public address")


# ---------------------------------------------------------------------- request budgets
class RequestBudget:
    """A cap on model requests, enforced before each request is sent.

    ``limit`` 0 means unlimited. With ``window_s`` the cap is a rolling window (e.g. per
    day across all visitors); without it, a plain counter (e.g. per browser session).
    Thread-safe: section analysis sends requests from worker threads.
    """

    def __init__(self, limit: int, window_s: float | None = None) -> None:
        self.limit = max(0, int(limit))
        self.window_s = window_s
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def _expire(self, now: float) -> None:
        if self.window_s is not None:
            while self._stamps and self._stamps[0] <= now - self.window_s:
                self._stamps.popleft()

    @property
    def used(self) -> int:
        with self._lock:
            self._expire(time.monotonic())
            return len(self._stamps)

    def exhausted(self) -> bool:
        return bool(self.limit) and self.used >= self.limit

    def _has_room(self, now: float) -> bool:
        self._expire(now)
        return not self.limit or len(self._stamps) < self.limit


_ACTIVE_BUDGETS: contextvars.ContextVar[tuple[RequestBudget, ...]] = contextvars.ContextVar(
    "pyxon_request_budgets", default=()
)


def set_request_budgets(*budgets: RequestBudget) -> None:
    """Budgets charged by every model request made from this context (and from worker
    threads started with ``contextvars.copy_context``). Pass nothing to clear."""
    _ACTIVE_BUDGETS.set(tuple(budgets))


def _charge_request_budgets() -> None:
    """Reserve one request in every active budget, all or nothing."""
    budgets = _ACTIVE_BUDGETS.get()
    if not budgets:
        return
    now = time.monotonic()
    locks = [budget._lock for budget in budgets]
    for lock in locks:
        lock.acquire()
    try:
        if not all(budget._has_room(now) for budget in budgets):
            raise ProviderError("budget_exhausted", "model request budget exhausted")
        for budget in budgets:
            budget._stamps.append(now)
    finally:
        for lock in reversed(locks):
            lock.release()


# ----------------------------------------------------------------------- error taxonomy
ERROR_MESSAGES_AR = {
    "not_configured": "لم يُحدَّد نموذج لغوي؛ يعمل التطبيق بالوضع الاستخراجي المحلي.",
    "invalid_api_key": "مفتاح API غير صالح أو منتهي الصلاحية. تحقق من المفتاح في الإعدادات.",
    "permission_denied": "المفتاح لا يملك صلاحية استخدام هذا النموذج أو هذه الواجهة.",
    "model_unavailable": "النموذج المحدد غير متاح لدى المزوّد أو اسمه غير صحيح.",
    "unsupported_parameter": "رفض المزوّد أحد معاملات الطلب لأنه غير مدعوم لهذا النموذج.",
    "rate_limited": "تجاوزت حد معدل الطلبات لدى المزوّد. أعد المحاولة بعد قليل.",
    "insufficient_quota": "رصيد حساب المزوّد غير كافٍ أو انتهت الحصة المتاحة.",
    "timeout": "انتهت مهلة الاتصال بالنموذج قبل وصول الرد. جرّب زيادة المهلة.",
    "context_too_long": "النص المرسل أطول من سياق النموذج المسموح.",
    "invalid_structured_response": "أعاد النموذج ردًا غير قابل للقراءة بصيغة JSON.",
    "schema_validation_failed": "رد النموذج لم يجتز التحقق من البنية أو من الأدلة.",
    "network_error": "تعذّر الوصول إلى مزوّد النموذج (مشكلة شبكة أو عنوان غير صحيح).",
    "endpoint_not_allowed": "عنوان الواجهة غير مسموح به في إعدادات هذا الخادم.",
    "budget_exhausted": "بلغ هذا العرض الحد المسموح من طلبات النموذج على حساب الخادم؛ "
    "تُستخدم الإجابة الاستخراجية المحلية.",
    "server_error": "حدث خطأ لدى مزوّد النموذج. أعد المحاولة لاحقًا.",
    "bad_request": "رفض المزوّد الطلب لأنه غير صالح.",
    "database_error": "تعذّر حفظ النتائج أو قراءتها من قاعدة البيانات.",
    "unknown": "حدث خطأ غير متوقع أثناء الاتصال بالنموذج.",
}


class ProviderError(Exception):
    """A classified model-provider failure. ``detail`` is sanitized (no key, no body text
    beyond the provider's own error code/message)."""

    def __init__(self, kind: str, detail: str = "", status: int | None = None) -> None:
        self.kind = kind if kind in ERROR_MESSAGES_AR else "unknown"
        self.status = status
        # Seconds the provider asked us to wait (HTTP Retry-After), when it said so.
        self.retry_after: float | None = None
        self.detail = _sanitize(detail)
        super().__init__(f"{self.kind}: {self.detail}")

    @property
    def message_ar(self) -> str:
        return ERROR_MESSAGES_AR[self.kind]

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "message": self.message_ar,
            "detail": self.detail,
        }


def _retry_after_seconds(headers: Any) -> float | None:
    """Parse a numeric ``Retry-After`` header (seconds), capped at 60 s; None otherwise."""
    try:
        value = float((headers or {}).get("Retry-After") or "")
    except (TypeError, ValueError):
        return None
    return min(max(value, 0.0), 60.0)


_SECRETISH = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|Bearer\s+\S+|api[_-]?key\W+\S+)", re.IGNORECASE)


def _sanitize(text: str) -> str:
    return _SECRETISH.sub("[redacted]", str(text))[:400]


def classify_http_error(status: int, body: str) -> ProviderError:
    """Map an HTTP error status and the provider's error JSON to a typed error."""
    code = message = param = ""
    try:
        error = json.loads(body or "{}").get("error") or {}
        if isinstance(error, dict):
            code = str(error.get("code") or error.get("type") or "")
            message = str(error.get("message") or "")
            param = str(error.get("param") or "")
        else:
            message = str(error)
    except (ValueError, AttributeError):
        message = body[:200]
    text = f"{code} {message}".lower()
    detail = f"HTTP {status} {code} {('param=' + param) if param else ''} {message}".strip()
    if status == 401:
        kind = "invalid_api_key"
    elif status == 403:
        kind = "permission_denied"
    elif status == 404 or "model_not_found" in text or "does not exist" in text:
        kind = "model_unavailable"
    elif status == 429:
        kind = (
            "insufficient_quota"
            if "insufficient_quota" in text or "quota" in text or "billing" in text
            else "rate_limited"
        )
    elif status == 402:
        kind = "insufficient_quota"
    elif status in {400, 422}:
        if "context_length" in text or "maximum context" in text or "too long" in text:
            kind = "context_too_long"
        elif "unsupported" in text or "not supported" in text or "unrecognized" in text:
            kind = "unsupported_parameter"
        else:
            kind = "bad_request"
    elif status >= 500:
        kind = "server_error"
    else:
        kind = "unknown"
    error = ProviderError(kind, detail, status)
    error.param = param  # type: ignore[attr-defined]
    return error


# ------------------------------------------------------------------------ usage tracking
@dataclass
class UsageRecord:
    operation: str
    model: str
    ok: bool
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    error: str | None = None


@dataclass
class UsageTracker:
    records: list[UsageRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, record: UsageRecord) -> None:
        with self._lock:
            self.records.append(record)

    def summary(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            records = list(self.records[since:])
        prompt = sum(r.prompt_tokens for r in records)
        completion = sum(r.completion_tokens for r in records)
        cached = sum(r.cached_tokens for r in records)
        return {
            "requests": len(records),
            "failed_requests": sum(not r.ok for r in records),
            "latency_ms_total": round(sum(r.latency_ms for r in records), 1),
            "latency_ms_mean": round(sum(r.latency_ms for r in records) / len(records), 1)
            if records
            else None,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_prompt_tokens": cached,
            "estimated_cost_usd": estimate_cost(prompt, completion, cached),
            "by_operation": _by_operation(records),
        }

    def __len__(self) -> int:
        return len(self.records)


def _by_operation(records: list[UsageRecord]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        item = result.setdefault(
            record.operation,
            {"requests": 0, "latency_ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0},
        )
        item["requests"] += 1
        item["latency_ms"] = round(item["latency_ms"] + record.latency_ms, 1)
        item["prompt_tokens"] += record.prompt_tokens
        item["completion_tokens"] += record.completion_tokens
    return result


def estimate_cost(prompt: int, completion: int, cached: int = 0) -> float | None:
    """USD estimate from operator-configured prices per million tokens.

    Returns ``None`` when prices are not configured: a cost is never guessed.
    """
    try:
        input_price = float(os.environ["SEMANTIC_PRICE_INPUT_PER_1M"])
        output_price = float(os.environ["SEMANTIC_PRICE_OUTPUT_PER_1M"])
    except (KeyError, ValueError):
        return None
    cached_price = float(os.getenv("SEMANTIC_PRICE_CACHED_INPUT_PER_1M", str(input_price)))
    uncached = max(prompt - cached, 0)
    return round(
        (uncached * input_price + cached * cached_price + completion * output_price) / 1_000_000,
        6,
    )


# --------------------------------------------------------------------------------- client
class LLMClient:
    """Minimal OpenAI-compatible ``/chat/completions`` client."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout_seconds: int,
        requester: Callable[..., Any] | None = None,
        usage: UsageTracker | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.requester = requester or _NO_REDIRECT_OPENER.open
        self.usage = usage if usage is not None else UsageTracker()
        # Parameters the provider rejected once; they are not sent again.
        self.dropped_parameters: set[str] = set()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        _charge_request_budgets()  # before any network I/O: a refused request costs nothing
        try:
            check_endpoint(self.base_url)
            with self.requester(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
        except EndpointNotAllowed as error:
            raise ProviderError("endpoint_not_allowed", str(error)) from error
        except urllib.error.HTTPError as error:
            try:
                body = error.read().decode("utf-8", "replace")
            except Exception:  # noqa: BLE001 - body is optional diagnostic data
                body = ""
            classified = classify_http_error(error.code, body)
            classified.retry_after = _retry_after_seconds(error.headers)
            raise classified from error
        except TimeoutError as error:
            raise ProviderError("timeout", f"no response within {timeout:.0f}s") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                raise ProviderError("timeout", f"no response within {timeout:.0f}s") from error
            raise ProviderError("network_error", str(error.reason)) from error
        except OSError as error:
            raise ProviderError("network_error", type(error).__name__) from error
        try:
            return json.loads(raw)
        except ValueError as error:
            raise ProviderError("invalid_structured_response", "non-JSON HTTP body") from error

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        operation: str,
        json_mode: bool = True,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
        temperature: float | None = 0.1,
    ) -> tuple[str, dict[str, Any]]:
        """Return (content, usage). Retries once without a parameter the provider
        reports as unsupported, so model families with fixed temperature or without
        ``response_format`` still work; the drop is recorded and reported."""
        if not self.model:
            raise ProviderError("not_configured")
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if max_output_tokens:
            payload["max_completion_tokens"] = max_output_tokens
        for name in self.dropped_parameters:
            payload.pop(name, None)
        for attempt in range(3):
            started = time.perf_counter()
            try:
                result = self._post(payload, timeout=timeout or self.timeout_seconds)
            except ProviderError as error:
                elapsed = (time.perf_counter() - started) * 1000
                self.usage.add(UsageRecord(operation, self.model, False, elapsed, error=error.kind))
                LOGGER.warning("LLM %s failed: %s", operation, error)
                droppable = getattr(error, "param", "") or ""
                if error.kind == "unsupported_parameter" and attempt < 2:
                    name = droppable or next(
                        (key for key in ("temperature", "response_format") if key in payload),
                        "",
                    )
                    if name in payload and name not in {"model", "messages"}:
                        payload.pop(name)
                        self.dropped_parameters.add(name)
                        continue
                raise
            elapsed = (time.perf_counter() - started) * 1000
            usage = result.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            self.usage.add(
                UsageRecord(
                    operation,
                    self.model,
                    True,
                    elapsed,
                    int(usage.get("prompt_tokens") or 0),
                    int(usage.get("completion_tokens") or 0),
                    int(cached),
                )
            )
            try:
                choice = result["choices"][0]
                content = choice["message"]["content"]
            except (KeyError, IndexError, TypeError) as error:
                raise ProviderError(
                    "invalid_structured_response", "response has no choices/message"
                ) from error
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            info = {
                "latency_ms": round(elapsed, 1),
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
            }
            if choice.get("finish_reason") == "length" and json_mode:
                raise ProviderError(
                    "invalid_structured_response", "output truncated at the token limit"
                )
            return str(content or ""), info
        raise ProviderError("unknown", "retries exhausted")

    def chat_json(self, messages: list[dict[str, str]], *, operation: str, **kwargs) -> dict:
        content, _ = self.chat(messages, operation=operation, **kwargs)
        try:
            data = json.loads(_FENCE.sub("", content).strip())
        except ValueError as error:
            raise ProviderError("invalid_structured_response", "content is not JSON") from error
        if not isinstance(data, dict):
            raise ProviderError("invalid_structured_response", "JSON root is not an object")
        return data

    def health_check(self) -> dict[str, Any]:
        """A real (tiny) chat completion: proves key, model, parameters and JSON mode."""
        started = time.perf_counter()
        try:
            data = self.chat_json(
                [
                    {"role": "system", "content": 'Reply with the JSON object {"ok": true}.'},
                    {"role": "user", "content": "ping"},
                ],
                operation="health_check",
                timeout=min(30, self.timeout_seconds),
            )
        except ProviderError as error:
            return {
                "ok": False,
                "model": self.model,
                "base_url": self.base_url,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "error": error.as_dict(),
            }
        return {
            "ok": bool(data.get("ok", True)),
            "model": self.model,
            "base_url": self.base_url,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "json_mode": "response_format" not in self.dropped_parameters,
            "dropped_parameters": sorted(self.dropped_parameters),
            "usage": asdict(self.usage.records[-1]) if self.usage.records else None,
        }
