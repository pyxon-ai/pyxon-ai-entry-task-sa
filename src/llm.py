"""
llm.py
Reference implementations of the `generate_fn` hook RagQueryEngine expects.

Two providers, both real and working, not just one hardcoded choice:
  - Anthropic (Claude) -- no free tier, needs billing set up first.
  - Gemini (Google AI Studio) -- genuinely free tier, no credit card
    at all, just a Google account. The practical default if billing
    isn't set up yet.

get_default_generate_fn() picks whichever one is actually configured
via environment variables, so the demo works with either.
"""

from __future__ import annotations

import os
from typing import Callable, Optional


def make_anthropic_generate_fn(
    model: str = "claude-sonnet-5",
    api_key: Optional[str] = None,
    max_tokens: int = 1024,
) -> Callable[[str], str]:
    """Returns a generate_fn: str -> str backed by the Anthropic API.

    Reads the key from the ANTHROPIC_API_KEY environment variable if
    `api_key` isn't passed explicitly. Raises immediately (rather than
    on first use) if no key is available anywhere, so a misconfigured
    deployment fails loudly instead of erroring on a user's first query.
    """
    from anthropic import Anthropic

    resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "No Anthropic API key found. Pass api_key=... or set the "
            "ANTHROPIC_API_KEY environment variable."
        )

    client = Anthropic(api_key=resolved_key)

    def generate(prompt: str) -> str:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    return generate


def make_gemini_generate_fn(
    model: str = "gemini-3.6-flash",
    api_key: Optional[str] = None,
    max_tokens: int = 1024,
) -> Callable[[str], str]:
    """Returns a generate_fn: str -> str backed by Google's Gemini API.

    Included specifically because Gemini's free tier (via Google AI
    Studio) requires no credit card, unlike the Anthropic API -- a real
    option if billing isn't available yet. Reads the key from
    GEMINI_API_KEY or GOOGLE_API_KEY if not passed explicitly.
    """
    from google import genai
    from google.genai import types

    resolved_key = (
        api_key
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )
    if not resolved_key:
        raise RuntimeError(
            "No Gemini API key found. Pass api_key=... or set the "
            "GEMINI_API_KEY environment variable (free, no credit card, "
            "via Google AI Studio)."
        )

    client = genai.Client(api_key=resolved_key)

    def generate(prompt: str) -> str:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=max_tokens),
        )
        return response.text

    return generate


def make_groq_generate_fn(
    model: str = "llama-3.3-70b-versatile",
    api_key: Optional[str] = None,
    max_tokens: int = 1024,
) -> Callable[[str], str]:
    """Returns a generate_fn: str -> str backed by Groq's free API.

    Included as a third option because Gemini's new "AQ." key format has
    a currently unresolved, widely-reported authentication bug on
    Google's own backend (ACCESS_TOKEN_TYPE_UNSUPPORTED) that affects
    many newly-created accounts. Groq is also free with no credit card
    and, as of this writing, working reliably. Get a key at
    console.groq.com -- no card required.
    """
    from groq import Groq

    resolved_key = api_key or os.environ.get("GROQ_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "No Groq API key found. Pass api_key=... or set the "
            "GROQ_API_KEY environment variable (free, no credit card, "
            "via console.groq.com)."
        )

    client = Groq(api_key=resolved_key)

    def generate(prompt: str) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    return generate


def is_llm_configured() -> bool:
    return bool(
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GROQ_API_KEY")
    )


def get_default_generate_fn() -> Optional[Callable[[str], str]]:
    """Picks whichever provider is actually configured. Groq is checked
    first: it's free with no credit card, and unlike Gemini's newer key
    format, it isn't currently hitting a provider-side auth bug."""
    if os.environ.get("GROQ_API_KEY"):
        return make_groq_generate_fn()
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return make_gemini_generate_fn()
    if os.environ.get("ANTHROPIC_API_KEY"):
        return make_anthropic_generate_fn()
    return None
