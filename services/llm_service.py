# In plain words: this file is the one place where ScamSentry talks to an AI model. It sends a prompt and
# expects a JSON reply. If ANTHROPIC_API_KEY is set it uses Claude; otherwise it uses the You.com Inference
# Router (You.com's service for running AI models).
# Callers: agents/input_agent.py (extra entity extraction) and agents/risk_agent.py (the written summary) call
# LLMService.generate_json(); app.py reads the model name and blocked_status() for its status display.
# The model gets only the text we send (no tools, no web search). Any failure returns None instead of
# crashing, so the app falls back to its rule-based logic and works without AI. API keys are hidden in any
# error text.

"""LLM access layer — Claude (Anthropic) or the You.com Inference Router.

Provider choice (config.Settings.llm_provider):
  • ANTHROPIC_API_KEY set → Claude via the Anthropic Messages API (official `anthropic` SDK)
  • otherwise             → You.com Inference Router, POST https://api.you.com/v1/chat/completions
Both are called WITHOUT tools, so they are pure model calls (no web search) — the content we send is the only input.
Every call returns None on failure so callers can fall back to deterministic logic.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from typing import Optional

import requests

# The Anthropic package is only needed for Claude; if it is not installed, the app still starts without it.
try:
    import anthropic
except ImportError:  # pragma: no cover - in requirements; only needed when ANTHROPIC_API_KEY is set
    anthropic = None

from config import settings
from utils.helpers import redact

log = logging.getLogger("scamsentry.llm")

# Cheapest-first preference when the configured model isn't available on this account
# (You.com "Models & Pricing", USD per 1M tokens in/out; all list structured output).
CHEAP_MODEL_PREFERENCE = [
    "mercury-3",            # $0.10 / $0.35
    "beam-501b-a23b",       # $0.125 / $0.40
    "qwen3.8-flash",        # $0.139 / $0.435
    "glm-5.3-flash",        # $0.145 / $0.484
    "muse-ember-1.0",       # $0.10 / $0.50
    "gpt-oss-120b",         # $0.097 / $0.727
    "deepseek-v4.1-flash",  # $0.30 / $1.20
]
# Request settings that not every router model accepts. If the router rejects one, _chat() resends the
# request without all of them.
OPTIONAL_PARAMS = ("response_format", "reasoning_effort", "temperature", "max_tokens")

# Shared by every user of this server process. The lock stops two threads from switching model or creating
# the Claude client at the same moment.
_MODEL_LOCK = threading.Lock()
_RESOLVED_MODEL: Optional[str] = None  # set if the configured model is unavailable and we auto-pick one

# Account-level refusals that no model switch can fix. Once seen, later calls in this server process are skipped
# (no wasted round trips); restart the app after the account or network situation changes.
REGION_BLOCKED = ("The You.com Inference Router is not available in your region, so ScamSentry used rule-based "
                  "extraction and a template summary. You.com Search and Answer are not affected.")
CREDITS_REQUIRED = ("The You.com Inference Router needs purchased API credits on this key, so ScamSentry used "
                    "rule-based extraction and a template summary. You.com Search and Answer are not affected.")
# Filled in by _remember_block() after a region or credit refusal; None means no refusal has been seen.
_BLOCK_REASON: Optional[str] = None
_BLOCK_SHORT: Optional[str] = None  # short label for status displays


# Claude models that accept server-side refusal fallbacks (beta). On a safety decline the API re-runs the request on
# a suitable fallback model inside the same call. Other models (e.g. claude-haiku-5-5) reject the parameter.
CLAUDE_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_CLAUDE_CLIENT = None


def _claude_client():
    """One shared Anthropic client per process (reuses connections)."""
    global _CLAUDE_CLIENT
    if anthropic is None:
        raise RuntimeError("The 'anthropic' package is not installed — run: pip install -r requirements.txt")
    with _MODEL_LOCK:
        # Created once, on first use. The timeout comes from SCAMSENTRY_LLM_TIMEOUT, and max_retries=1 lets the
        # SDK retry once by itself after a temporary error (such as a dropped connection).
        if _CLAUDE_CLIENT is None:
            _CLAUDE_CLIENT = anthropic.Anthropic(api_key=settings.anthropic_api_key,
                                                 timeout=settings.llm_timeout, max_retries=1)
        return _CLAUDE_CLIENT


class RouterUnavailable(RuntimeError):
    """The router refused this account or region — retrying with another model will not help."""


# app.py uses this to explain in its status display why AI is not being used.
def blocked_status() -> Optional[str]:
    """Short status label if the router has refused this account/region in this process, else None."""
    return _BLOCK_SHORT


# Remembers a router refusal for the rest of this process, so later calls skip the router (see
# generate_json).
def _remember_block(reason: str, short: str) -> None:
    global _BLOCK_REASON, _BLOCK_SHORT
    _BLOCK_REASON, _BLOCK_SHORT = reason, short
    log.warning("You.com Inference Router unavailable for this account/region: %s", short)


# Checks a router reply for refusals that no retry or model switch can fix: HTTP 403 mentioning "region"
# (not available where this app runs), or HTTP 402 / a budget or credits message (no paid credits on this
# key). Returns (full message, short label), or None for any other reply.
def _account_block(resp: requests.Response) -> Optional[tuple[str, str]]:
    text = resp.text.lower()
    if resp.status_code == 403 and "region" in text:
        return REGION_BLOCKED, "Not available in your region"
    if resp.status_code == 402 or "budget_exceeded" in text or "purchased api credits" in text:
        return CREDITS_REQUIRED, "Needs purchased credits"
    return None


def parse_json_loose(text: str) -> Optional[dict]:
    """Parse JSON from an LLM reply, tolerating code fences, <think> blocks and surrounding prose."""
    if not text:
        return None
    # Remove any <think>...</think> reasoning block, then any ``` code fence (with or without "json") around it.
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip(), flags=re.I | re.M)
    # Try the whole cleaned text first, then only the part from the first "{" to the last "}" (this drops any
    # prose around it). Only a JSON object is accepted, not a list or a single value.
    for candidate in (cleaned, cleaned[cleaned.find("{"): cleaned.rfind("}") + 1]):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            continue
    return None


# The router expects the key as a Bearer token (Search and Answer use an X-API-Key header instead).
def _headers() -> dict:
    return {"Authorization": f"Bearer {settings.you_api_key}", "Content-Type": "application/json"}


def list_models() -> list[str]:
    """GET /v1/models — models available to this account (text output only)."""
    resp = requests.get(settings.YOU_MODELS_URL, headers=_headers(), timeout=settings.http_timeout)
    resp.raise_for_status()
    # Keep only models that can reply with text. A model that lists no output types is assumed to give text.
    models = []
    for item in resp.json().get("data", []):
        outputs = (item.get("capabilities") or {}).get("output") or ["text"]
        if "text" in outputs and item.get("id"):
            models.append(item["id"])
    return models


# The object the agents use. After a call, `last_error` says why AI was not used (if it failed) and
# `used_provider` names the provider and model that answered, so the case file can say where AI text came from.
class LLMService:
    def __init__(self) -> None:
        self.last_error: Optional[str] = None
        self.used_provider: Optional[str] = None

    # Read-only facts: which provider is in use, whether any AI is configured, the model name (or the one
    # picked automatically when the configured model was unavailable), and a short label for status displays.
    @property
    def is_claude(self) -> bool:
        return settings.llm_provider == "anthropic"

    @property
    def provider(self) -> str:
        return "Anthropic Claude" if self.is_claude else "You.com Inference Router"

    @property
    def available(self) -> bool:
        return settings.llm_available

    @property
    def model(self) -> str:
        if self.is_claude:
            return settings.anthropic_model
        return _RESOLVED_MODEL or settings.you_model

    @property
    def label(self) -> str:
        if not self.available:
            return "Not configured"
        if self.is_claude:
            return f"Claude · {self.model}"
        if _BLOCK_SHORT:
            return f"You.com · {_BLOCK_SHORT.lower()} (rule-based fallback)"
        return f"You.com · {self.model}"

    # ------------------------------------------------------------------ #
    # Main entry point. Sends a system prompt and a user message and returns the reply parsed into a dict, or
    # None. On None, `last_error` explains why, and the caller uses its rule-based result instead.
    def generate_json(self, system: str, user: str, temperature: float = 0.1) -> Optional[dict]:
        if not self.available:
            self.last_error = "No ANTHROPIC_API_KEY or YDC_API_KEY configured."
            return None
        if not self.is_claude and _BLOCK_REASON:  # known account/region refusal — skip the round trip
            self.last_error = _BLOCK_REASON
            return None
        name = "Claude" if self.is_claude else "You.com"
        try:
            raw = self._claude(system, user) if self.is_claude else self._chat(system, user, temperature)
            data = parse_json_loose(raw)
            if data is not None:
                self.used_provider = f"{name} {self.model}"
                self.last_error = None
                return data
            self.last_error = f"{name} model returned a malformed (non-JSON) response."
        except RouterUnavailable as exc:
            self.last_error = str(exc)
        except Exception as exc:  # network, HTTP, schema — never crash the pipeline
            # redact() replaces any API key in the error text with *** before it is stored or logged.
            self.last_error = f"{self.provider} failed: {redact(str(exc), settings.secret_values())[:220]}"
        log.warning("%s", self.last_error)
        return None

    # ------------------------------------------------------------------ #
    def _claude(self, system: str, user: str) -> str:
        """Anthropic Messages API. Claude 5-family models reject `temperature`, so it is not sent; effort is kept
        low because extraction and a short summary don't need deep reasoning."""
        params = dict(
            model=self.model,
            max_tokens=16000,  # thinking tokens count against this, so leave headroom
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},
        )
        client = _claude_client()
        # Models listed in CLAUDE_FALLBACK_MODELS use the beta endpoint, so a safety decline can be re-run on a
        # fallback model within the same call. Other models use the normal endpoint.
        try:
            if self.model in CLAUDE_FALLBACK_MODELS:
                resp = client.beta.messages.create(**params, betas=[CLAUDE_FALLBACK_BETA], fallbacks="default")
            else:
                resp = client.messages.create(**params)
        # Turn each SDK error into one short, readable message. "from None" leaves out the original error chain.
        except anthropic.AuthenticationError:
            raise RuntimeError("ANTHROPIC_API_KEY was rejected (HTTP 401) — check the key in .env.") from None
        except anthropic.PermissionDeniedError as exc:
            raise RuntimeError(f"HTTP 403: {exc.message}") from None
        except anthropic.NotFoundError:
            raise RuntimeError(f"Model '{self.model}' not found — check ANTHROPIC_MODEL in .env.") from None
        except anthropic.RateLimitError:
            raise RuntimeError("HTTP 429: Claude rate limit reached — try again shortly.") from None
        except anthropic.APIStatusError as exc:
            raise RuntimeError(f"HTTP {exc.status_code}: {exc.message}") from None
        except anthropic.APIConnectionError as exc:
            raise RuntimeError(f"Could not reach the Anthropic API ({type(exc).__name__}).") from None
        # A safety refusal or a reply cut off at the token limit counts as a failure, not as a usable answer.
        if resp.stop_reason == "refusal":
            raise RuntimeError("Claude declined this request (safety refusal).")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("Claude reply was cut off at max_tokens.")
        # Join the text parts of the reply; other kinds of content blocks are skipped.
        return "".join(b.text for b in resp.content if b.type == "text")

    # ------------------------------------------------------------------ #
    # Calls the You.com Inference Router (a chat-completions style API) and returns the reply text. It makes
    # up to three requests: the first try, one without the optional settings, and one with another model.
    def _chat(self, system: str, user: str, temperature: float) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            # Reasoning tokens count against the output limit, so leave headroom and keep reasoning light.
            "max_tokens": 4096,
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
        }
        resp = self._post(payload)
        # Region or credit refusal: remember it so later calls skip the router, and stop here.
        block = _account_block(resp)
        if block:
            _remember_block(*block)
            raise RouterUnavailable(block[0])
        # Retry 1: the error mentions an optional setting, so resend a minimal request without any of them.
        if resp.status_code == 400 and any(k in resp.text for k in OPTIONAL_PARAMS):
            for key in OPTIONAL_PARAMS:  # models differ in what they accept — fall back to a minimal request
                payload.pop(key, None)
            resp = self._post(payload)
        # Retry 2: the error is about the model (for example, not available on this account), so switch to
        # another model from the account's model list and try once more.
        if resp.status_code in (400, 403, 404) and "model" in resp.text.lower() and self._switch_model():
            payload["model"] = self.model
            resp = self._post(payload)
        # Anything still not OK becomes an error with a short message taken from the reply.
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {_error_message(resp)}")
        message = resp.json()["choices"][0]["message"]
        return message.get("content") or ""

    # One request to the router, using the SCAMSENTRY_LLM_TIMEOUT timeout.
    def _post(self, payload: dict) -> requests.Response:
        return requests.post(settings.YOU_CHAT_URL, headers=_headers(), json=payload, timeout=settings.llm_timeout)

    def _switch_model(self) -> bool:
        """If the configured model isn't available on this account, pick one from GET /v1/models."""
        global _RESOLVED_MODEL
        with _MODEL_LOCK:
            try:
                models = list_models()
            except Exception as exc:
                log.warning("Could not list You.com models: %s", type(exc).__name__)
                return False
            # Preference order: the models in CHEAP_MODEL_PREFERENCE (in that order), then any other model on the
            # account. The model currently in use is left out.
            candidates = [m for m in CHEAP_MODEL_PREFERENCE if m in models and m != self.model]
            candidates += [m for m in models if m != self.model and m not in candidates]
            if not candidates:
                return False
            # Stored for the whole process, so later calls go straight to this model.
            _RESOLVED_MODEL = candidates[0]  # cheapest known model available on this account
            log.warning("Model '%s' unavailable; using '%s' from /v1/models", settings.you_model, _RESOLVED_MODEL)
            return True


# Pulls a short error message (up to 200 characters) out of a router reply, whether it is JSON or plain text.
def _error_message(resp: requests.Response) -> str:
    try:
        err = resp.json().get("error", {})
        return str(err.get("message", err))[:200] if isinstance(err, dict) else str(err)[:200]
    except ValueError:
        return resp.text[:200]
