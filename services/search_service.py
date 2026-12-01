# In plain words: this file collects web evidence from You.com. search() runs one web search and returns a
# tidy list of results (title, link, snippet); answer() asks the You.com Answer API for a short AI-written
# brief plus the web pages it cites. agents/investigation_agent.py calls both, running several searches at
# once in threads. A failure never stops the investigation: every call also returns a log entry (ok,
# no_results, skipped or error) that the case file shows. Results are cached in memory for an hour, so
# repeating a query does not use API credits again. API keys are hidden in any error text. Nothing here
# opens the links the user submitted.

"""You.com web intelligence layer.

• You.com Search API  — POST https://ydc-index.io/v1/search   (X-API-Key)   → raw web/news results
• You.com Answer API  — POST https://api.you.com/v1/answer    (X-API-Key)   → cited AI answer

Returns only what You.com returned — results are never fabricated. Every call is logged with a status so the
UI can show exactly which searches ran, failed, or were skipped.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import requests

from config import settings
from schemas import SearchQueryLog
from utils.helpers import redact, safe_http_url, utc_now_iso

log = logging.getLogger("scamsentry.search")

# In-memory cache shared by everyone using this server process. Key: ("search" or "answer", query text).
# Value: (time it was saved, result).
_CACHE: dict[tuple[str, str], tuple[float, object]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_TTL = 60 * 60  # avoid burning API credits when re-running the same demo
_CACHE_MAX_ENTRIES = 500  # bounded: the oldest entry is evicted first


# Returns the cached result if it is less than an hour old, otherwise None. Old entries are ignored here,
# not deleted.
def _cache_get(key: tuple[str, str]):
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    return hit[1] if hit and time.time() - hit[0] < _CACHE_TTL else None


# Saves a result. If the cache grows past 500 entries, the oldest ones are removed first.
def _cache_put(key: tuple[str, str], value) -> None:
    with _CACHE_LOCK:
        _CACHE.pop(key, None)  # re-insert so dict order stays oldest-first
        _CACHE[key] = (time.time(), value)
        while len(_CACHE) > _CACHE_MAX_ENTRIES:
            del _CACHE[next(iter(_CACHE))]


# Search and Answer take the API key in an X-API-Key header.
def _headers() -> dict:
    return {"X-API-Key": settings.you_api_key, "Content-Type": "application/json"}


# Turns a failed reply into a short message: plain wording for key and credit problems (401, 402, 403),
# otherwise the status code and up to 160 characters of the error.
def _http_error(resp: requests.Response) -> str:
    if resp.status_code == 401:
        return "HTTP 401: invalid You.com API key."
    if resp.status_code == 402:
        return "HTTP 402: You.com API credits exhausted — top up at you.com/platform."
    if resp.status_code == 403:
        return "HTTP 403: this You.com key does not have access to this API."
    try:
        body = resp.json()
        msg = body.get("message") or body.get("error") or body.get("detail") or body
    except ValueError:
        msg = resp.text
    return f"HTTP {resp.status_code}: {str(msg)[:160]}"


# The object the investigation agent uses. `provider` is None when no You.com key is set or search is
# turned off; every search is then logged as "skipped" and the case continues without web evidence.
class SearchService:
    def __init__(self) -> None:
        self.provider: Optional[str] = settings.search_provider

    @property
    def available(self) -> bool:
        return self.provider is not None

    @property
    def answer_available(self) -> bool:
        return settings.answer_available

    # ------------------------------------------------------------------ #
    # Search API
    # ------------------------------------------------------------------ #
    # Runs one web search. Always returns (results, log entry) and never raises, so a failed query only leaves
    # a gap in the evidence.
    def search(self, query: str, purpose: str, num: int | None = None) -> tuple[list[dict], SearchQueryLog]:
        num = num or settings.results_per_query
        if not self.provider:
            return [], SearchQueryLog(query=query, purpose=purpose, provider="—", status="skipped",
                                      message="No YDC_API_KEY configured.", executed_at=utc_now_iso())
        # A recent identical query is answered from the cache. An empty list is a valid cached "no results".
        cached = _cache_get(("search", query))
        if cached is not None:
            return cached, SearchQueryLog(query=query, purpose=purpose, provider=self.provider,
                                          status="ok" if cached else "no_results", result_count=len(cached),
                                          message="Served from 1-hour cache.", executed_at=utc_now_iso())
        try:
            results = self._you_search(query, num)
            _cache_put(("search", query), results)
            return results, SearchQueryLog(query=query, purpose=purpose, provider=self.provider,
                                           status="ok" if results else "no_results", result_count=len(results),
                                           executed_at=utc_now_iso())
        except Exception as exc:
            # Hide any API key in the error before it is logged or shown in the case file.
            msg = redact(str(exc), settings.secret_values())[:200]
            log.warning("You.com search failed: %s", msg)
            return [], SearchQueryLog(query=query, purpose=purpose, provider=self.provider, status="error",
                                      message=msg, executed_at=utc_now_iso())

    # The actual HTTP call to the Search API, then the results are cleaned into simple dicts.
    def _you_search(self, query: str, num: int) -> list[dict]:
        body = {"query": query, "count": num, "safesearch": "moderate"}
        resp = requests.post(settings.YOU_SEARCH_URL, headers=_headers(), json=body, timeout=settings.http_timeout)
        # If the POST form is refused (404 or 405), the same search is sent once more as a GET request.
        if resp.status_code in (404, 405):  # GET form is still served
            resp = requests.get(settings.YOU_SEARCH_URL, headers={"X-API-Key": settings.you_api_key},
                                params={"query": query, "count": num}, timeout=settings.http_timeout)
        if resp.status_code != 200:
            raise RuntimeError(_http_error(resp))
        data = resp.json()
        # Web and news results are combined. An older reply format used a flat "hits" list instead.
        results = data.get("results") or {}
        items = (results.get("web") or []) + (results.get("news") or []) if isinstance(results, dict) else []
        items = items or data.get("hits") or []  # legacy response shape
        # Keep only http(s) links, skip repeated URLs, merge extra snippet text into one snippet (up to 600
        # characters) and stop after `num` results.
        out, seen = [], set()
        for item in items:
            url = safe_http_url(item.get("url", ""))
            if not url or url in seen:
                continue
            seen.add(url)
            snippets = item.get("snippets") or (item.get("contents") or {}).get("highlights") or []
            snippet = item.get("description") or ""
            if snippets:
                extra = " ".join(s for s in snippets if s and s not in snippet)
                snippet = f"{snippet} {extra}".strip()
            out.append({"title": (item.get("title") or url).strip(), "url": url, "snippet": snippet[:600],
                        "published": item.get("page_age") or "", "provider": "You.com Search"})
            if len(out) >= num:
                break
        return out

    # ------------------------------------------------------------------ #
    # Answer API
    # ------------------------------------------------------------------ #
    # Asks the Answer API for a short brief with citations. Like search(), problems are recorded in the log
    # entry instead of being raised.
    def answer(self, query: str) -> tuple[Optional[dict], SearchQueryLog]:
        """Returns {"answer": str, "citations": [{"url","title","excerpts"}]} or None."""
        query = query.strip()[:400]  # Answer API limit
        log_entry = SearchQueryLog(query=query, purpose="You.com Answer brief", provider="You.com Answer",
                                   status="skipped", executed_at=utc_now_iso())
        if not self.answer_available:
            log_entry.message = "No YDC_API_KEY configured."
            return None, log_entry
        # Same 1-hour cache as search(), stored under a separate "answer" key.
        cached = _cache_get(("answer", query))
        if cached is not None:
            log_entry.status, log_entry.result_count, log_entry.message = "ok", len(cached["citations"]), "Served from 1-hour cache."
            return cached, log_entry
        try:
            # The Answer call's timeout is at least 30 seconds (or SCAMSENTRY_HTTP_TIMEOUT if that is higher).
            resp = requests.post(settings.YOU_ANSWER_URL, headers=_headers(), json={"query": query},
                                 timeout=max(settings.http_timeout, 30))
            if resp.status_code != 200:
                raise RuntimeError(_http_error(resp))
            data = resp.json()
            # Map each result URL to its page title, so each citation can show a title.
            titles = {}
            for item in ((data.get("results") or {}).get("web") or []):
                if item.get("url"):
                    titles[item["url"]] = item.get("title") or ""
            # A citation may be a plain URL or an object. Only http(s) links are kept, with any text excerpts.
            citations = []
            for c in data.get("citations") or []:
                src = c.get("source") if isinstance(c, dict) else c
                if isinstance(src, dict):  # tolerate an object form
                    src = src.get("url") or src.get("source")
                url = safe_http_url(str(src or ""))
                if url:
                    excerpts = [e for e in (c.get("excerpts") or []) if isinstance(e, str)] if isinstance(c, dict) else []
                    citations.append({"url": url, "title": titles.get(url, ""), "excerpts": excerpts})
            result = {"answer": str(data.get("answer") or "").strip(), "citations": citations}
            # An empty answer counts as "no results" and is not cached.
            if not result["answer"]:
                log_entry.status, log_entry.message = "no_results", "You.com returned an empty answer."
                return None, log_entry
            _cache_put(("answer", query), result)
            log_entry.status, log_entry.result_count = "ok", len(citations)
            return result, log_entry
        except Exception as exc:
            log_entry.status = "error"
            log_entry.message = redact(str(exc), settings.secret_values())[:200]
            log.warning("You.com answer failed: %s", log_entry.message)
            return None, log_entry
