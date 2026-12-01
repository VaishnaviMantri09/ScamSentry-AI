# In plain words: this file holds every setting the app uses, in one place. It reads API keys, on/off switches,
# time limits and file paths from environment variables or a local .env file, so no secret is written in the code.
# Other modules (for example app.py, the database code and the services) import the single `settings` object
# created at the bottom of this file, and app.py calls setup_logging() from here.
# Settings are read once, when the app starts. A bad value (for example a timeout of "abc") stops the app at startup
# with a ConfigError that names the variable, instead of causing strange behaviour later.
# Every outside service is optional: with no API keys set, the app still runs, just without live web search or AI.

"""Central configuration. All secrets come from environment variables / .env, never from source code.

External services (all optional):
  • You.com Search API        live web evidence            https://ydc-index.io/v1/search
  • You.com Answer API        cited AI web brief           https://api.you.com/v1/answer
  • You.com Inference Router  LLM extraction and summary   https://api.you.com/v1/chat/completions
  • Anthropic Claude          LLM extraction and summary   (used instead of the router when ANTHROPIC_API_KEY is set)
  • rdap.org                  domain registration data
One You.com key (YDC_API_KEY) powers the three You.com APIs.

Settings are read once, at import. Invalid values raise ConfigError with the variable name, so a typo in .env fails
at startup with a clear message instead of misbehaving later.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv is in requirements, but stay resilient
    load_dotenv = None

# BASE_DIR is the project folder (where this file lives). If python-dotenv is installed, the optional .env file there
# is loaded. override=False means a variable already set in the real environment wins over the same name in .env.
BASE_DIR = Path(__file__).resolve().parent
if load_dotenv:
    load_dotenv(BASE_DIR / ".env", override=False)

# The values allowed for SCAMSENTRY_LOG_LEVEL, and a name tag that lets setup_logging() recognise its own handler.
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_LOG_HANDLER_NAME = "scamsentry-stderr"


class ConfigError(ValueError):
    """A configuration value in the environment or .env is invalid."""


# The small readers below turn the raw text of an environment variable into a typed value. In every one of them a
# missing or blank variable simply means "use the default". _env reads a variable and trims surrounding spaces.
def _env(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    return value.strip() if isinstance(value, str) else default


# An on/off switch. Only 0, false, off, no or disabled (in any capitals) turn it off; any other value turns it on.
def _flag(name: str, default: bool) -> bool:
    raw = _env(name, "")
    if not raw:
        return default
    return raw.lower() not in {"0", "false", "off", "no", "disabled"}


# A number that must lie between `low` and `high` (both allowed). Text that is not a number, or a number outside
# that range, raises ConfigError naming the variable, so the app stops at startup with a clear message.
def _number(name: str, default: float, low: float, high: float) -> float:
    raw = _env(name, "")
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from None
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low:g} and {high:g}, got {raw!r}.")
    return value


# A file path. "~" means the user's home folder. A relative path is taken relative to the project folder, not to
# the folder the app happened to be started from.
def _path(name: str, default: Path) -> Path:
    raw = _env(name, "")
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else BASE_DIR / path


# One value from a fixed list. Capitals do not matter (the value is upper-cased first); anything not on the list
# raises ConfigError.
def _choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = (_env(name) or default).upper()
    if value not in allowed:
        raise ConfigError(f"{name} must be one of {', '.join(allowed)}, got {value!r}.")
    return value


# The settings object itself. Values written directly on the class (name, version, API addresses) are fixed in the
# code. Values set in __init__ come from the environment or .env, each with a default.
class Settings:
    APP_NAME = "ScamSentry AI"
    TAGLINE = "Investigate. Connect. Protect."
    VERSION = "0.2.0-hackathon (You.com edition)"

    # You.com endpoints
    YOU_SEARCH_URL = "https://ydc-index.io/v1/search"
    YOU_ANSWER_URL = "https://api.you.com/v1/answer"
    YOU_CHAT_URL = "https://api.you.com/v1/chat/completions"
    YOU_MODELS_URL = "https://api.you.com/v1/models"
    RDAP_URL = "https://rdap.org/domain/"

    def __init__(self) -> None:
        # One You.com key for everything. YDC_API_KEY is You.com's canonical variable name.
        # YOU_API_KEY and YOUCOM_API_KEY are accepted too; the first one that is set is used.
        self.you_api_key = _env("YDC_API_KEY") or _env("YOU_API_KEY") or _env("YOUCOM_API_KEY")
        # LLM model served by the You.com Inference Router (see GET /v1/models for models on your account).
        # Default: mercury-3, the cheapest model with structured output ($0.10 in / $0.35 out per 1M tokens).
        self.you_model = _env("YOU_MODEL") or "mercury-3"
        # Optional Claude (Anthropic) key. When set, Claude handles extraction and the summary instead of the router.
        self.anthropic_api_key = _env("ANTHROPIC_API_KEY")
        self.anthropic_model = _env("ANTHROPIC_MODEL") or "claude-opus-5-5"
        # Feature switches
        # All on by default. Each one can be turned off (for example YOU_SEARCH=off) even when a key is set.
        # YOU_LLM=off switches AI models off completely, Claude included (see llm_provider below).
        self.you_search_enabled = _flag("YOU_SEARCH", True)
        self.you_answer_enabled = _flag("YOU_ANSWER", True)
        self.you_llm_enabled = _flag("YOU_LLM", True)

        # --- Behaviour ---
        # Whether finished cases are saved to local history, whether domains are looked up in the public RDAP
        # registry (domain registration records), and where the SQLite history file lives.
        self.history_enabled = _flag("SCAMSENTRY_HISTORY", True)
        self.rdap_enabled = _flag("SCAMSENTRY_RDAP", True)
        self.db_path = _path("SCAMSENTRY_DB_PATH", BASE_DIR / "data" / "scamsentry.db")
        # How many seconds to wait for a web request (1 to 120, default 15) and for an AI model reply
        # (1 to 300, default 45).
        self.http_timeout = _number("SCAMSENTRY_HTTP_TIMEOUT", 15, 1, 120)
        self.llm_timeout = _number("SCAMSENTRY_LLM_TIMEOUT", 45, 1, 300)
        # Investigations per minute; 0 disables a limit. Every investigation can make up to ~13 paid API calls.
        # The first limit is per browser session (0 to 1000, default 6), the second is for the whole server
        # (0 to 100000, default 30). A decimal value is rounded down to a whole number.
        self.rate_limit_session = int(_number("SCAMSENTRY_RATE_LIMIT_SESSION", 6, 0, 1000))
        self.rate_limit_global = int(_number("SCAMSENTRY_RATE_LIMIT_GLOBAL", 30, 0, 100000))
        # How much detail the app writes to its log: DEBUG, INFO (default), WARNING or ERROR.
        self.log_level = _choice("SCAMSENTRY_LOG_LEVEL", "INFO", LOG_LEVELS)
        # Fixed in code, not read from the environment: the longest text accepted (longer input is cut short),
        # the most web searches per case, and how many results to ask for per search.
        self.max_input_chars = 8000
        self.max_search_queries = 7
        self.results_per_query = 6

    # Capability flags ---------------------------------------------------------
    # These read-only answers say what this run can use, based on the keys and switches above. app.py and the
    # services ask these instead of checking the keys themselves.
    # llm_provider: Claude wins when its key is set; YOU_LLM=off means no model at all.
    @property
    def llm_provider(self) -> str | None:
        """'anthropic' when ANTHROPIC_API_KEY is set, else 'you' when YDC_API_KEY is set, else None."""
        if not self.you_llm_enabled:
            return None
        if self.anthropic_api_key:
            return "anthropic"
        return "you" if self.you_api_key else None

    @property
    def llm_available(self) -> bool:
        return self.llm_provider is not None

    @property
    def search_provider(self) -> str | None:
        return "You.com Search" if self.you_api_key and self.you_search_enabled else None

    @property
    def answer_available(self) -> bool:
        return bool(self.you_api_key) and self.you_answer_enabled

    # The API keys that are actually set. Callers pass this list to utils.helpers.redact() to blank them out.
    def secret_values(self) -> list[str]:
        """Used to redact secrets from any error message before it is shown or logged."""
        return [k for k in (self.you_api_key, self.anthropic_api_key) if k]


# Streamlit runs app.py again on every interaction, and app.py calls this each time. So the log handler is added
# only once (it is found again by its name). propagate=False stops messages also going to Python's root logger,
# where they could be printed a second time.
def setup_logging(level: str) -> None:
    """Send the app's own `scamsentry.*` log records to stderr. Idempotent (Streamlit re-runs the script)."""
    logger = logging.getLogger("scamsentry")
    logger.setLevel(level)
    if not any(h.get_name() == _LOG_HANDLER_NAME for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.set_name(_LOG_HANDLER_NAME)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False


# The single shared settings object, created once when this file is first imported. A ConfigError raised here stops
# the app at startup.
settings = Settings()
