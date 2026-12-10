"""Lightweight JSON-backed i18n helper for sd-forge-neo-wan5b (en / zh)."""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_LANG = "en"
SUPPORTED_LANGS = ("en", "zh")

_LANG_ALIASES: dict[str, str] = {
    "en": "en",
    "en-us": "en",
    "en_us": "en",
    "english": "en",
    "zh": "zh",
    "zh-tw": "zh",
    "zh_tw": "zh",
    "zh-hant": "zh",
    "zh_hant": "zh",
    "zh-cn": "zh",
    "zh_cn": "zh",
    "tw": "zh",
    "chinese": "zh",
}

_LOCALES_DIR = Path(__file__).resolve().parent.parent / "locales"
_lang_override: str | None = None


def normalize_language(lang: str | None) -> str:
    """Normalize language codes and aliases to a supported locale (`en` or `zh`)."""
    if not lang:
        return DEFAULT_LANG
    cleaned = str(lang).strip().lower()
    return _LANG_ALIASES.get(cleaned, DEFAULT_LANG)


def set_language(lang: str | None) -> str:
    """Explicitly override the active language (pass None to clear override)."""
    global _lang_override
    if lang is None:
        _lang_override = None
        return get_language()
    _lang_override = normalize_language(lang)
    return _lang_override


def _read_lang_from_argv(argv: list[str] | None = None) -> str | None:
    args = sys.argv[1:] if argv is None else argv
    for i, token in enumerate(args):
        if token == "--wan5b-lang" and i + 1 < len(args):
            return args[i + 1]
        if token.startswith("--wan5b-lang="):
            return token.split("=", 1)[1]
    return None


def _read_lang_from_forge_cmd_opts() -> str | None:
    try:
        from modules import shared

        cmd_opts = getattr(shared, "cmd_opts", None)
        if cmd_opts is not None:
            val = getattr(cmd_opts, "wan5b_lang", None)
            if val:
                return str(val)
    except Exception:
        pass
    return None


def get_language() -> str:
    """Resolve active language using priority:
    1. Explicit `set_language()` override
    2. Forge Neo `modules.shared.cmd_opts.wan5b_lang` (from `webui-user.bat`)
    3. Direct CLI flag `--wan5b-lang` in `sys.argv`
    4. Environment variable `WAN5B_LANG`
    5. Default (`en`)
    """
    if _lang_override is not None:
        return _lang_override

    cmd_opt = _read_lang_from_forge_cmd_opts()
    if cmd_opt is not None:
        return normalize_language(cmd_opt)

    argv_lang = _read_lang_from_argv()
    if argv_lang is not None:
        return normalize_language(argv_lang)

    env_lang = os.environ.get("WAN5B_LANG")
    if env_lang:
        return normalize_language(env_lang)

    return DEFAULT_LANG


@lru_cache(maxsize=8)
def load_locale(lang: str) -> dict[str, str]:
    """Load and cache the JSON translation dictionary for `lang`."""
    code = normalize_language(lang)
    path = _LOCALES_DIR / f"{code}.json"
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fp:
        data = json.load(fp)
    return {str(k): str(v) for k, v in data.items()}


def t(key: str, lang: str | None = None, **kwargs: Any) -> str:
    """Translate `key` in the active (or specified) language with English fallback."""
    target_lang = normalize_language(lang) if lang is not None else get_language()
    catalog = load_locale(target_lang)
    template = catalog.get(key)
    if template is None and target_lang != DEFAULT_LANG:
        template = load_locale(DEFAULT_LANG).get(key)
    if template is None:
        return key
    if kwargs:
        try:
            return template.format(**kwargs)
        except Exception:
            return template
    return template
