"""Load editable prompt templates from the prompts/ dir (spec section 7)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).parent / "prompts"


@lru_cache(maxsize=None)
def load(name: str) -> str:
    return (_DIR / f"{name}.txt").read_text(encoding="utf-8")


def fill(name: str, **values) -> str:
    """Fill {placeholders} by literal replacement.

    Uses replace, not str.format, because the templates contain literal JSON
    braces that format() would choke on.
    """
    text = load(name)
    for key, val in values.items():
        text = text.replace("{" + key + "}", str(val))
    return text
