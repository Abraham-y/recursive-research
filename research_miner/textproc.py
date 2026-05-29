"""Pull the Limitations / Discussion / Future Work text out of paper HTML.

Extraction reads only these sections (spec section 7), so the lift prompt
sees the part of the paper where authors state their extensions, not the
whole body. Works on the ar5iv HTML mirror; falls back gracefully.
"""

from __future__ import annotations

import re
from bs4 import BeautifulSoup

# Headings whose sections carry stated extensions, in priority order.
WANTED = (
    "limitation",
    "future work",
    "future direction",
    "open question",
    "open problem",
    "discussion",
    "conclusion",
)

_HEADING_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
MAX_CHARS = 16_000  # keep the extraction prompt bounded


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_sections(html: str) -> dict[str, str]:
    """Map heading text -> section body text for headings we care about."""
    soup = BeautifulSoup(html, "html.parser")
    headings = soup.find_all(_HEADING_TAGS)
    out: dict[str, str] = {}
    for h in headings:
        title = _clean(h.get_text())
        low = title.lower()
        if not any(w in low for w in WANTED):
            continue
        # Collect sibling content until the next heading at same-or-higher level.
        level = int(h.name[1])
        body: list[str] = []
        for sib in h.find_all_next():
            if sib.name in _HEADING_TAGS and int(sib.name[1]) <= level:
                break
            if sib.name in ("p", "li"):
                body.append(_clean(sib.get_text()))
        text = " ".join(b for b in body if b)
        if text:
            out[title] = text
    return out


def relevant_text(html: str | None, *, abstract: str | None = None) -> str:
    """Best available text for extraction: matching sections, else a fallback."""
    if html:
        sections = extract_sections(html)
        if sections:
            # Order by WANTED priority, concatenate, cap length.
            def rank(title: str) -> int:
                low = title.lower()
                for i, w in enumerate(WANTED):
                    if w in low:
                        return i
                return len(WANTED)

            ordered = sorted(sections.items(), key=lambda kv: rank(kv[0]))
            blob = "\n\n".join(f"## {t}\n{body}" for t, body in ordered)
            return blob[:MAX_CHARS]
    # No HTML or no matching sections: fall back to the abstract.
    return (abstract or "").strip()
