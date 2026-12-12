"""Catalog loading and normalisation.

The raw scraped JSON is turned into immutable `Item` records that every other
module consumes. Nothing outside this module touches the raw JSON, so the
only URLs the service can ever emit are the `link` values loaded here.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "shl_product_catalog.json"

# Contract table: catalog `keys` value -> test type letter.
KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

# Hand-written short names people actually use. Each maps to an exact catalog name.
# Kept small and general: these are product nicknames, not answers to test cases.
MANUAL_ALIASES = {
    "opq": "Occupational Personality Questionnaire OPQ32r",
    "opq32": "Occupational Personality Questionnaire OPQ32r",
    "opq32r": "Occupational Personality Questionnaire OPQ32r",
    "gsa": "Global Skills Assessment",
    "global skills": "Global Skills Assessment",
    "verify g+": "SHL Verify Interactive G+",
    "g+": "SHL Verify Interactive G+",
    "dsi": "Dependability and Safety Instrument (DSI)",
    "safety & dependability 8.0": "Manufac. & Indust. - Safety & Dependability 8.0",
    "safety and dependability 8.0": "Manufac. & Indust. - Safety & Dependability 8.0",
    "mq sales report": "OPQ MQ Sales Report",
    "ucf report": "OPQ Universal Competency Report 2.0",
    "universal competency report": "OPQ Universal Competency Report 2.0",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#]*(?:\.[a-z0-9+#]+)*")
_STOP = {
    "a", "an", "and", "the", "of", "to", "for", "in", "on", "with", "or", "is", "are", "be",
    "this", "that", "it", "its", "as", "by", "at", "from", "their", "they", "who", "we", "our",
    "you", "your", "will", "can", "into", "new", "test", "assessment", "assessments", "solution",
}


def tokenize(text: str) -> list[str]:
    """Lowercase tokens that keep tech names intact (c++, c#, .net -> net, g+, node.js)."""
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in _STOP:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]  # crude plural folding: "simulations" -> "simulation"
        out.append(tok)
    return out


def _parse_minutes(item: dict) -> int | None:
    m = re.search(r"(\d+)", item.get("duration") or item.get("duration_raw") or "")
    return int(m.group(1)) if m else None


@dataclass(frozen=True)
class Item:
    idx: int
    name: str
    url: str
    keys: tuple[str, ...]
    test_type: str
    description: str
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    duration: str
    minutes: int | None
    remote: str
    adaptive: str
    aliases: tuple[str, ...] = field(default=())

    @property
    def is_report(self) -> bool:
        """Reports are outputs of another instrument, not something a candidate sits."""
        return bool(re.search(r"\breport\b|\bprofile\b(?!r)|planner", self.name, re.I)) and not self.minutes

    def card(self, desc_chars: int = 260) -> str:
        """Compact one-item summary used inside LLM prompts."""
        desc = self.description.strip().replace("\n", " ")
        if len(desc) > desc_chars:
            desc = desc[:desc_chars].rsplit(" ", 1)[0] + "..."
        langs = ", ".join(self.languages[:4]) + (f" (+{len(self.languages) - 4} more)" if len(self.languages) > 4 else "")
        levels = ", ".join(self.job_levels[:5]) + ("..." if len(self.job_levels) > 5 else "")
        parts = [
            f"[{self.idx}] {self.name}",
            f"type={self.test_type}",
            f"duration={self.duration or 'n/a'}",
        ]
        if levels:
            parts.append(f"levels={levels}")
        if langs:
            parts.append(f"languages={langs}")
        if self.is_report:
            parts.append("REPORT (output of another instrument)")
        return " | ".join(parts) + f"\n    {desc}"

    def full_record(self) -> str:
        """Everything the catalog says about the item, for grounded comparisons."""
        return (
            f"Name: {self.name}\nURL: {self.url}\nTest type: {self.test_type} ({', '.join(self.keys)})\n"
            f"Duration: {self.duration or 'not stated'}\nRemote: {self.remote} | Adaptive: {self.adaptive}\n"
            f"Job levels: {', '.join(self.job_levels) or 'not stated'}\n"
            f"Languages: {', '.join(self.languages) or 'not stated'}\n"
            f"Description: {self.description.strip()}"
        )


# Bracketed upper-case tokens that are regions/versions, not product acronyms.
_NOT_ACRONYMS = {"us", "uk", "u.k.", "aus", "usa", "r1", "r2", "r3", "ic", "it"}


def _auto_aliases(name: str) -> set[str]:
    """Derive the short forms people type: acronyms in brackets, name without '(New)'."""
    al = {name.lower()}
    base = re.sub(r"\s*\((new)\)\s*", " ", name, flags=re.I).strip()
    al.add(base.lower())
    for inner in re.findall(r"\(([^)]+)\)", name):
        if inner.lower() != "new" and len(inner) >= 2 and not inner.isdigit():
            if inner.isupper() and inner.lower() not in _NOT_ACRONYMS:
                al.add(inner.lower())
    al.add(re.sub(r"^shl\s+", "", base, flags=re.I).lower())
    return {a for a in al if len(a) >= 2}


class Catalog:
    def __init__(self, raw: list[dict]):
        items: list[Item] = []
        for i, r in enumerate(raw):
            keys = tuple(dict.fromkeys(k for k in r.get("keys", []) if k in KEY_TO_CODE))
            items.append(
                Item(
                    idx=i,
                    name=r["name"].strip(),
                    url=r["link"].strip(),
                    keys=keys,
                    test_type=", ".join(KEY_TO_CODE[k] for k in keys),
                    description=r.get("description") or "",
                    job_levels=tuple(r.get("job_levels") or []),
                    languages=tuple(r.get("languages") or []),
                    duration=(r.get("duration") or "").strip(),
                    minutes=_parse_minutes(r),
                    remote=r.get("remote") or "",
                    adaptive=r.get("adaptive") or "",
                )
            )
        by_name = {it.name.lower(): it for it in items}
        alias_map: dict[str, set[int]] = {}
        for it in items:
            for a in _auto_aliases(it.name):
                alias_map.setdefault(a, set()).add(it.idx)
        for a, target in MANUAL_ALIASES.items():
            if target.lower() in by_name:
                alias_map[a] = {by_name[target.lower()].idx}  # manual wins over auto
        self.items = items
        self.by_url = {it.url: it for it in items}
        self.by_name = by_name
        # Only unambiguous aliases are usable for name resolution.
        self.alias_to_idx = {a: next(iter(s)) for a, s in alias_map.items() if len(s) == 1}
        self._alias_re = re.compile(
            r"(?<![a-z0-9])(" + "|".join(re.escape(a) for a in sorted(self.alias_to_idx, key=len, reverse=True)) + r")(?![a-z0-9+])"
        )

    def __len__(self) -> int:
        return len(self.items)

    def get(self, idx: int) -> Item | None:
        return self.items[idx] if isinstance(idx, int) and 0 <= idx < len(self.items) else None

    def find_by_name(self, name: str) -> Item | None:
        """Exact or alias match for a single name string (used to validate LLM output)."""
        n = name.strip().lower()
        if n in self.by_name:
            return self.by_name[n]
        if n in self.alias_to_idx:
            return self.items[self.alias_to_idx[n]]
        return None

    def mentions(self, text: str) -> list[Item]:
        """Catalog items named in free text, in order of first mention, longest alias first."""
        t = text.lower()
        seen: dict[int, int] = {}
        for url, it in self.by_url.items():  # URLs are the most reliable signal
            pos = t.find(url.lower())
            if pos >= 0:
                seen.setdefault(it.idx, pos)
        for m in self._alias_re.finditer(t):
            seen.setdefault(self.alias_to_idx[m.group(1)], m.start())
        return [self.items[i] for i, _ in sorted(seen.items(), key=lambda kv: kv[1])]


@lru_cache(maxsize=1)
def load_catalog(path: str | None = None) -> Catalog:
    with open(path or CATALOG_PATH, encoding="utf-8") as f:
        return Catalog(json.load(f))
