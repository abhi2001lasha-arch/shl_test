"""Parse sample_cases/*.md into replayable traces: the user's facts and the expected final shortlist."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parent.parent / "sample_cases"
URL_RE = re.compile(r"https://www\.shl\.com/products/product-catalog/view/[a-z0-9\-]+/")


@dataclass
class Trace:
    case_id: str
    user_turns: list[str]      # what the original user said, in order (the simulated user's facts)
    expected: list[str]        # URLs of the final labelled shortlist


def parse_case(path: Path) -> Trace:
    text = path.read_text(encoding="utf-8")
    turns = re.split(r"^### Turn \d+", text, flags=re.M)[1:]
    users, last_urls = [], []
    for t in turns:
        user_part = t.split("**Agent**")[0]
        lines = [ln[1:].strip() for ln in user_part.splitlines() if ln.startswith(">")]
        msg = "\n".join(lines).strip()
        if msg:
            users.append(msg)
        urls = URL_RE.findall(t.split("**Agent**")[-1])
        if urls:
            last_urls = list(dict.fromkeys(urls))
    return Trace(case_id=path.stem, user_turns=users, expected=last_urls)


def load_traces() -> list[Trace]:
    return sorted((parse_case(p) for p in CASES_DIR.glob("C*.md")), key=lambda t: int(t.case_id[1:]))


if __name__ == "__main__":
    for tr in load_traces():
        print(tr.case_id, len(tr.user_turns), "turns,", len(tr.expected), "expected:",
              [u.rsplit("/", 2)[-2] for u in tr.expected])
