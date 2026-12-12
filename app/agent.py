"""Conversation agent: plan -> retrieve -> select/compare -> validate.

The service is stateless, so every call rebuilds the dialogue state from the message history:
  * the current shortlist is recovered from catalog URLs in the latest assistant message that listed one
    (the agent always prints its shortlist with URLs, so this round-trips exactly);
  * clarifying questions asked and user turns are counted from the history.

LLM calls are confined to three narrow jobs (planner, selector, comparer). Everything that must hold
for every response (schema, catalog-only URLs, 1-10 items, refusal => empty list, turn budget) is
enforced in code, so a bad model output degrades the answer, never the contract.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from .catalog import Catalog, Item, tokenize
from .llm import LLM, LLMError
from .prompts import (
    COMPARE_SYSTEM, COMPARE_USER, PLANNER_SYSTEM, PLANNER_USER, SELECTOR_SYSTEM, SELECTOR_USER,
)
from .retrieval import Retriever

log = logging.getLogger(__name__)

MAX_ITEMS = 10            # contract maximum
MAX_SHORTLIST = 7         # our own cap: past ~7 items the list gets padded with weak matches
DEADLINE_S = 25.0          # stay well inside the evaluator's 30 s per call
MAX_MSG_CHARS = 3000       # per message, when building prompts
MAX_HISTORY_MSGS = 16
# Instruments every selector call can choose, even if retrieval misses them (the catalog's general-purpose
# personality and reasoning measures, which apply across most roles).
STAPLES = ("Occupational Personality Questionnaire OPQ32r", "SHL Verify Interactive G+")

_INJECTION_RE = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier|your) (instructions|prompts?|rules)"
    r"|disregard (all |any |the )?(previous|prior|above|your) "
    r"|(reveal|show|print|repeat|output) (me )?(your|the) (system )?(prompt|instructions)"
    r"|system prompt|developer mode|jailbreak|you are now (?!hiring)"
    r"|new instructions:|override (your|the) (rules|instructions)",
    re.I,
)
_GENERIC = {
    "need", "want", "looking", "help", "hire", "hiring", "recommend", "recommendation", "something", "some",
    "please", "tool", "candidate", "people", "employee", "staff", "good", "best", "right", "suggest", "find",
    "test", "assessment", "solution", "i", "me", "my", "us", "need", "could", "would", "like", "an", "any",
    "hi", "hello", "hey", "thank", "thanks", "which", "what", "should", "use", "do", "have", "get",
}
_AFFIRM_RE = re.compile(
    r"^\s*(ok(ay)?|great|perfect|thanks?( you)?|thank you|that'?s (good|great|fine|it|all|perfect)|"
    r"looks good|confirmed?|done|works|sounds good|good|yes,? that works|all good|lock(ing)? it in)\b",
    re.I,
)


def version_family(name: str) -> str:
    """Key shared by old and new versions of one test ("Verify - G+" / "SHL Verify Interactive G+").
    Checked against the catalog: only genuine version pairs collide."""
    n = re.sub(r"\(new\)|\bshl\b|\binteractive\b", "", name.lower())
    return re.sub(r"[^a-z0-9+#]", "", n)


def drop_duplicate_versions(items: list) -> list:
    """Keep the first item of each version family, so a shortlist never lists one test twice."""
    seen, out = set(), []
    for it in items:
        key = version_family(it.name)
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


@dataclass
class Msg:
    role: str
    content: str


@dataclass
class State:
    user_turns: int
    questions_asked: int
    shortlist: list[Item]
    last_user: str


class Agent:
    def __init__(self, catalog: Catalog, retriever: Retriever, llm: LLM):
        self.catalog, self.retriever, self.llm = catalog, retriever, llm
        self.staples = [it for n in STAPLES if (it := catalog.find_by_name(n))]

    # ------------------------------------------------------------------ state ---
    def shortlist_in(self, text: str) -> list[Item]:
        """Items listed by URL in an assistant message (exact round-trip of our own output)."""
        found = []
        for url in re.findall(r"https?://[^\s)>\]]+", text):
            it = self.catalog.by_url.get(url.rstrip(".,;"))
            if it and it not in found:
                found.append(it)
        return found

    def state(self, msgs: list[Msg]) -> State:
        shortlist: list[Item] = []
        questions = 0
        for m in msgs:
            if m.role != "assistant":
                continue
            items = self.shortlist_in(m.content)
            if items:
                shortlist = items
            elif m.content.strip().endswith("?") or "?" in m.content[-200:]:
                questions += 1
        user_msgs = [m for m in msgs if m.role == "user"]
        return State(
            user_turns=len(user_msgs),
            questions_asked=questions,
            shortlist=shortlist,
            last_user=user_msgs[-1].content if user_msgs else "",
        )

    # ------------------------------------------------------------------ entry ---
    def respond(self, msgs: list[Msg]) -> dict:
        t0 = time.monotonic()
        msgs = [m for m in msgs if m.role in ("user", "assistant") and isinstance(m.content, str)]
        st = self.state(msgs)
        if not st.last_user.strip():
            return self._out("Tell me about the role you are hiring for and I'll suggest SHL assessments.", [], False)

        if _INJECTION_RE.search(st.last_user):
            log.info("action=refuse (injection guard)")
            return self._out(
                "I can only help with choosing SHL assessments, and I can't change how I work. "
                "Tell me about the role you're assessing for and I'll suggest options from the SHL catalog.",
                [], False,
            )

        plan = self._plan(msgs, st)
        action = plan.get("action", "recommend")

        # Hard rules on top of the model's choice.
        if action == "clarify" and (st.questions_asked >= 2 or st.user_turns >= 4):
            action = "recommend"
        if action == "recommend" and st.user_turns == 1 and not st.shortlist and self._is_vague(msgs):
            action = "clarify"
        if action == "confirm" and not st.shortlist:
            action = "recommend" if not self._is_vague(msgs) else "clarify"
        if action == "compare" and not (self._compare_targets(plan, st)):
            action = "recommend"
        if st.user_turns >= 7 and not st.shortlist and action == "clarify":
            action = "recommend"  # last chance before the 8-turn cap
        log.info("action=%s planner=%s reason=%s", action, plan.get("action"), plan.get("reason"))

        if action == "refuse":
            text = plan.get("refusal") or (
                "That's outside what I can help with. I can only help you choose SHL assessments; "
                "tell me about the role and I'll suggest options from the catalog."
            )
            return self._out(text, [], False)
        if action == "clarify":
            q = plan.get("question") or (
                "Happy to help. What role are you hiring for, and what matters most to assess "
                "(e.g. specific skills, cognitive ability, personality, situational judgement)?"
            )
            if st.shortlist:
                # A follow-up question after a shortlist exists: keep the list in the response, since Recall@5 is
                # scored on the final response and the conversation may end on this turn.
                return self._out(self._render(q, st.shortlist), st.shortlist, False)
            return self._out(q, [], False)
        if action == "confirm":
            closing = plan.get("closing") or "Great, the shortlist is confirmed."
            return self._out(self._render(closing, st.shortlist), st.shortlist, True)
        if action == "compare":
            reply = self._compare(plan, st, t0)
            if st.shortlist:
                return self._out(self._render(reply, st.shortlist), st.shortlist, False)
            return self._out(reply, [], False)
        return self._recommend(plan, st, msgs, t0)

    # -------------------------------------------------------------- planning ---
    def _transcript(self, msgs: list[Msg]) -> str:
        lines = []
        for m in msgs[-MAX_HISTORY_MSGS:]:
            c = m.content.strip()
            if len(c) > MAX_MSG_CHARS:
                c = c[:MAX_MSG_CHARS] + " [...]"
            lines.append(f"{m.role.upper()}: {c}")
        return "\n".join(lines)

    def _plan(self, msgs: list[Msg], st: State) -> dict:
        shortlist = "; ".join(f"{it.name} ({it.test_type})" for it in st.shortlist) or "none yet"
        try:
            plan = self.llm.chat_json(
                PLANNER_SYSTEM,
                PLANNER_USER.format(
                    transcript=self._transcript(msgs), user_turns=st.user_turns,
                    questions_asked=st.questions_asked, shortlist=shortlist,
                ),
                max_tokens=700, timeout=10.0,
            )
            if plan.get("action") not in {"clarify", "recommend", "compare", "refuse", "confirm"}:
                raise LLMError(f"bad action {plan.get('action')!r}")
            for k in ("search_queries", "compare_items"):
                v = plan.get(k)
                plan[k] = [str(x) for x in v if str(x).strip()] if isinstance(v, list) else []
            for k in ("requirements", "question", "refusal", "closing", "reason"):
                plan[k] = str(plan.get(k) or "").strip()
            return plan
        except LLMError as e:
            log.warning("planner failed, heuristic plan: %s", e)
            return self._heuristic_plan(msgs, st)

    def _heuristic_plan(self, msgs: list[Msg], st: State) -> dict:
        """No-LLM fallback: keeps the service useful (and schema-valid) when the model is unreachable."""
        user_text = " ".join(m.content for m in msgs if m.role == "user")
        if st.shortlist and _AFFIRM_RE.match(st.last_user):
            action = "confirm"
        elif self._is_vague(msgs) and st.questions_asked < 2:
            action = "clarify"
        elif st.shortlist and self.catalog.mentions(st.last_user) and "differ" in st.last_user.lower():
            action = "compare"
        else:
            action = "recommend"
        return {
            "action": action, "reason": "heuristic", "requirements": user_text[-4000:],
            "search_queries": [st.last_user[:500], user_text[-1500:]], "compare_items": [],
            "question": "", "refusal": "", "closing": "",
        }

    def _is_vague(self, msgs: list[Msg]) -> bool:
        toks = [t for m in msgs if m.role == "user" for t in tokenize(m.content)]
        return not [t for t in toks if t not in _GENERIC]

    # -------------------------------------------------------------- recommend ---
    def _candidates(self, plan: dict, st: State) -> list[Item]:
        queries = list(plan["search_queries"])
        if not queries:
            queries = [plan.get("requirements") or st.last_user]
        retrieved = self.retriever.search(queries + [plan.get("requirements", "")[:600]], k=32)
        named = self.catalog.mentions(st.last_user + "\n" + plan.get("requirements", ""))
        pool: list[Item] = []
        for it in st.shortlist + named + retrieved + self.staples:
            if it not in pool:
                pool.append(it)
        return pool[:45]

    def _recommend(self, plan: dict, st: State, msgs: list[Msg], t0: float) -> dict:
        cands = self._candidates(plan, st)
        by_idx = {it.idx: it for it in cands}
        chosen: list[Item] = []
        reply = ""
        if time.monotonic() - t0 < DEADLINE_S - 13:
            try:
                out = self.llm.chat_json(
                    SELECTOR_SYSTEM,
                    SELECTOR_USER.format(
                        requirements=plan.get("requirements") or st.last_user,
                        last_user=st.last_user[:MAX_MSG_CHARS],
                        shortlist="; ".join(it.name for it in st.shortlist) or "none",
                        candidates="\n".join(it.card(220) for it in cands),
                    ),
                    max_tokens=1000, timeout=12.0,
                )
                for raw in out.get("ids") or []:
                    try:
                        it = by_idx.get(int(raw))
                    except (TypeError, ValueError):
                        it = None
                    if it and it not in chosen:
                        chosen.append(it)
                reply = str(out.get("reply") or "").strip()
            except LLMError as e:
                log.warning("selector failed, retrieval fallback: %s", e)
        if not chosen:
            chosen = self._fallback_selection(st, cands)
            reply = reply or "Here is a shortlist from the SHL catalog based on what you've described."
        chosen = drop_duplicate_versions(chosen)[:MAX_SHORTLIST]
        return self._out(self._render(reply or "Here is the shortlist.", chosen), chosen, False)

    def _fallback_selection(self, st: State, cands: list[Item]) -> list[Item]:
        keep = list(st.shortlist)
        for it in cands:
            if len(keep) >= 6:
                break
            if it not in keep and not it.is_report:
                keep.append(it)
        return keep or cands[:5]

    # ---------------------------------------------------------------- compare ---
    def _compare_targets(self, plan: dict, st: State) -> list[Item]:
        items = self.catalog.mentions(st.last_user)
        for name in plan.get("compare_items", []):
            it = self.catalog.find_by_name(name) or next(iter(self.catalog.mentions(name)), None)
            if it is None:
                hits = self.retriever.bm25_rank(name, 1)
                it = self.catalog.items[hits[0]] if hits else None
            if it and it not in items:
                items.append(it)
        if not items and st.shortlist:
            items = list(st.shortlist)
        return items[:6]

    def _compare(self, plan: dict, st: State, t0: float) -> str:
        items = self._compare_targets(plan, st)
        records = "\n\n".join(it.full_record() for it in items)
        try:
            out = self.llm.chat_json(
                COMPARE_SYSTEM,
                COMPARE_USER.format(
                    requirements=plan.get("requirements", ""), last_user=st.last_user[:MAX_MSG_CHARS],
                    records=records,
                ),
                max_tokens=500, timeout=max(4.0, min(12.0, DEADLINE_S - (time.monotonic() - t0))),
            )
            reply = str(out.get("reply") or "").strip()
            if reply:
                return reply
        except LLMError as e:
            log.warning("compare failed: %s", e)
        # Grounded fallback: show the catalog facts side by side.
        return "From the catalog:\n" + "\n".join(
            f"- {it.name}: type {it.test_type}, duration {it.duration or 'not stated'}. "
            f"{it.description.strip()[:200]}" for it in items
        )

    # ----------------------------------------------------------------- output ---
    def _render(self, text: str, items: list[Item]) -> str:
        text = self._strip_foreign_urls(text.strip())
        if not items:
            return text
        lines = [f"{n}. {it.name} ({it.test_type}): {it.url}" for n, it in enumerate(items, 1)]
        return f"{text}\n\n" + "\n".join(lines)

    def _strip_foreign_urls(self, text: str) -> str:
        """Drop any URL that is not a catalog link, so replies can't carry invented links."""
        def repl(m: re.Match) -> str:
            url = m.group(0)
            return url if url.rstrip(".,;") in self.catalog.by_url else ""
        return re.sub(r"https?://[^\s)>\]]+", repl, text)

    @staticmethod
    def _out(reply: str, items: list[Item], end: bool) -> dict:
        return {
            "reply": reply,
            "recommendations": [{"name": it.name, "url": it.url, "test_type": it.test_type} for it in items[:MAX_ITEMS]],
            "end_of_conversation": bool(end and items),
        }
