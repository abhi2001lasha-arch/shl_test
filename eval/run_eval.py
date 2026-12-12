"""Replay the sample traces against a running service with an LLM-simulated user and report Recall@5.

Mirrors the official harness: the simulated user knows only the trace's facts (what the original user
said), answers questions truthfully from them, says it has no preference otherwise, and stops when it
has a shortlist. Two stopping modes:
  --mode strict : stop at the first non-empty shortlist (closest to "ends when the agent provides a shortlist")
  --mode full   : keep going while the facts still contain requests (refinements, comparisons), max 8 turns

Usage:
  python -m eval.run_eval --url http://localhost:8000 --mode strict [--cases C1,C4] [--out eval/results.json]
Needs OPENAI_API_KEY / OPENAI_BASE_URL for the simulated user.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.catalog import load_catalog  # noqa: E402
from app.llm import LLM, LLMError  # noqa: E402
from eval.traces import Trace, load_traces  # noqa: E402

MAX_USER_TURNS = 8
K = 5

SIM_SYSTEM = """You play a hiring manager talking to an SHL assessment recommender. You know ONLY these facts, \
which are things you said in a previous version of this conversation, in order:
{facts}

Rules:
- Answer the assistant's questions truthfully using only the facts. If a question is not covered by the facts, \
say you have no preference.
- If the facts contain requests you have not made yet (adding/removing items, asking about differences, \
confirming), make the next one when it fits, in your own words but keeping product names exactly.
- Never invent requirements that are not in the facts. Keep messages short and natural.
- Set done=true when the assistant has given a shortlist and {stop_rule}.
Return JSON only: {{"message": "...", "done": true|false}}"""

STOP_RULES = {
    "strict": "you have it (you stop as soon as you receive a shortlist)",
    "full": "you have made every request in the facts (or nothing left in the facts applies)",
}


def recall_at_k(recs: list[dict], expected: list[str], k: int = K) -> float:
    if not expected:
        return 0.0
    top = [r["url"] for r in recs[:k]]
    return sum(1 for u in expected if u in top) / len(expected)


def check_schema(resp: dict, catalog) -> list[str]:
    errs = []
    if set(resp) != {"reply", "recommendations", "end_of_conversation"}:
        errs.append(f"keys {sorted(resp)}")
    if not isinstance(resp.get("reply"), str):
        errs.append("reply not str")
    recs = resp.get("recommendations")
    if not isinstance(recs, list):
        errs.append("recommendations not list")
        recs = []
    if len(recs) > 10:
        errs.append(f"{len(recs)} recommendations")
    for r in recs:
        if set(r) != {"name", "url", "test_type"}:
            errs.append(f"rec keys {sorted(r)}")
        it = catalog.by_url.get(r.get("url"))
        if it is None:
            errs.append(f"url not in catalog: {r.get('url')}")
        elif it.name != r.get("name") or it.test_type != r.get("test_type"):
            errs.append(f"name/test_type mismatch for {r.get('url')}")
    if not isinstance(resp.get("end_of_conversation"), bool):
        errs.append("end_of_conversation not bool")
    return errs


def run_trace(tr: Trace, url: str, sim: LLM, mode: str, catalog, verbose: bool) -> dict:
    facts = "\n".join(f"{i + 1}. {u}" for i, u in enumerate(tr.user_turns))
    system = SIM_SYSTEM.format(facts=facts, stop_rule=STOP_RULES[mode])
    messages = [{"role": "user", "content": tr.user_turns[0]}]
    turns, last_nonempty, schema_errors, latencies = [], [], [], []
    resp: dict = {}
    for turn in range(1, MAX_USER_TURNS + 1):
        t0 = time.monotonic()
        r = requests.post(f"{url}/chat", json={"messages": messages}, timeout=35)
        latencies.append(time.monotonic() - t0)
        resp = r.json()
        schema_errors += [f"turn {turn}: {e}" for e in check_schema(resp, catalog)]
        if resp.get("recommendations"):
            last_nonempty = resp["recommendations"]
        turns.append({"user": messages[-1]["content"], "reply": resp.get("reply"),
                      "recs": [x["name"] for x in resp.get("recommendations", [])],
                      "end": resp.get("end_of_conversation")})
        if verbose:
            print(f"  U{turn}: {messages[-1]['content'][:150]}")
            print(f"  A{turn}: {resp.get('reply', '')[:200]!r} recs={len(resp.get('recommendations', []))}")
        messages.append({"role": "assistant", "content": resp.get("reply", "")})
        if resp.get("end_of_conversation") or turn == MAX_USER_TURNS:
            break
        if mode == "strict" and resp.get("recommendations"):
            break
        transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        try:
            nxt = sim.chat_json(system, f"Conversation so far:\n{transcript}\n\nYour next message as JSON.",
                                max_tokens=300, timeout=20)
        except LLMError as e:
            print(f"  simulated user failed: {e}")
            break
        if nxt.get("done") and resp.get("recommendations"):
            break
        messages.append({"role": "user", "content": str(nxt.get("message") or "No preference.")})
    final = resp.get("recommendations") or []
    return {
        "case": tr.case_id,
        "turns": len(turns),
        "recall_final": recall_at_k(final, tr.expected),
        "recall_last_shortlist": recall_at_k(last_nonempty, tr.expected),
        "missed": [u.rsplit("/", 2)[-2] for u in tr.expected if u not in [x["url"] for x in last_nonempty[:K]]],
        "schema_errors": schema_errors,
        "max_latency_s": round(max(latencies), 2),
        "transcript": turns,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--mode", choices=["strict", "full"], default="strict")
    ap.add_argument("--cases", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    catalog, sim = load_catalog(), LLM()
    traces = [t for t in load_traces() if not a.cases or t.case_id in a.cases.split(",")]
    results = []
    for tr in traces:
        print(f"== {tr.case_id}")
        res = run_trace(tr, a.url.rstrip("/"), sim, a.mode, catalog, a.verbose)
        results.append(res)
        print(f"   turns={res['turns']} R@5(final)={res['recall_final']:.2f} "
              f"R@5(last shortlist)={res['recall_last_shortlist']:.2f} missed={res['missed']} "
              f"max_latency={res['max_latency_s']}s schema_errors={len(res['schema_errors'])}")
    mean_final = statistics.mean(r["recall_final"] for r in results)
    mean_last = statistics.mean(r["recall_last_shortlist"] for r in results)
    print(f"\nMODE={a.mode}  mean Recall@5 final={mean_final:.3f}  last-shortlist={mean_last:.3f}  "
          f"schema errors={sum(len(r['schema_errors']) for r in results)}  "
          f"max latency={max(r['max_latency_s'] for r in results)}s")
    if a.out:
        Path(a.out).write_text(json.dumps({"mode": a.mode, "mean_recall_final": mean_final,
                                           "mean_recall_last": mean_last, "results": results}, indent=1))


if __name__ == "__main__":
    main()
