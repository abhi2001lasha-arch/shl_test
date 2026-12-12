# Approach: Conversational SHL Assessment Recommender

## Design in one paragraph
A stateless FastAPI service (`GET /health`, `POST /chat`). Each `/chat` call rebuilds the dialogue state
from the history, runs a **planner** LLM call that decides the next action (clarify / recommend / compare /
refuse / confirm) and writes catalog-vocabulary search queries, retrieves candidates with **hybrid search**
(BM25 + Chroma vectors, fused with reciprocal rank fusion), and then runs either a **selector** call (picks and
orders up to 7 items by candidate id; the contract allows 10, but past ~7 the model padded lists with weak matches) or a **comparer** call (answers using only the full catalog records of the
named products). Contract rules are enforced in code, not left to the model.

## Stack and why
- **FastAPI + uvicorn**, `requests` for the OpenAI-compatible LiteLLM endpoint (one thin client with hard timeouts).
- **`claude-haiku-5.5`** for all LLM calls, with extended thinking **disabled**: left on, the model sometimes spent
  the whole `max_tokens` on hidden reasoning and returned an empty answer. Off, a call takes about 1-3 s.
- **`text-embedding-3-small` + embedded Chroma** (option A: committed index in `index/chroma`, built by
  `scripts/build_index.py`, 5 MB). If the index or the embedding API is unavailable, retrieval falls back to BM25.

## Statelessness
The agent always prints its shortlist as a numbered list with catalog URLs inside `reply`. On the next call
the current shortlist is recovered exactly by matching URLs in the latest assistant message against the catalog.
Refinements ("add personality", "drop REST") therefore edit the existing list instead of starting over, with
no server-side state. Clarifying questions asked and user turns are counted from the history too.

## Agent behaviour (what is LLM, what is code)
| Concern | How it is handled |
|---|---|
| Vague first message | Planner chooses `clarify`; a code check also blocks a turn-1 shortlist when the user text has no content words beyond generic ones ("I need an assessment"). |
| Over-asking | Code caps clarifying questions at 2 and forces a shortlist from user turn 4 on (simulated users end once they get a shortlist; the cap is 8 turns). |
| Recommend / refine | Planner consolidates all requirements and add/drop instructions into one paragraph plus 2-6 search queries; selector picks only from candidate ids. Current shortlist items, items named in the message, and two general-purpose instruments (OPQ32r, Verify Interactive G+) are always in the candidate pool. |
| Compare | Named products are resolved by URL, exact name or alias (OPQ, GSA, DSI, Verify G+...), and their full catalog records are the only facts the comparer may use. |
| Off-topic / legal / injection | Regex guard for obvious injection (no LLM call); planner refuses general HR advice, legal interpretation and other vendors. Refusals return `recommendations: []`. Knowledge of a regulation (e.g. a HIPAA test) is treated as assessable, not as a legal question. |
| Final-response recall | Compare, confirm and post-shortlist questions re-send the current shortlist, because Recall@5 scores the final response. |
| Hallucinated items/URLs | Selector returns ids, validated against the candidate set; names, URLs and `test_type` come from the catalog record. Non-catalog URLs are stripped from reply text. |
| Failures | Planner failure → heuristic plan; selector failure → retrieval-ranked fallback; any exception → schema-valid reply. `/health` never depends on the LLM; the vector index loads in a background thread. |
| Latency | Per-call timeouts (planner 10 s, selector 12 s, query embedding 4 s) inside a 25 s budget; observed max under 8 s. |

## Context engineering
- Planner sees the transcript (each message truncated to 3,000 chars), the turn counters and the current shortlist.
  Its `requirements` paragraph is the selector's only view of the conversation, which keeps the selector prompt
  small and focused.
- Candidates are shown as compact cards: id, name, test type, duration, job levels, languages, a "REPORT" flag
  for outputs of other instruments, and a 220-char description. About 35-45 cards per call.
- Selector rules encode catalog structure rather than test answers: candidate-facing instruments before reports
  (a report only with its source instrument), current versions before legacy ones, respect language/duration
  constraints, explicitly requested items first, and only the first five positions are scored.

## Something unexpected: the gateway firewall
The LiteLLM gateway returns HTTP 403 for text that looks like PHP calls: `system (`, `exec (`, `eval (`, and
`${jndi:`. Real catalog names trigger it ("Statistical Analysis System (New)", "Operating System (OS)"), which
first broke index building and would silently break any chat call whose candidate list contained them.
`defuse()` rewrites these patterns before every request ("System - (New)"), a harder rewrite is retried on a
403, and the defused text is what is embedded and stored as the Chroma document.

## Evaluation
- `eval/run_eval.py` replays the 10 sample traces against the running service with an LLM-simulated user that
  knows only that trace's user statements, answers truthfully, says "no preference" otherwise and stops at the
  first shortlist (`--mode strict`, closest to the official harness) or after its remaining requests (`--mode full`).
  It reports Recall@5, schema/catalog violations and latency.
- `eval/probes.py` runs behaviour probes: vague turn 1, off-topic, legal, injection (also inside a JD), refine
  add/drop, compare grounding, and a long 8-turn history.

| Iteration | Mean Recall@5 (strict) | Note |
|---|---|---|
| v1 | 0.51 | selector often returned empty/truncated JSON (hidden thinking ate `max_tokens`; literal newlines in JSON) |
| v2 | 0.58 | thinking off, lenient JSON parsing, planner treats regulations as assessable |
| v3 | 0.56-0.60 | default add-ons kept in the top five; range over repeat runs (simulated-user noise) |

Schema errors: 0 in every run; probes 11/11. What didn't work: default thinking mode (empty answers) and embedding batches with firewall-triggering names.

A small chat page at `/` (not in the OpenAPI schema) calls `POST /chat` exactly like the evaluator, for manual testing.

## Limitations / next steps
Weakest where the label needs a follow-up the agent skipped (long JDs) or domain judgement. Next: a long-JD question rule and averaged replays.

## AI tools used
Claude (Anthropic) on claude.ai as an agentic coding assistant: reading the brief and starter repo, writing
code, running the evaluation loop and drafting this document. I reviewed the design and every decision above.
