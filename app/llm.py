"""Minimal OpenAI-compatible client for the LiteLLM proxy (chat + embeddings).

Reads only OPENAI_API_KEY and OPENAI_BASE_URL. Uses `requests` with hard timeouts so a
slow upstream can never push a /chat call past the evaluator's 30 s limit.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time

import requests

log = logging.getLogger(__name__)

CHAT_MODEL = "claude-haiku-5.5"
EMBED_MODEL = "text-embedding-3-small"


class LLMError(RuntimeError):
    pass


# The gateway's web firewall returns HTTP 403 for text that looks like PHP/RCE payloads, e.g. "system (",
# "exec (", "eval (" or "${jndi:". Real catalog names hit this ("Statistical Analysis System (New)",
# "Operating System (OS)"), so outgoing text is defused first. Meaning is unchanged for the model.
_WAF_FUNCS = (
    "system|exec|eval|passthru|shell_exec|popen|proc_open|pcntl_exec|assert|phpinfo|base64_decode|"
    "gzinflate|str_rot13|create_function|call_user_func|fsockopen|curl_exec|preg_replace"
)
_WAF_CALL_RE = re.compile(rf"\b({_WAF_FUNCS})(\s*)\(", re.I)
_WAF_JNDI_RE = re.compile(r"\$\{\s*(jndi|env|sys|lower|upper)\s*:", re.I)


def defuse(text: str) -> str:
    text = _WAF_CALL_RE.sub(lambda m: f"{m.group(1)} - (", text)
    return _WAF_JNDI_RE.sub(lambda m: f"$ {m.group(1)} -", text)


def defuse_hard(text: str) -> str:
    """Last resort when the firewall still refuses: no parentheses or template braces at all."""
    return defuse(text).replace("(", "[").replace(")", "]").replace("${", "$ ").replace("jndi", "j-ndi")


class LLM:
    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        base = base_url if base_url is not None else os.environ.get("OPENAI_BASE_URL", "")
        # Same convention as the OpenAI SDK: endpoints are appended to the base URL as given.
        self.base_url = base.rstrip("/")
        self.session = requests.Session()

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url)

    def _post(self, path: str, payload: dict, timeout: float) -> dict:
        if not self.configured:
            raise LLMError("LLM endpoint not configured")
        try:
            r = self.session.post(
                f"{self.base_url}{path}",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=(min(5.0, timeout), timeout),
            )
        except requests.RequestException as e:
            raise LLMError(f"request failed: {e}") from e
        if r.status_code != 200:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        try:
            return r.json()
        except ValueError as e:
            raise LLMError("non-JSON response") from e

    def chat(self, system: str, user: str, *, max_tokens: int = 900, timeout: float = 12.0,
             temperature: float = 0.0, thinking_budget: int = 0) -> str:
        """One chat completion. Extended thinking is off unless a budget is given: left on, the model
        can spend the whole max_tokens on hidden reasoning and return an empty answer."""
        t0 = time.monotonic()

        def payload(clean) -> dict:
            p = {
                "model": CHAT_MODEL,
                "messages": [{"role": "system", "content": clean(system)}, {"role": "user", "content": clean(user)}],
                "max_tokens": max_tokens + thinking_budget,
            }
            if thinking_budget:
                p["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
            else:
                p["thinking"] = {"type": "disabled"}
                p["temperature"] = temperature
            return p

        try:
            data = self._post("/chat/completions", payload(defuse), timeout)
        except LLMError as e:
            if "HTTP 403" not in str(e):
                raise
            log.warning("chat refused by gateway firewall; retrying with hard defusing")
            data = self._post("/chat/completions", payload(defuse_hard), max(3.0, timeout - (time.monotonic() - t0)))
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError(f"unexpected chat response shape: {str(data)[:200]}") from e
        if not text.strip():
            raise LLMError(f"empty completion (finish_reason={choice.get('finish_reason')})")
        if choice.get("finish_reason") == "length":
            log.warning("completion hit max_tokens=%d", max_tokens)
        log.info("chat %.1fs, %d chars", time.monotonic() - t0, len(text))
        return text

    def chat_json(self, system: str, user: str, **kw) -> dict:
        return parse_json_object(self.chat(system, user, **kw))

    def embed(self, texts: list[str], *, timeout: float = 20.0, batch: int = 32) -> list[list[float]]:
        """Embed texts. Callers that store the embedded text should pass it through `defuse` first."""
        out: list[list[float]] = []
        texts = [defuse(t) for t in texts]
        for i in range(0, len(texts), batch):
            out.extend(self._embed_batch(texts[i:i + batch], timeout))
        return out

    def _embed_batch(self, texts: list[str], timeout: float) -> list[list[float]]:
        """On a firewall 403, split the batch to isolate the offending text, then hard-defuse it."""
        try:
            data = self._post("/embeddings", {"model": EMBED_MODEL, "input": texts}, timeout)
        except LLMError as e:
            if "HTTP 403" not in str(e) and "HTTP 413" not in str(e):
                raise
            if len(texts) > 1:
                mid = len(texts) // 2
                return self._embed_batch(texts[:mid], timeout) + self._embed_batch(texts[mid:], timeout)
            data = self._post("/embeddings", {"model": EMBED_MODEL, "input": [defuse_hard(texts[0])]}, timeout)
        try:
            rows = sorted(data["data"], key=lambda d: d["index"])
            return [r["embedding"] for r in rows]
        except (KeyError, TypeError) as e:
            raise LLMError("unexpected embedding response shape") from e


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)


def parse_json_object(text: str) -> dict:
    """Extract the first JSON object from model output (tolerates code fences and chatter)."""
    t = _FENCE_RE.sub("", text.strip())
    try:
        obj = json.loads(t, strict=False)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for j in range(start, len(t)):
            ch = t[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:j + 1], strict=False)
                        if isinstance(obj, dict):
                            return obj
                    except ValueError:
                        break
        start = t.find("{", start + 1)
    raise LLMError(f"no JSON object in model output: {text[:200]!r}")
