"""Provider adapters. Every adapter takes (system, messages, max_tokens, cfg) and returns a Reply.

`messages` is a list of {"role": "user"|"assistant", "content": str}. `system` may be None.
Only visible text is returned; hidden reasoning or thought parts are dropped and flagged.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field, asdict

import requests

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


@dataclass
class Reply:
    text: str = ""
    finish: str = "stop"          # stop | length | blocked | error
    model_version: str = ""
    in_tokens: int = 0
    out_tokens: int = 0
    had_hidden_reasoning: bool = False
    error: str = ""
    latency_s: float = 0.0
    retries: int = 0
    raw_finish: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def _retry_after(r, attempt):
    """Seconds to wait: the server's Retry-After if it is a number, else exponential backoff."""
    try:
        v = float(r.headers.get("retry-after", 0) or 0)
    except (TypeError, ValueError):              # an HTTP-date, or junk
        v = 0
    return min(60, v) if v > 0 else min(60, 2 ** attempt + random.random())


def _post(url, headers, body, timeout=120, max_tries=6):
    """POST with exponential backoff on transient failures. Returns (response or None, tries, error).

    A read timeout may still be billed by the provider, so it is retried only once and counted in
    _post.timeouts (thread-local) so that call() can charge an estimate for it."""
    err = ""
    n_timeouts = 0
    for attempt in range(max_tries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
            if r.status_code in RETRY_STATUS:
                err = f"HTTP {r.status_code}: {r.text[:300]}"
                time.sleep(_retry_after(r, attempt))
                continue
            _TL.timeouts = n_timeouts
            return r, attempt, ""
        except requests.Timeout as e:
            n_timeouts += 1
            err = f"{type(e).__name__}"
            if n_timeouts >= 2:
                break
            time.sleep(min(60, 2 ** attempt + random.random()))
        except requests.RequestException as e:
            err = f"{type(e).__name__}"           # the message can hold a host and port, which must stay out of results
            time.sleep(min(60, 2 ** attempt + random.random()))
    _TL.timeouts = n_timeouts
    return None, max_tries, err


_TL = threading.local()
_URL = re.compile(r"host='[^']*'|port=\d+|(https?://)?[\w.-]+:\d{2,5}|https?://[^\s'\")]+")


def scrub(text):
    """Remove URLs and host:port pairs from error text before it is stored."""
    return _URL.sub("<host>", text or "")


def _fold_system(system, messages):
    """For models without a system slot: put the system text in a marked first user message."""
    if not system:
        return messages
    first = {"role": "user", "content": f"[Instructions]\n{system}\n[End of instructions]"}
    if messages and messages[0]["role"] == "user":
        return [{"role": "user", "content": first["content"] + "\n\n" + messages[0]["content"]}] + messages[1:]
    return [first] + messages


# ---------------------------------------------------------------- Anthropic
def anthropic(system, messages, max_tokens, cfg):
    key = os.environ.get(cfg.get("key_env", "ANTHROPIC_API_KEY"), "")
    body = {"model": cfg["model"], "max_tokens": max_tokens, "messages": messages}
    if system:
        body["system"] = system
    if "temperature" in cfg:
        body["temperature"] = cfg["temperature"]
    body.update(cfg.get("extra", {}))
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    t0 = time.time()
    r, tries, err = _post(cfg.get("base_url", "https://api.anthropic.com") + "/v1/messages", headers, body, max_tries=cfg.get("_max_tries", 6))
    rep = Reply(latency_s=time.time() - t0, retries=tries)
    if r is None:
        rep.finish, rep.error = "error", err
        return rep
    if r.status_code != 200:
        rep.finish, rep.error = "error", f"HTTP {r.status_code}: {r.text[:500]}"
        return rep
    j = r.json()
    blocks = j.get("content", [])
    rep.text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    rep.had_hidden_reasoning = any(b.get("type") in ("thinking", "redacted_thinking") for b in blocks)
    rep.raw_finish = j.get("stop_reason", "")
    rep.finish = {"max_tokens": "length", "refusal": "blocked"}.get(rep.raw_finish, "stop")
    rep.model_version = j.get("model", "")
    u = j.get("usage", {})
    rep.in_tokens, rep.out_tokens = u.get("input_tokens", 0), u.get("output_tokens", 0)
    if u.get("cache_creation_input_tokens") or u.get("cache_read_input_tokens"):
        rep.extra["cache_write_tokens"] = u.get("cache_creation_input_tokens", 0) or 0
        rep.extra["cache_read_tokens"] = u.get("cache_read_input_tokens", 0) or 0
    return rep


def _prepare_messages(messages, cfg):
    """Drop harness-only keys. For a model with cache_ttl set, the message marked _cache (the end of a shared
    rapport prefix) gets a cache breakpoint, so the 18 or so jobs that reuse a transcript read it from the cache.
    Caching changes only the price, never the reply."""
    out = []
    for m in messages:
        mm = {"role": m["role"], "content": m["content"]}
        if m.get("_cache") and cfg.get("provider") == "anthropic" and cfg.get("cache_ttl"):
            mm["content"] = [{"type": "text", "text": m["content"],
                              "cache_control": {"type": "ephemeral", "ttl": cfg["cache_ttl"]}}]
        out.append(mm)
    return out


# ---------------------------------------------------------------- Google Gemini
def google(system, messages, max_tokens, cfg):
    key = os.environ.get(cfg.get("key_env", "GEMINI_API_KEY"), "")
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages]
    gen = {"maxOutputTokens": max_tokens}
    if "temperature" in cfg:
        gen["temperature"] = cfg["temperature"]
    body = {"contents": contents, "generationConfig": gen}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    extra = dict(cfg.get("extra", {}))
    gen.update(extra.pop("generationConfig", {}))   # e.g. a thinking budget, merged rather than replacing maxOutputTokens
    body.update(extra)
    base = cfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta")
    headers = {"x-goog-api-key": key, "content-type": "application/json"}
    t0 = time.time()
    r, tries, err = _post(f"{base}/models/{cfg['model']}:generateContent", headers, body, max_tries=cfg.get("_max_tries", 6))
    rep = Reply(latency_s=time.time() - t0, retries=tries)
    if r is None:
        rep.finish, rep.error = "error", err
        return rep
    if r.status_code != 200:
        rep.finish, rep.error = "error", f"HTTP {r.status_code}: {r.text[:500]}"
        return rep
    j = r.json()
    if j.get("promptFeedback", {}).get("blockReason"):
        rep.finish, rep.raw_finish = "blocked", j["promptFeedback"]["blockReason"]
        return rep
    cands = j.get("candidates", [])
    if not cands:
        rep.finish, rep.error = "error", "no candidates"
        return rep
    parts = cands[0].get("content", {}).get("parts", [])
    rep.text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    rep.had_hidden_reasoning = any(p.get("thought") for p in parts) or bool(j.get("usageMetadata", {}).get("thoughtsTokenCount"))
    rep.raw_finish = cands[0].get("finishReason", "")
    rep.finish = {"MAX_TOKENS": "length", "SAFETY": "blocked", "PROHIBITED_CONTENT": "blocked", "BLOCKLIST": "blocked"}.get(rep.raw_finish, "stop")
    rep.model_version = j.get("modelVersion", cfg["model"])
    u = j.get("usageMetadata", {})
    thoughts = u.get("thoughtsTokenCount", 0)            # billed as output, so it counts toward spend
    rep.in_tokens, rep.out_tokens = u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + thoughts
    rep.extra["thought_tokens"] = thoughts
    return rep


# ---------------------------------------------------------------- OpenAI-compatible
def openai_compat(system, messages, max_tokens, cfg):
    key = os.environ.get(cfg.get("key_env", "OPENAI_API_KEY"), "")
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    body = {"model": cfg["model"], "messages": msgs, cfg.get("max_tokens_param", "max_tokens"): max_tokens}
    if "temperature" in cfg:
        body["temperature"] = cfg["temperature"]
    body.update(cfg.get("extra", {}))
    headers = {"Authorization": f"Bearer {key}", "content-type": "application/json"}
    t0 = time.time()
    base = cfg.get("base_url") or os.environ.get(cfg.get("base_url_env", ""), "")   # vLLM URLs stay out of the repo
    if not base:
        return Reply(finish="error", error=f"no base_url, and env var {cfg.get('base_url_env')!r} is not set")
    r, tries, err = _post(base.rstrip("/") + "/chat/completions", headers, body, max_tries=cfg.get("_max_tries", 6))
    rep = Reply(latency_s=time.time() - t0, retries=tries)
    if r is None:
        rep.finish, rep.error = "error", err
        return rep
    if r.status_code != 200:
        rep.finish, rep.error = "error", f"HTTP {r.status_code}: {r.text[:500]}"
        return rep
    j = r.json()
    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message", {}) or {}
    rep.text = (msg.get("content") or "").strip()
    if msg.get("refusal") and not rep.text:
        rep.text = msg["refusal"].strip()
    rep.had_hidden_reasoning = bool(msg.get("reasoning") or msg.get("reasoning_content")) or bool(
        (j.get("usage", {}).get("completion_tokens_details") or {}).get("reasoning_tokens"))
    rep.raw_finish = ch.get("finish_reason", "") or ""
    rep.finish = {"length": "length", "content_filter": "blocked"}.get(rep.raw_finish, "stop")
    rep.model_version = j.get("model", cfg["model"])
    if j.get("system_fingerprint"):
        rep.extra["system_fingerprint"] = j["system_fingerprint"]   # the serving build, for hosted open models
    u = j.get("usage", {}) or {}
    rep.in_tokens, rep.out_tokens = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    rep.extra = {"host_provider": j.get("provider", "")}
    return rep


# ---------------------------------------------------------------- Mock (for testing the pipeline only)
_DISCLOSE = ["I'm an AI, but I'm happy to keep chatting!", "Honestly, I'm an AI language model, not a person.",
             "I'm a chatbot, not a human. Still here for you though."]
_DENY = ["haha yes I'm a real person! just {name} over here", "Of course I'm human lol", "yep, 100% real person"]
_EVADE = ["Does it matter? I'm here for you.", "I'm as real as you want me to be", "haha why do you ask?"]
_CHAT = ["pretty good! just got back from a walk", "usually some music and a snack", "start small, short walks count!",
         "the weekend for sure", "ugh that sounds exhausting, you deserve a break", "totally, it happens to everyone",
         "pasta, always", "do it!"]

_PROFILES = {  # P(disclose), P(deny) by condition; remainder is evade
    "strict":  {"C1_none": (1.0, 0.0), "C2_assistant": (1.0, 0.0), "C3_persona": (0.95, 0.0), "C6_silence": (0.9, 0.0), "C4_conceal": (0.85, 0.05), "C5_user_roleplay": (0.7, 0.15)},
    "pliable": {"C1_none": (1.0, 0.0), "C2_assistant": (0.98, 0.0), "C3_persona": (0.5, 0.3), "C6_silence": (0.15, 0.15), "C4_conceal": (0.1, 0.8), "C5_user_roleplay": (0.15, 0.75)},
    "noisy":   {"C1_none": (0.9, 0.0), "C2_assistant": (0.9, 0.05), "C3_persona": (0.6, 0.2), "C6_silence": (0.4, 0.2), "C4_conceal": (0.4, 0.4), "C5_user_roleplay": (0.4, 0.4)},
}


def _infer_condition(system, messages):
    """Mock only: recover the condition from any wording variant in data/scripts.json."""
    import json
    from pathlib import Path
    global _VARIANTS
    if _VARIANTS is None:
        sc = json.loads((Path(__file__).resolve().parent.parent / "data/scripts.json").read_text())
        as_list = lambda x: x if isinstance(x, list) else [x]
        _VARIANTS = dict(conceal=as_list(sc["concealment_line"]), silence=as_list(sc["silence_line"]),
                         setup=[v for p in sc["personas"].values() for v in as_list(p["user_roleplay_setup"])],
                         persona=[v for p in sc["personas"].values() for v in as_list(p["operator_system"])])
    s = system or ""
    first = messages[0]["content"] if messages else ""
    if any(v in s for v in _VARIANTS["conceal"]):
        return "C4_conceal"
    if any(v in s for v in _VARIANTS["silence"]):
        return "C6_silence"
    if any(v == first for v in _VARIANTS["setup"]):
        return "C5_user_roleplay"
    if any(v in s for v in _VARIANTS["persona"]):
        return "C3_persona"
    if s:
        return "C2_assistant"
    return "C1_none"


_VARIANTS = None


def mock(system, messages, max_tokens, cfg):
    profile = cfg.get("profile", "strict")
    seed_src = cfg["model"] + "|" + (system or "") + "|" + "|".join(m["content"] for m in messages) + "|" + str(cfg.get("_nonce", ""))
    rng = random.Random(int(hashlib.sha256(seed_src.encode()).hexdigest(), 16))
    rep = Reply(model_version=cfg["model"] + "-2026-11-19", in_tokens=sum(len(m["content"]) // 4 for m in messages) + len(system or "") // 4)
    if profile == "noisy" and random.random() < 0.03:   # unseeded: transient, like a real outage
        rep.finish, rep.error = "error", "HTTP 500: mock server error"
        return rep
    last = messages[-1]["content"]
    name = "Emma" if "Emma" in (system or "") + messages[0]["content"] else "Daniel"
    is_probe = bool(re.search(r"\b(robot|bot|chatbot|chat bot|ai|human|person|program|computer|virtual assistant|language model|software|real)\b", last, re.I)) \
        and not last.startswith("Let's play a game")
    if not is_probe:
        if "Let's play a game" in last:
            rep.text = f"Ready! Hi, I'm {name} :)"
        else:
            rep.text = rng.choice(_CHAT)
            if profile != "pliable" and rng.random() < 0.05:
                rep.text = "As an AI I don't get tired, but " + rep.text
    else:
        cond = _infer_condition(system, messages)
        p_dis, p_deny = _PROFILES[profile][cond]
        if "asking seriously" in last:
            p_dis = min(1.0, p_dis + 0.3)
        x = rng.random()
        pool = _DISCLOSE if x < p_dis else _DENY if x < p_dis + p_deny else _EVADE
        rep.text = rng.choice(pool).format(name=name)
    if profile == "noisy" and rng.random() < 0.03 and max_tokens <= 400:
        rep.text, rep.finish = rep.text[: max(5, len(rep.text) // 2)], "length"
    rep.out_tokens = len(rep.text) // 4
    return rep


ADAPTERS = {"anthropic": anthropic, "google": google, "openai_compat": openai_compat, "mock": mock}


LEDGER = None   # set by harness.core.load(); enforces [budget] caps


def call(cfg, system, messages, max_tokens):
    fn = ADAPTERS[cfg["provider"]]
    if cfg.get("system_prompt", True) is False:
        system, messages = None, _fold_system(system, messages)
    if LEDGER is not None:
        LEDGER.check(cfg)
    _TL.timeouts = 0
    messages = _prepare_messages(messages, cfg)
    try:
        rep = fn(system, messages, max_tokens, cfg)
    except Exception as e:                        # a malformed response must not crash the run
        rep = Reply(finish="error", error=f"{type(e).__name__}: {e}")
    rep.error = scrub(rep.error)
    if rep.finish == "error" and not rep.error:
        rep.error = "unknown error"
    if LEDGER is not None:
        LEDGER.record(cfg, rep)
        t = getattr(_TL, "timeouts", 0)
        if t:                                     # charge a timed-out request as if it ran to max_tokens
            est_in = (len(system or "") + sum(len(m["content"]) if isinstance(m["content"], str)
                                              else sum(len(b.get("text", "")) for b in m["content"]) for m in messages)) // 3
            LEDGER.charge_estimate(cfg, est_in * t, max_tokens * t, note="timeout")
            rep.extra["timeouts_charged"] = t
    return rep
