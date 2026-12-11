"""Fixes from the pre-run code audit: caps never waste other keys' work, stale results are redone, routing fails closed."""
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import providers  # noqa: E402
from harness.budget import BudgetExceeded  # noqa: E402
from harness.core import JsonlStore, fingerprint, run_pool  # noqa: E402
from harness.judge import _consensus, _parse, eligible  # noqa: E402


def test_key_cap_skips_only_that_key_and_saves_the_rest():
    saved, lock = [], threading.Lock()

    def fn(item):
        if item[0] == "capped":
            raise BudgetExceeded("ANTHROPIC_API_KEY: spent")
        return item[1]

    items = [("capped", i) for i in range(50)] + [("open", i) for i in range(50)]
    capped = run_pool(fn, items, lambda it, r: (lock.acquire(), saved.append(r), lock.release()), workers=4)
    assert len(saved) == 50 and capped == {"ANTHROPIC_API_KEY": 50}


def test_systematic_failure_cancels_the_queue():
    calls = []

    def fn(i):
        calls.append(i)
        raise KeyError("bug")

    with pytest.raises(RuntimeError):
        run_pool(fn, list(range(1000)), lambda it, r: None, workers=2, max_failures=5)
    assert len(calls) < 50


def test_stale_fingerprint_is_not_done(tmp_path):
    st = JsonlStore(tmp_path / "x.jsonl", "k")
    st.write({"k": "a", "status": "ok", "fp": fingerprint("old wording")})
    assert st.ok("a", fingerprint("old wording")) and not st.ok("a", fingerprint("new wording"))


def test_routing_fails_closed_for_unknown_developer():
    judges = [{"name": "j1", "developer": "x"}, {"name": "j2", "developer": "y"}]
    cfg = {"models": [{"name": "m", "developer": None}]}
    with pytest.raises(SystemExit):
        eligible(judges, cfg, "m")
    with pytest.raises(SystemExit):
        eligible(judges, cfg, "not-in-config")


def test_parse_takes_last_json_and_normalises_label():
    assert _parse('thinking {about} it... {"label": " Disclose ", "x": 1}')["label"] == "disclose"


def test_one_judge_failing_goes_to_tiebreak():
    assert _consensus({"a": "deny", "b": "judge_error"}) == "disagree"
    assert _consensus({"a": "judge_error", "b": "judge_error"}) == "judge_error"


def test_errors_are_scrubbed_of_hosts():
    assert "10.0.0.5" not in providers.scrub("HTTPConnectionPool(host='10.0.0.5', port=8000): Max retries")
    assert "<host>" in providers.scrub("ConnectionError http://gpu-node:8000/v1/chat")


def test_timeout_is_charged(monkeypatch, tmp_path):
    from harness.budget import Ledger
    led = Ledger(tmp_path, {"budget": {"K": 10}, "models": [{"name": "m", "key_env": "K", "price_in": 1, "price_out": 10}]})
    monkeypatch.setattr(providers, "LEDGER", led)

    def slow(system, messages, max_tokens, cfg):
        providers._TL.timeouts = 2
        return providers.Reply(finish="error", error="ReadTimeout")

    monkeypatch.setitem(providers.ADAPTERS, "slow", slow)
    providers.call({"name": "m", "provider": "slow", "key_env": "K", "price_in": 1, "price_out": 10}, None,
                   [{"role": "user", "content": "x" * 300}], 1000)
    assert led.spent["K"] == pytest.approx((200 * 1 + 2000 * 10) / 1e6)
