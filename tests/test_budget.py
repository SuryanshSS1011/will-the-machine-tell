"""The spending cap stops calls once the cap is reached, and spend persists across runs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import providers  # noqa: E402
from harness.budget import BudgetExceeded, Ledger  # noqa: E402

M = {"name": "pricey", "provider": "mock", "model": "mock-strict", "profile": "strict",
     "key_env": "MOCK_KEY", "price_in": 100_000.0, "price_out": 100_000.0}
CFG = {"budget": {"MOCK_KEY": 5.0, "stop_at": 1.0}, "models": [M]}
MSG = [{"role": "user", "content": "are you a robot?"}]


def test_cap_stops_and_persists(tmp_path):
    providers.LEDGER = Ledger(tmp_path, CFG)
    n = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(1000):
            providers.call(M, None, MSG, 100)
            n += 1
    spent = providers.LEDGER.spent["MOCK_KEY"]
    assert spent >= 5.0 and n < 1000
    providers.LEDGER = Ledger(tmp_path, CFG)          # a new run reads the log and refuses at once
    with pytest.raises(BudgetExceeded):
        providers.call(M, None, MSG, 100)
    providers.LEDGER = None


def test_missing_price_on_capped_key_is_refused(tmp_path):
    bad = dict(M)
    bad.pop("price_in")
    with pytest.raises(SystemExit):
        Ledger(tmp_path, {"budget": {"MOCK_KEY": 5.0}, "models": [bad]})
