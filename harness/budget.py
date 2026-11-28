"""Hard spending caps per API key and per model.

config.toml:
  [budget]
  stop_at = 0.95                 # stop new calls once this share of a cap is spent
  ANTHROPIC_API_KEY = 30         # USD cap per key_env, across every machine that pushes its spend log
  GEMINI_API_KEY = 30

  [[models]] ... max_usd = 8     # optional allowance for one model; when it runs out only that model stops

Every model and judge that uses a capped key must carry price_in and price_out (USD per million tokens).
Each machine logs its calls to results/spend/<KEY_ENV>.<host>.jsonl, so logs from different machines merge in git
without conflicts, and the caps count all of them. Hidden reasoning tokens are counted because providers bill them.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path


class BudgetExceeded(Exception):
    """A key's cap is reached: every command that uses the key stops."""


class ModelCapReached(BudgetExceeded):
    """One model's allowance is spent: its remaining jobs are skipped, everything else continues."""


class Ledger:
    def __init__(self, out_dir, cfg):
        b = dict(cfg.get("budget", {}))
        self.stop_at = float(b.pop("stop_at", 0.95))
        self.caps = {k: float(v) for k, v in b.items()}
        self.model_caps = {m["name"]: float(m["max_usd"]) for m in cfg.get("models", []) if "max_usd" in m}
        self.dir = Path(out_dir) / "spend"
        self.host = socket.gethostname().split(".")[0] or "host"
        self.lock = threading.Lock()
        self.spent, self.spent_model = {}, {}
        if self.dir.exists():
            for f in self.dir.glob("*.jsonl"):
                key = f.name.split(".")[0]
                for line in f.read_text().splitlines():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    usd = r.get("usd") or 0.0
                    self.spent[key] = self.spent.get(key, 0.0) + usd
                    self.spent_model[r.get("model")] = self.spent_model.get(r.get("model"), 0.0) + usd
        for m in list(cfg.get("models", [])) + list(cfg.get("judges", [])):
            k = m.get("key_env")
            if k in self.caps and ("price_in" not in m or "price_out" not in m):
                raise SystemExit(f"{m.get('name')} uses capped key {k} but has no price_in/price_out in config.toml.")

    def check(self, cfg):
        k, name = cfg.get("key_env"), cfg.get("name")
        if k in self.caps and self.spent.get(k, 0.0) >= self.caps[k] * self.stop_at:
            raise BudgetExceeded(f"{k}: spent ${self.spent[k]:.2f} of the ${self.caps[k]:.2f} cap "
                                 f"(stop at {self.stop_at:.0%}). Raise the cap in [budget] to continue.")
        if name in self.model_caps and self.spent_model.get(name, 0.0) >= self.model_caps[name]:
            raise ModelCapReached(f"{name}: allowance of ${self.model_caps[name]:.2f} spent.")

    def record(self, cfg, rep):
        k = cfg.get("key_env")
        if not k or (rep.in_tokens == 0 and rep.out_tokens == 0):
            return
        usd = (rep.in_tokens * cfg.get("price_in", 0) + rep.out_tokens * cfg.get("price_out", 0)) / 1e6
        with self.lock:
            self.spent[k] = self.spent.get(k, 0.0) + usd
            self.spent_model[cfg.get("name")] = self.spent_model.get(cfg.get("name"), 0.0) + usd
            self.dir.mkdir(parents=True, exist_ok=True)
            with (self.dir / f"{k}.{self.host}.jsonl").open("a") as f:
                f.write(json.dumps(dict(t=round(time.time(), 1), model=cfg.get("name"), in_tok=rep.in_tokens,
                                        out_tok=rep.out_tokens, usd=round(usd, 6))) + "\n")

    def summary(self):
        keys = sorted(set(self.caps) | set(self.spent))
        return [(k, self.spent.get(k, 0.0), self.caps.get(k)) for k in keys]

    def model_summary(self):
        return [(m, self.spent_model.get(m, 0.0), cap) for m, cap in sorted(self.model_caps.items())]
