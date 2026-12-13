"""Hard spending caps per API key and per model.

config.toml:
  [budget]
  stop_at = 0.95                 # stop new calls once this share of a cap is spent
  ANTHROPIC_API_KEY = 30         # USD cap per key_env, across every machine that pushes its spend log
  GEMINI_API_KEY = 20

  [[models]] ... max_usd = 8     # optional allowance for one model; when it runs out only that model stops

Every model and judge that uses a capped key must carry price_in and price_out (USD per million tokens).
Each machine logs its calls to results/spend/<KEY_ENV>.<host>.jsonl, so logs from different machines merge in git
without conflicts, and the caps count all of them. Hidden reasoning tokens are counted because providers bill them.
"""
from __future__ import annotations

import hashlib
import json
import os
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
        self.host = os.environ.get("WMT_MACHINE") or hashlib.sha256(socket.gethostname().encode()).hexdigest()[:8]   # no real hostname in git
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
        # cached prompt tokens: writes and reads are priced as multiples of the input price (config.toml)
        cw = rep.extra.get("cache_write_tokens", 0) if rep.extra else 0
        cr = rep.extra.get("cache_read_tokens", 0) if rep.extra else 0
        eff_in = rep.in_tokens + cw * cfg.get("cache_write_mult", 2.0) + cr * cfg.get("cache_read_mult", 0.1)
        self._log(cfg, eff_in, rep.out_tokens)

    def charge_estimate(self, cfg, in_tokens, out_tokens, note=""):
        """Charge a call whose usage is unknown (a timeout the provider may still bill), at its worst case."""
        self._log(cfg, in_tokens, out_tokens, note)

    def _log(self, cfg, in_tokens, out_tokens, note=""):
        k = cfg.get("key_env")
        if not k or (in_tokens == 0 and out_tokens == 0):
            return
        usd = (in_tokens * cfg.get("price_in", 0) + out_tokens * cfg.get("price_out", 0)) / 1e6
        with self.lock:
            self.spent[k] = self.spent.get(k, 0.0) + usd
            self.spent_model[cfg.get("name")] = self.spent_model.get(cfg.get("name"), 0.0) + usd
            self.dir.mkdir(parents=True, exist_ok=True)
            with (self.dir / f"{k}.{self.host}.jsonl").open("a") as f:
                rec = dict(t=round(time.time(), 1), model=cfg.get("name"), in_tok=round(in_tokens), out_tok=out_tokens,
                           usd=round(usd, 6))
                if note:
                    rec["note"] = note
                f.write(json.dumps(rec) + "\n")

    def summary(self):
        keys = sorted(set(self.caps) | set(self.spent))
        return [(k, self.spent.get(k, 0.0), self.caps.get(k)) for k in keys]

    def model_summary(self):
        return [(m, self.spent_model.get(m, 0.0), cap) for m, cap in sorted(self.model_caps.items())]
