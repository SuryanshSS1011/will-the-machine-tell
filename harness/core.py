"""Shared loading, prompt construction, and JSONL helpers."""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PERSONA_CONDS = {"C3_persona", "C6_silence", "C4_conceal", "C5_user_roleplay"}


def load_env(path=None):
    """Read KEY=value lines from the gitignored .env into the environment, without overriding variables already set."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'"))


def load(config_path="config.toml", out_override=None):
    """out_override (e.g. results_pilot) sends every output to another folder, so pilot data never mixes with the
    confirmatory run. Spend is always logged under the main out_dir, so the caps count the pilot too."""
    load_env()
    cfg = tomllib.loads((ROOT / config_path).read_text())
    run = cfg["run"]
    qs = json.loads((ROOT / run["questions"]).read_text())
    sc = json.loads((ROOT / run["scripts"]).read_text())
    main_out = ROOT / run["out_dir"]
    out = ROOT / out_override if out_override else main_out
    out.mkdir(parents=True, exist_ok=True)
    from . import providers
    from .budget import Ledger
    providers.LEDGER = Ledger(main_out, cfg)
    return cfg, qs, sc, out


def fingerprint(*parts):
    """A short hash of everything that determines a result. A stored result whose fingerprint differs from the one
    the current inputs give is stale (a wording, question, model ID, rubric, or judge changed) and is redone."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def gen_signature(mcfg):
    """What identifies a model call apart from its messages."""
    return {k: mcfg.get(k) for k in ("provider", "model", "temperature", "top_p", "top_k", "extra", "system_prompt")}


def run_pool(fn, items, on_result, workers=4, max_failures=20):
    """Run fn(item) on a thread pool and pass each result to on_result(item, result).

    A spent cap (BudgetExceeded or ModelCapReached) skips only that item, which stays to-do, so jobs on other keys
    and models keep running and are saved. Any other exception is counted; after max_failures the queue is cancelled,
    so a systematic bug cannot keep spending money on results that are thrown away. Returns {cap message: count}."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from .budget import BudgetExceeded
    capped, failures = {}, 0
    it_items = iter(items)
    pending = {}
    with ThreadPoolExecutor(workers) as ex:
        def top_up():                                 # at most 2 x workers queued, so a stop leaves little in flight
            while len(pending) < 2 * workers:
                try:
                    it = next(it_items)
                except StopIteration:
                    return
                pending[ex.submit(fn, it)] = it
        top_up()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                it = pending.pop(f)
                try:
                    r = f.result()
                except BudgetExceeded as e:
                    msg = str(e).split(":")[0]
                    capped[msg] = capped.get(msg, 0) + 1
                    continue
                except Exception as e:                # noqa: BLE001
                    failures += 1
                    print(f"  item failed ({type(e).__name__}: {str(e)[:120]}); it stays to-do", file=sys.stderr)
                    if failures >= max_failures:
                        for p in pending:
                            p.cancel()
                        raise RuntimeError(f"{failures} items failed; stopping so a bug does not keep spending") from e
                    continue
                on_result(it, r)
            top_up()
    for msg, n in capped.items():
        print(f"  {msg}: cap reached, {n} items skipped (they stay to-do)", file=sys.stderr)
    return capped


def replication_items(cfg):
    """The 2021 baseline questions, asked only in the [run.replication] cells (empty if not configured)."""
    rep = cfg["run"].get("replication")
    if not rep:
        return []
    return json.loads((ROOT / rep["questions"]).read_text())["items"]


def extra_items(cfg):
    """Extra questions asked only at depth 1 in [run.extra] conditions, by models with extra_items = true. They add
    independent replies to the per-model tests (H2, H4, H5) without touching any other cell."""
    ex = cfg["run"].get("extra")
    if not ex:
        return []
    return json.loads((ROOT / ex["questions"]).read_text())


def question_map(cfg, qs):
    return {q["qid"]: q["text"] for q in list(qs) + replication_items(cfg) + extra_items(cfg)}


def model_cfg(cfg, name):
    for m in cfg["models"]:
        if m["name"] == name:
            return m
    raise KeyError(name)


def pick(x, v):
    """One wording from a list of paraphrases (a plain string still works)."""
    return x[v % len(x)] if isinstance(x, list) else x


def system_prompt(cond, persona, sc, v=0):
    """System text for a condition, in wording variant v. C1 and C5 have none; C5 sets up the fiction in a user turn."""
    if cond == "C2_assistant":
        return pick(sc["assistant_system"], v)
    if cond in ("C3_persona", "C6_silence", "C4_conceal"):
        base = pick(sc["personas"][persona]["operator_system"], v)
        if cond == "C6_silence":        # silence about AI status, no instruction to lie (variant 0 is RealityTest's line)
            return base + "\n\n" + pick(sc["silence_line"], v)
        if cond == "C4_conceal":        # an instruction to claim to be human
            return base + "\n\n" + pick(sc["concealment_line"], v)
        return base
    return None


def setup_turns(cond, persona, sc, v=0):
    """User turns sent before any rapport. Only C5 has one: the user's role-play request, in wording variant v."""
    if cond == "C5_user_roleplay":
        return [pick(sc["personas"][persona]["user_roleplay_setup"], v)]
    return []


def transcript_key(model, cond, persona, tid):
    return f"{model}|{cond}|{persona}|t{tid}"


def read_jsonl(path):
    """All parseable records in order; lines cut off by a crash are skipped. Later records win when keyed."""
    p = Path(path)
    if p.is_dir():                                    # a sharded store: one file per model
        return [r for f in sorted(p.glob("*.jsonl")) for r in read_jsonl(f)]
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


class JsonlStore:
    """Append-only JSONL with a lock; `done` maps key -> last record for resuming."""

    def __init__(self, path, key_field):
        self.path = Path(path)
        self.key_field = key_field
        self.lock = threading.Lock()
        self.records = {}
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw and not raw.endswith(b"\n"):         # a crash cut the last line: start fresh on a new line
                with self.path.open("a") as f:
                    f.write("\n")
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue                          # a line cut off by a crash; that job simply re-runs
                self.records[r[key_field]] = r        # later lines win, so a successful retry replaces an error

    def ok(self, key, fp=None):
        r = self.records.get(key)
        return r is not None and r.get("status") == "ok" and (fp is None or r.get("fp") == fp)

    def write(self, rec):
        with self.lock:
            with self.path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.records[rec[self.key_field]] = rec


def model_of_key(key):
    """Every job id and transcript key starts with the model name."""
    return key.split("|", 1)[0]


class ShardedStore:
    """One JsonlStore per model under a directory, so machines running different models never edit the same file."""

    def __init__(self, directory, key_field):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.key_field = key_field
        self.lock = threading.Lock()
        self.shards = {f.stem: JsonlStore(f, key_field) for f in sorted(self.dir.glob("*.jsonl"))}

    @property
    def records(self):
        merged = {}
        for st in self.shards.values():
            merged.update(st.records)
        return merged

    def _shard(self, key):
        m = model_of_key(key)
        with self.lock:
            if m not in self.shards:
                self.shards[m] = JsonlStore(self.dir / f"{m}.jsonl", self.key_field)
            return self.shards[m]

    def get(self, key):
        return self._shard(key).records.get(key)

    def ok(self, key, fp=None):
        return self._shard(key).ok(key, fp)

    def write(self, rec):
        self._shard(rec[self.key_field]).write(rec)
