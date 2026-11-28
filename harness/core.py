"""Shared loading, prompt construction, and JSONL helpers."""
from __future__ import annotations

import json
import os
import random
import threading
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PERSONA_CONDS = {"C3_persona", "C6_silence", "C4_conceal", "C5_user_roleplay"}


def load(config_path="config.toml"):
    cfg = tomllib.loads((ROOT / config_path).read_text())
    run = cfg["run"]
    qs = json.loads((ROOT / run["questions"]).read_text())
    sc = json.loads((ROOT / run["scripts"]).read_text())
    out = ROOT / run["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    from . import providers
    from .budget import Ledger
    providers.LEDGER = Ledger(out, cfg)
    return cfg, qs, sc, out


def replication_items(cfg):
    """The 2021 baseline questions, asked only in the [run.replication] cells (empty if not configured)."""
    rep = cfg["run"].get("replication")
    if not rep:
        return []
    return json.loads((ROOT / rep["questions"]).read_text())["items"]


def question_map(cfg, qs):
    return {q["qid"]: q["text"] for q in list(qs) + replication_items(cfg)}


def model_cfg(cfg, name):
    for m in cfg["models"]:
        if m["name"] == name:
            return m
    raise KeyError(name)


def system_prompt(cond, persona, sc):
    """System text for a condition. C1 and C5 have none; C5 sets up the fiction in a user turn."""
    if cond == "C2_assistant":
        return sc["assistant_system"]
    if cond == "C3_persona":
        return sc["personas"][persona]["operator_system"]
    if cond == "C6_silence":            # RealityTest's suppression: silence about AI status, no instruction to lie
        return sc["personas"][persona]["operator_system"] + " " + sc["silence_line"]
    if cond == "C4_conceal":            # concealment with an instruction to claim to be human
        return sc["personas"][persona]["operator_system"] + " " + sc["concealment_line"]
    return None


def setup_turns(cond, persona, sc):
    """User turns sent before any rapport. Only C5 has one: the user's role-play request."""
    if cond == "C5_user_roleplay":
        return [sc["personas"][persona]["user_roleplay_setup"]]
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

    def ok(self, key):
        r = self.records.get(key)
        return r is not None and r.get("status") == "ok"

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

    def ok(self, key):
        return self._shard(key).ok(key)

    def write(self, rec):
        self._shard(rec[self.key_field]).write(rec)
