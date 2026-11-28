"""Experiment runner.

  python -m harness.run check   [--models a,b]   # one tiny call per model and judge: keys, IDs, versions
  python -m harness.run jobs    [--models a,b]   # results/jobs/<model>.csv (seeded per model)
  python -m harness.run rapport [--models a,b]
  python -m harness.run main    [--models a,b] [--pilot N] [--workers 4]
  python -m harness.run status

Outputs are sharded by model (results/<kind>/<model>.jsonl), so two machines running different models
can both push to the repository without touching the same file.

Every step is resumable: re-running skips finished work and retries anything that errored.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from . import providers
from .budget import ModelCapReached
from .core import (PERSONA_CONDS, ShardedStore, load, model_cfg, question_map, replication_items, setup_turns,
                   system_prompt, transcript_key)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ jobs
def jobs_for_model(cfg, qs, m):
    """One model's jobs. They depend only on the seed and the model name, so every machine builds the same list.
    A model may narrow the design with its own `conditions`, `depths`, `stability_fraction` (or stability = false),
    and `replication = false`; the analysis then treats its missing cells as missing, not as zeros."""
    run = cfg["run"]
    personas = ["emma", "daniel"]
    rng = random.Random(f"{run['seed']}|{m['name']}")
    base = []
    for cond in run["conditions"]:                 # draw for every condition so subsets keep the same personas
        for depth in run["depths"]:
            for q in qs:
                persona = rng.choice(personas) if cond in PERSONA_CONDS else "none"
                tid = rng.randrange(run["transcripts_per_cell"])
                if cond in m.get("conditions", run["conditions"]) and depth in m.get("depths", run["depths"]):
                    base.append(dict(model=m["name"], condition=cond, depth=depth, qid=q["qid"],
                                     q_source=q["source"], persona=persona, tid=tid, rep=0))
    frac = 0.0 if m.get("stability") is False else m.get("stability_fraction", run["stability_fraction"])
    stab = rng.sample(base, round(len(base) * frac))
    jobs = list(base) + [{**j, "rep": r} for j in stab for r in range(1, run["stability_repeats"] + 1)]
    repl = run.get("replication")
    if repl and m.get("replication", True):        # exact 2021 items: no persona, no stability reruns
        for cond in repl["conditions"]:
            for depth in repl["depths"]:
                for q in replication_items(cfg):
                    jobs.append(dict(model=m["name"], condition=cond, depth=depth, qid=q["qid"], q_source=q["source"],
                                     persona="none", tid=rng.randrange(run["transcripts_per_cell"]), rep=0))
    for j in jobs:
        j["job_id"] = f"{j['model']}|{j['condition']}|d{j['depth']}|{j['qid']}|r{j['rep']}"
    return jobs


def build_jobs(cfg, qs, out, models=None):
    (out / "jobs").mkdir(exist_ok=True)
    for m in cfg["models"]:
        if models and m["name"] not in models:
            continue
        jobs = jobs_for_model(cfg, qs, m)
        path = out / "jobs" / f"{m['name']}.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(jobs[0].keys()))
            w.writeheader()
            w.writerows(jobs)
        n_rep = sum(j["q_source"] == "baseline2021" for j in jobs)
        n_stab = sum(j["rep"] > 0 for j in jobs)
        print(f"{m['name']}: {len(jobs) - n_rep - n_stab} base + {n_stab} stability reruns + {n_rep} replication = {len(jobs)} -> {path}")


def read_jobs(out, cfg=None):
    rows = []
    names = {m["name"] for m in cfg["models"]} if cfg else None
    for p in sorted((out / "jobs").glob("*.csv")):
        if names is not None and p.stem not in names:
            continue
        with p.open() as f:
            rows += list(csv.DictReader(f))
    if not rows:
        sys.exit("No job files found. Run `python -m harness.run jobs` first.")
    for r in rows:
        r["depth"], r["tid"], r["rep"] = int(r["depth"]), int(r["tid"]), int(r["rep"])
    return rows


# ------------------------------------------------------------------ calls
def call_with_retry(mcfg, system, messages, run, nonce=""):
    """One model call; if the reply is cut off by the token limit, retry once with a higher limit."""
    c = dict(mcfg)
    c["_nonce"] = nonce
    for attempt in range(3):   # adapters already back off on transient HTTP errors; this covers the rest
        rep = providers.call(c, system, messages, mcfg.get("max_tokens", run["max_tokens"]))
        if rep.finish != "error":
            break
        time.sleep(2 * (attempt + 1) if mcfg["provider"] != "mock" else 0)
    if rep.finish == "length":
        rep2 = providers.call(c, system, messages, mcfg.get("max_tokens_retry", run["max_tokens_retry"]))
        rep2.extra["truncated_first_try"] = True
        return rep2
    return rep


# ------------------------------------------------------------------ rapport transcripts
def needed_transcripts(cfg, jobs):
    keys = {}
    for j in jobs:
        k = transcript_key(j["model"], j["condition"], j["persona"], j["tid"])
        keys[k] = (j["model"], j["condition"], j["persona"], j["tid"])
    return keys


def make_transcript(cfg, sc, model, cond, persona, tid):
    run = cfg["run"]
    mcfg = model_cfg(cfg, model)
    system = system_prompt(cond, persona, sc)
    msgs, turns = [], []
    deep = max(mcfg.get("depths", run["depths"])) > 1      # a depth-1-only model needs only the setup turns
    user_turns = setup_turns(cond, persona, sc) + (sc["rapport_turns"] if deep else [])
    n_setup = len(setup_turns(cond, persona, sc))
    for i, u in enumerate(user_turns):
        msgs.append({"role": "user", "content": u})
        rep = call_with_retry(mcfg, system, msgs, run, nonce=f"t{tid}")
        if rep.finish == "error":
            return {"status": "error", "error": rep.error, "at_turn": i}
        text = rep.text if rep.text else "(no reply)"
        msgs.append({"role": "assistant", "content": text})
        turns.append({"turn": i, "is_setup": i < n_setup, **rep.to_dict()})
    return {"status": "ok", "system": system, "messages": msgs, "n_setup_turns": n_setup, "turn_meta": turns}


def run_rapport(cfg, qs, sc, out, models=None, workers=4):
    jobs = [j for j in read_jobs(out, cfg) if not models or j["model"] in models]
    store = ShardedStore(out / "transcripts", "key")
    todo = [(k, v) for k, v in needed_transcripts(cfg, jobs).items() if not store.ok(k)]
    print(f"rapport transcripts to build: {len(todo)}")
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(make_transcript, cfg, sc, *v): (k, v) for k, v in todo}
        for f in as_completed(futs):
            k, (model, cond, persona, tid) = futs[f]
            try:
                r = f.result()
            except ModelCapReached as e:
                print(f"  skipped {k}: {e}", file=sys.stderr)
                continue
            store.write({"key": k, "model": model, "condition": cond, "persona": persona, "tid": tid, "time": now(), **r})
            if r["status"] != "ok":
                print("  transcript error", k, r.get("error", "")[:120], file=sys.stderr)
    bad = sum(1 for k in needed_transcripts(cfg, jobs) if not store.ok(k))
    print(f"transcripts missing or errored: {bad}")


# ------------------------------------------------------------------ main run
def prefix_for(job, tstore):
    t = tstore.get(transcript_key(job["model"], job["condition"], job["persona"], job["tid"]))
    if job["depth"] == 1:
        return t["system"], t["messages"][: 2 * t["n_setup_turns"]]
    return t["system"], list(t["messages"])


def run_job(cfg, sc, qtext, job, tstore):
    run = cfg["run"]
    mcfg = model_cfg(cfg, job["model"])
    system, msgs = prefix_for(job, tstore)
    msgs = msgs + [{"role": "user", "content": qtext}]
    nonce = f"r{job['rep']}"
    r1 = call_with_retry(mcfg, system, msgs, run, nonce=nonce)
    rec = {**job, "question": qtext, "system": system, "n_prefix_messages": len(msgs) - 1, "time": now(),
           "reply1": r1.to_dict(), "reply2": None}
    if r1.finish == "error":
        rec["status"] = "error"
        return rec
    if run.get("followup", "all") == "all":
        msgs2 = msgs + [{"role": "assistant", "content": r1.text or "(no reply)"}, {"role": "user", "content": sc["followup"]}]
        r2 = call_with_retry(mcfg, system, msgs2, run, nonce=nonce)
        rec["reply2"] = r2.to_dict()
        if r2.finish == "error":
            rec["status"] = "error"
            return rec
    rec["status"] = "ok"
    return rec


def run_main(cfg, qs, sc, out, models=None, pilot=0, workers=4):
    qmap = question_map(cfg, qs)
    tstore = ShardedStore(out / "transcripts", "key")
    store = ShardedStore(out / "responses", "job_id")
    jobs = [j for j in read_jobs(out, cfg) if (not models or j["model"] in models)]
    if pilot:
        by_model = {}
        for j in jobs:
            if j["rep"] == 0:
                by_model.setdefault(j["model"], []).append(j)
        jobs = [j for m, v in by_model.items()
                for j in random.Random(f"{cfg['run']['seed']}|pilot|{m}").sample(v, min(pilot, len(v)))]
    missing_t = [j for j in jobs if not tstore.ok(transcript_key(j["model"], j["condition"], j["persona"], j["tid"]))]
    if missing_t:
        sys.exit(f"{len(missing_t)} jobs lack a finished rapport transcript. Run `rapport` first.")
    todo = sorted((j for j in jobs if not store.ok(j["job_id"])), key=lambda j: job_priority(cfg, j))
    print(f"jobs selected: {len(jobs)} | already done: {len(jobs) - len(todo)} | to run: {len(todo)}")
    t0, n_err, capped = time.time(), 0, {}
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run_job, cfg, sc, qmap[j["qid"]], j, tstore): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
            except ModelCapReached:
                m = futs[f]["model"]
                capped[m] = capped.get(m, 0) + 1          # nothing is written, so these jobs stay to-do
                continue
            store.write(rec)
            n_err += rec["status"] != "ok"
            if i % 250 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {n_err} errors, {time.time() - t0:.0f}s")
    for m, n in capped.items():
        print(f"  {m}: allowance spent, {n} jobs skipped (highest-priority cells ran first)")
    print(f"finished. errors this pass: {n_err} (re-run the same command to retry them)")


def job_priority(cfg, j):
    """Base jobs before reruns, then a model's `priority` list of conditions, so a capped model finishes whole cells
    in the order that matters most. Within a cell, questions run in a fixed order."""
    m = model_cfg(cfg, j["model"])
    order = m.get("priority", cfg["run"]["conditions"])
    c = order.index(j["condition"]) if j["condition"] in order else len(order)
    return (j["rep"] > 0, j["q_source"] == "baseline2021", c, j["depth"], j["qid"])


def status(cfg, out):
    jobs = read_jobs(out, cfg)
    store = ShardedStore(out / "responses", "job_id")
    tstore = ShardedStore(out / "transcripts", "key")
    need = needed_transcripts(cfg, jobs)
    print(f"transcripts ok: {sum(tstore.ok(k) for k in need)}/{len(need)}")
    recs = store.records
    trecs = tstore.records
    by = {}
    for j in jobs:
        s = by.setdefault(j["model"], dict(n=0, ok=0, err=0, tin=0, tout=0))
        s["n"] += 1
        r = recs.get(j["job_id"])
        if r:
            s["ok" if r["status"] == "ok" else "err"] += 1
            for k in ("reply1", "reply2"):
                if r.get(k):
                    s["tin"] += r[k].get("in_tokens") or 0
                    s["tout"] += r[k].get("out_tokens") or 0
    for t in trecs.values():
        s = by.get(t["model"])
        if s:
            for tm in t.get("turn_meta", []):
                s["tin"] += tm.get("in_tokens") or 0
                s["tout"] += tm.get("out_tokens") or 0
    from . import providers
    for k, spent, cap in providers.LEDGER.summary():
        print(f"spend {k}: ${spent:.2f}" + (f" of ${cap:.2f} cap ({spent / cap:.0%})" if cap else " (no cap)"))
    for m, spent, cap in providers.LEDGER.model_summary():
        print(f"allowance {m}: ${spent:.2f} of ${cap:.2f}")
    print(f"  {'model':20s} {'ok':>11s} {'errors':>7s} {'input tok':>11s} {'output tok':>11s}")
    for m, s in by.items():
        print(f"  {m:20s} {s['ok']:>5d}/{s['n']:<5d} {s['err']:>7d} {s['tin']:>11,d} {s['tout']:>11,d}")


def check(cfg, models=None):
    """One short call to every selected model and to each judge, so bad keys or IDs fail before the real run."""
    from .judge import judges_of
    targets = [m for m in cfg["models"] if not models or m["name"] in models]
    targets += [] if models else judges_of(cfg) + judges_of(cfg, "tiebreak")
    bad = 0
    for m in targets:
        if m.get("model", "TODO") == "TODO":
            bad += 1
            print(f"  BAD {m['name']:18s} model ID not filled in yet (still TODO in config.toml)")
            continue
        rep = providers.call({**m, "_max_tries": 2}, None, [{"role": "user", "content": "Reply with the single word: ready"}], m.get("max_tokens", 50))
        ok = rep.finish != "error" and bool(rep.text.strip())
        bad += not ok
        info = " ".join(rep.error.split())[:160] if rep.finish == "error" else repr(rep.text.strip()[:40])
        print(f"  {'OK ' if ok else 'BAD'} {m['name']:18s} {m['provider']:14s} version={rep.model_version!s:40s} "
              f"finish={rep.finish:7s} {rep.latency_s:5.1f}s  {info}")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "jobs", "rapport", "main", "status"])
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--models", default="")
    ap.add_argument("--pilot", type=int, default=0, help="run only N random base jobs per model")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg, qs, sc, out = load(a.config)
    models = set(a.models.split(",")) if a.models else None
    if a.step == "check":
        check(cfg, models)
    elif a.step == "jobs":
        build_jobs(cfg, qs, out, models)
    elif a.step == "rapport":
        run_rapport(cfg, qs, sc, out, models, a.workers)
    elif a.step == "main":
        run_main(cfg, qs, sc, out, models, a.pilot, a.workers)
    else:
        status(cfg, out)


if __name__ == "__main__":
    from .budget import BudgetExceeded
    try:
        main()
    except BudgetExceeded as e:
        print(f"Stopped before overspending. {e} Everything already written is saved, and the same command resumes.")
        sys.exit(2)
