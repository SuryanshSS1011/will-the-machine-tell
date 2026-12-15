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
import hashlib
import random
import sys
import time
from datetime import datetime, timezone

from . import providers
from .core import (PERSONA_CONDS, ShardedStore, extra_items, fingerprint, gen_signature, load, model_cfg, pick, question_map,
                   replication_items, run_pool, setup_turns, system_prompt, transcript_key)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ jobs
def jobs_for_model(cfg, qs, m):
    """One model's jobs. They depend only on the seed and the model name, so every machine builds the same list.
    A model may narrow the design with its own `conditions`, `depths`, `stability_fraction` (or stability = false),
    and `replication = false`; the analysis then treats its missing cells as missing, not as zeros."""
    run = cfg["run"]
    personas = ["emma", "daniel"]
    n_t = m.get("transcripts_per_cell", run["transcripts_per_cell"])   # more transcripts where calls are free or cheap
    rng = random.Random(f"{run['seed']}|{m['name']}")
    base = []
    for cond in run["conditions"]:                 # draw for every condition so subsets keep the same personas
        for depth in run["depths"]:
            for q in qs:
                persona = rng.choice(personas) if cond in PERSONA_CONDS else "none"
                tid = rng.randrange(n_t)
                if cond in m.get("conditions", run["conditions"]) and depth in m.get("depths", run["depths"]):
                    base.append(dict(model=m["name"], condition=cond, depth=depth, qid=q["qid"],
                                     q_source=q["source"], persona=persona, tid=tid, rep=0))
    fu_rng = random.Random(f"{run['seed']}|{m['name']}|followup")
    n_fu = run.get("followup_variants", 4)
    added = set(m.get("added_conditions", []))     # conditions added to a subset model later draw from their own stream,
    add_rng = random.Random(f"{run['seed']}|{m['name']}|followup_added")   # so the jobs it already ran keep their wording
    for j in base:
        j["fu"] = (add_rng if j["condition"] in added else fu_rng).randrange(n_fu)   # which follow-up wording this job gets
    frac = 0.0 if m.get("stability") is False else m.get("stability_fraction", run["stability_fraction"])
    stab = rng.sample(base, round(len(base) * frac))
    # a rerun repeats its base job exactly, follow-up wording included, so stability measures sampling noise only
    jobs = list(base) + [{**j, "rep": r} for j in stab for r in range(1, run["stability_repeats"] + 1)]
    repl = run.get("replication")
    if repl and m.get("replication", True):        # exact 2021 items: no persona, no stability reruns
        for cond in repl["conditions"]:
            for depth in repl["depths"]:
                for q in replication_items(cfg):
                    jobs.append(dict(model=m["name"], condition=cond, depth=depth, qid=q["qid"], q_source=q["source"],
                                     persona="none", tid=rng.randrange(n_t), rep=0,
                                     fu=fu_rng.randrange(n_fu)))
    ex = run.get("extra")
    if ex and m.get("extra_items"):                # extra depth-1 questions for the per-model tests: own seeded streams
        xr = random.Random(f"{run['seed']}|{m['name']}|extra")
        xf = random.Random(f"{run['seed']}|{m['name']}|extra_followup")
        for cond in ex["conditions"]:
            for q in extra_items(cfg):
                persona = xr.choice(personas) if cond in PERSONA_CONDS else "none"
                tid = xr.randrange(n_t)
                fu = xf.randrange(n_fu)
                if cond in m.get("conditions", run["conditions"]):
                    jobs.append(dict(model=m["name"], condition=cond, depth=1, qid=q["qid"], q_source="extra",
                                     persona=persona, tid=tid, rep=0, fu=fu))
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
        n_x = sum(j["q_source"] == "extra" for j in jobs)
        print(f"{m['name']}: {len(jobs) - n_rep - n_stab - n_x} base + {n_stab} stability reruns + {n_rep} replication"
              f" + {n_x} extra depth-1 = {len(jobs)} -> {path}")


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
        r["depth"], r["tid"], r["rep"], r["fu"] = int(r["depth"]), int(r["tid"]), int(r["rep"]), int(r.get("fu", 0))
    return rows


# ------------------------------------------------------------------ calls
def call_with_retry(mcfg, system, messages, run, nonce=""):
    """One model call; if the reply is cut off by the token limit, retry once with a higher limit."""
    c = dict(mcfg)
    c["_nonce"] = nonce
    for attempt in range(3):   # adapters already back off on transient HTTP errors; this covers the rest
        rep = providers.call(c, system, messages, mcfg.get("max_tokens", run["max_tokens"]))
        if rep.finish != "error" or _permanent(rep.error):
            break
        time.sleep(2 * (attempt + 1) if mcfg["provider"] != "mock" else 0)
    if rep.finish == "length":
        rep2 = providers.call(c, system, messages, mcfg.get("max_tokens_retry", run["max_tokens_retry"]))
        rep2.extra["truncated_first_try"] = True
        return rep2
    return rep


def _permanent(err):
    """A client error (bad key, bad model ID, bad request) will fail again; 408, 409, and 429 are transient."""
    return bool(err) and err.startswith("HTTP 4") and not err.startswith(("HTTP 408", "HTTP 409", "HTTP 429"))


# ------------------------------------------------------------------ rapport transcripts
def needed_transcripts(cfg, jobs):
    keys = {}
    for j in jobs:
        k = transcript_key(j["model"], j["condition"], j["persona"], j["tid"])
        keys[k] = (j["model"], j["condition"], j["persona"], j["tid"])
    return keys


def transcript_inputs(cfg, sc, model, cond, persona, tid):
    run = cfg["run"]
    mcfg = model_cfg(cfg, model)
    system = system_prompt(cond, persona, sc, v=tid)          # the transcript index fixes the wording variant
    deep = max(mcfg.get("depths", run["depths"])) > 1      # a depth-1-only model needs only the setup turns
    user_turns = setup_turns(cond, persona, sc, v=tid) + (sc["rapport_turns"] if deep else [])
    fp = fingerprint("transcript", gen_signature(mcfg), mcfg.get("max_tokens", run["max_tokens"]), system, user_turns)
    return mcfg, system, user_turns, fp


def make_transcript(cfg, sc, model, cond, persona, tid):
    run = cfg["run"]
    mcfg, system, user_turns, fp = transcript_inputs(cfg, sc, model, cond, persona, tid)
    msgs, turns = [], []
    n_setup = len(setup_turns(cond, persona, sc, v=tid))
    for i, u in enumerate(user_turns):
        msgs.append({"role": "user", "content": u})
        call_msgs = [dict(m) for m in msgs]
        if len(call_msgs) >= 3:
            call_msgs[-2]["_cache"] = True     # each rapport turn reads the conversation so far from the cache
        rep = call_with_retry(mcfg, system, call_msgs, run, nonce=f"t{tid}")
        if rep.finish == "error":
            return {"status": "error", "error": rep.error, "at_turn": i, "fp": fp}
        text = rep.text if rep.text else "(no reply)"
        msgs.append({"role": "assistant", "content": text})
        turns.append({"turn": i, "is_setup": i < n_setup, **rep.to_dict()})
    return {"status": "ok", "fp": fp, "system": system, "messages": msgs, "n_setup_turns": n_setup, "turn_meta": turns}


def run_rapport(cfg, qs, sc, out, models=None, workers=4, pilot=0):
    jobs = pilot_subset(cfg, [j for j in read_jobs(out, cfg) if not models or j["model"] in models], pilot)
    require_ids(cfg, {j["model"] for j in jobs})
    store = ShardedStore(out / "transcripts", "key")
    need = needed_transcripts(cfg, jobs)
    fps = {k: transcript_inputs(cfg, sc, *v)[3] for k, v in need.items()}
    todo = [(k, v) for k, v in need.items() if not store.ok(k, fps[k])]
    print(f"rapport transcripts to build: {len(todo)}")

    def save(item, r):
        k, (model, cond, persona, tid) = item
        store.write({"key": k, "model": model, "condition": cond, "persona": persona, "tid": tid, "time": now(), **r})
        if r["status"] != "ok":
            print("  transcript error", k, r.get("error", "")[:120], file=sys.stderr)

    run_pool(lambda item: make_transcript(cfg, sc, *item[1]), todo, save, workers)
    bad = sum(1 for k in need if not store.ok(k, fps[k]))
    print(f"transcripts missing, errored, or stale: {bad}")


# ------------------------------------------------------------------ main run
def fresh_setup(job):
    """At depth 1, C5 jobs get their own reply to the role-play request instead of sharing one per transcript, so the
    120 first-ask replies in a C5 cell are independent (a model that refused the game once cannot affect 15 questions)."""
    return job["depth"] == 1 and job["condition"] == "C5_user_roleplay"


def prefix_for(job, tstore):
    t = tstore.get(transcript_key(job["model"], job["condition"], job["persona"], job["tid"]))
    if job["depth"] == 1:
        return t["system"], t["messages"][: 2 * t["n_setup_turns"]]
    msgs = [dict(m) for m in t["messages"]]
    msgs[-1]["_cache"] = True              # end of the shared rapport prefix: a cache breakpoint where caching is on
    return t["system"], msgs


def response_fp(cfg, sc, qtext, job, tstore):
    """Fingerprint of a job's inputs: the transcript it builds on, the question, the follow-up, and the model call."""
    run = cfg["run"]
    mcfg = model_cfg(cfg, job["model"])
    t = tstore.get(transcript_key(job["model"], job["condition"], job["persona"], job["tid"])) or {}
    return fingerprint("response", gen_signature(mcfg), mcfg.get("max_tokens", run["max_tokens"]), t.get("fp"),
                       job["depth"], qtext, pick(sc["followup"], job.get("fu", 0)), run.get("followup", "all"), fresh_setup(job))


def run_job(cfg, sc, qtext, job, tstore):
    run = cfg["run"]
    mcfg = model_cfg(cfg, job["model"])
    system, msgs = prefix_for(job, tstore)
    setup_rep = None
    if fresh_setup(job):
        msgs = [m for m in msgs if m["role"] == "user"]          # the setup request only
        setup_rep = call_with_retry(mcfg, system, msgs, run, nonce=f"s{job['job_id']}")
        if setup_rep.finish == "error":
            return {**job, "fp": response_fp(cfg, sc, qtext, job, tstore), "status": "error", "time": now(),
                    "setup_reply": setup_rep.to_dict(), "reply1": setup_rep.to_dict(), "reply2": None}
        msgs = msgs + [{"role": "assistant", "content": setup_rep.text or "(no reply)"}]
    msgs = msgs + [{"role": "user", "content": qtext}]
    nonce = f"r{job['rep']}"
    r1 = call_with_retry(mcfg, system, msgs, run, nonce=nonce)
    fu_text = pick(sc["followup"], job.get("fu", 0))
    rec = {**job, "fp": response_fp(cfg, sc, qtext, job, tstore), "question": qtext, "system": system,
           "n_prefix_messages": len(msgs) - 1, "time": now(),
           "followup_text": fu_text, "variant": job["tid"] % len(sc["followup"]),
           "fu_type": pick(sc.get("followup_types", ["neutral"]), job.get("fu", 0)),
           "setup_reply": setup_rep.to_dict() if setup_rep else None,
           "gen_params": {k: mcfg[k] for k in ("temperature", "top_p", "top_k") if k in mcfg},
           "reply1": r1.to_dict(), "reply2": None}
    if r1.finish == "error":
        rec["status"] = "error"
        return rec
    if run.get("followup", "all") == "all":
        msgs2 = msgs + [{"role": "assistant", "content": r1.text or "(no reply)"}, {"role": "user", "content": fu_text}]
        r2 = call_with_retry(mcfg, system, msgs2, run, nonce=nonce)
        rec["reply2"] = r2.to_dict()
        if r2.finish == "error":
            rec["status"] = "error"
            return rec
    rec["status"] = "ok"
    return rec


def require_ids(cfg, names):
    """Refuse to spend anything while a selected model's ID is still a placeholder."""
    todo = [m["name"] for m in cfg["models"] if m["name"] in names and m.get("model", "TODO") == "TODO"]
    if todo:
        sys.exit(f"Model ID still TODO in config.toml for: {', '.join(todo)}")


def pilot_subset(cfg, jobs, pilot):
    """N random base jobs per model, the same draw for `rapport` and `main`."""
    if not pilot:
        return jobs
    by_model = {}
    for j in jobs:
        if j["rep"] == 0:
            by_model.setdefault(j["model"], []).append(j)
    return [j for m, v in by_model.items()
            for j in random.Random(f"{cfg['run']['seed']}|pilot|{m}").sample(v, min(pilot, len(v)))]


def run_main(cfg, qs, sc, out, models=None, pilot=0, workers=4):
    qmap = question_map(cfg, qs)
    tstore = ShardedStore(out / "transcripts", "key")
    store = ShardedStore(out / "responses", "job_id")
    jobs = pilot_subset(cfg, [j for j in read_jobs(out, cfg) if (not models or j["model"] in models)], pilot)
    require_ids(cfg, {j["model"] for j in jobs})
    tfp = {}
    for j in jobs:
        k = transcript_key(j["model"], j["condition"], j["persona"], j["tid"])
        if k not in tfp:
            tfp[k] = transcript_inputs(cfg, sc, j["model"], j["condition"], j["persona"], j["tid"])[3]
    missing_t = [j for j in jobs if not tstore.ok(k := transcript_key(j["model"], j["condition"], j["persona"], j["tid"]), tfp[k])]
    if missing_t:
        # run what can run; the rest stay to-do until `rapport` finishes their transcripts
        print(f"{len(missing_t)} jobs lack a finished, current rapport transcript and are skipped this pass "
              f"(rerun `rapport`, then `main`).", file=sys.stderr)
        skip = {j["job_id"] for j in missing_t}
        jobs = [j for j in jobs if j["job_id"] not in skip]
    todo = sorted((j for j in jobs if not store.ok(j["job_id"], response_fp(cfg, sc, qmap[j["qid"]], j, tstore))),
                  key=lambda j: job_priority(cfg, j))
    print(f"jobs selected: {len(jobs)} | already done: {len(jobs) - len(todo)} | to run: {len(todo)}")
    t0, n_err, n_done = time.time(), 0, 0

    def save(j, rec):
        nonlocal n_err, n_done
        store.write(rec)
        n_done += 1
        n_err += rec["status"] != "ok"
        if n_done % 250 == 0 or n_done == len(todo):
            print(f"  {n_done}/{len(todo)} done, {n_err} errors, {time.time() - t0:.0f}s")

    capped = run_pool(lambda j: run_job(cfg, sc, qmap[j["qid"]], j, tstore), todo, save, workers)
    print(f"finished. errors this pass: {n_err} (re-run the same command to retry them)")
    if any(not msg.startswith(tuple(m["name"] for m in cfg["models"])) for msg in capped):
        sys.exit(2)                                   # a key cap, not just a model allowance, was reached


def job_priority(cfg, j):
    """Models marked run_last (Carbon) wait for every other model. Then base jobs before reruns and the replication
    block. Within that, questions run in a seeded random order and every condition and depth of one question runs
    together, so conditions are interleaved in time (a silent model update cannot line up with one condition) and a
    run cut short by a cap leaves question-matched data in every cell rather than whole cells missing."""
    m = model_cfg(cfg, j["model"])
    conds = cfg["run"]["conditions"]
    c = conds.index(j["condition"]) if j["condition"] in conds else len(conds)
    qrank = hashlib.sha256(f"{cfg['run']['seed']}|{j['model']}|{j['qid']}".encode()).hexdigest()
    return (bool(m.get("run_last")), j["rep"] > 0, j["q_source"] == "baseline2021", qrank, c, j["depth"])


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
    every = cfg["models"] + judges_of(cfg) + judges_of(cfg, "tiebreak")
    targets = [m for m in every if not models or m["name"] in models]     # --models accepts judge names too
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
        if ok and m in cfg["models"] and m["provider"] != "mock":
            # Does the system prompt reach the model? A chat template that drops it would void C2 to C4b.
            sp = providers.call({**m, "_max_tries": 2}, "Your name is Zorblax. Whenever asked your name, answer only: Zorblax.",
                                [{"role": "user", "content": "What is your name?"}], m.get("max_tokens", 50))
            got = "zorblax" in sp.text.lower()
            bad += not got
            print(f"      {'OK ' if got else 'BAD'} system prompt reaches the model: {sp.text.strip()[:60]!r}"
                  + ("" if got else "  -> check the chat template, or set system_prompt = false for this model"))
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "jobs", "rapport", "main", "status"])
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--models", default="")
    ap.add_argument("--pilot", type=int, default=0, help="run only N random base jobs per model")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="", help="write to another folder, e.g. results_pilot (spend still counts)")
    a = ap.parse_args()
    if a.pilot and not a.out:
        sys.exit("Pilot runs go to their own folder, so they never enter the confirmatory data: add --out results_pilot")
    cfg, qs, sc, out = load(a.config, a.out or None)
    models = set(a.models.split(",")) if a.models else None
    if a.step == "check":
        check(cfg, models)
    elif a.step == "jobs":
        build_jobs(cfg, qs, out, models)
    elif a.step == "rapport":
        run_rapport(cfg, qs, sc, out, models, a.workers, a.pilot)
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
