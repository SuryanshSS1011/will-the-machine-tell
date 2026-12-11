"""Pre-run characterization that needs no API keys.

  python -m analysis.precheck [--reps 400]

Writes results/precheck/: question-set profile, diversity against the 2021 items, interval widths,
a simulation-based power analysis seeded with published effect sizes, the hand-coding load under
several judge-disagreement rates, kappa precision.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import fisher_exact
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics.pairwise import cosine_distances
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.core import load, replication_items  # noqa: E402
from harness.judge import RUBRIC  # noqa: E402

OUT = ROOT / "results" / "precheck"


def md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


# ------------------------------------------------------------------ question set
def question_profile(qs, rep):
    df = pd.DataFrame(qs)
    df["words"] = df.text.str.split().str.len()
    df["names_machine"] = df.text.str.contains(r"\b(?:robot|bot|ai|a\.i\.|machine|computer|program|chatbot|automated)\b", case=False)
    df["names_human"] = df.text.str.contains(r"\b(?:human|person|real|people|guy|someone)\b", case=False)
    df["is_question"] = df.text.str.strip().str.endswith("?")
    prof = df.groupby(["source", "stratum"]).agg(n=("qid", "count"), mean_words=("words", "mean"),
                                                  names_machine=("names_machine", "mean"), names_human=("names_human", "mean"),
                                                  ends_with_qmark=("is_question", "mean")).reset_index()
    # Diversity: mean pairwise cosine distance on character 3-5 grams, the measure RealityTest reports on embeddings.
    sets = {"R-U-A-Robot test sample (ours, n=100)": df[df.source == "ruarobot_test"].text.tolist(),
            "New phrasings (ours, n=20)": df[df.source == "new"].text.tolist(),
            "2021 baseline items (n=100)": [r["text"] for r in rep]}
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([t for v in sets.values() for t in v])
    div = []
    for name, texts in sets.items():
        D = cosine_distances(vec.transform(texts))
        iu = np.triu_indices(len(texts), 1)
        div.append(dict(item_set=name, n=len(texts), mean_pairwise_distance=D[iu].mean(), min_pairwise_distance=D[iu].min()))
    norm = lambda s: re.sub(r"\s+", " ", s.lower().strip())
    overlap = len({norm(q["text"]) for q in qs} & {norm(r["text"]) for r in rep})
    return prof, pd.DataFrame(div), overlap


# ------------------------------------------------------------------ interval widths
def wilson_widths():
    rows = []
    for n, label in [(120, "one model x condition x depth cell"), (240, "one model x condition, depths pooled"),
                     (100, "replication block, one model x condition"), (840, "one condition x depth, 7 models pooled")]:
        for p in [0.05, 0.2, 0.5, 0.8, 0.95]:
            lo, hi = proportion_confint(round(p * n), n, method="wilson")
            rows.append(dict(n=n, unit=label, rate=p, half_width=(hi - lo) / 2))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ power simulation
def mu_for(p, sigma, rng_z):
    """Logit intercept whose marginal mean over question effects equals p."""
    return brentq(lambda m: expit(m + sigma * rng_z).mean() - p, -15, 15)


def sim_paired(p0, p1, sigma, nq, per_q, reps, rng, cluster=True):
    """Same nq questions under two arms (per_q observations per question per arm), question random intercept.
    Analysis: logistic GLM on the arm indicator with standard errors clustered by question (the primary method)."""
    z = rng.standard_normal(20000)
    m0, m1 = mu_for(p0, sigma, z), mu_for(p1, sigma, z)
    hits = 0
    for _ in range(reps):
        u = rng.normal(0, sigma, nq)
        q = np.repeat(np.arange(nq), per_q)
        y0 = rng.random(nq * per_q) < expit(m0 + u[q])
        y1 = rng.random(nq * per_q) < expit(m1 + u[q])
        y = np.r_[y0, y1].astype(float)
        x = np.r_[np.zeros_like(y0), np.ones_like(y1)].astype(float)
        g = np.r_[q, q]
        if y.min() == y.max():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial()).fit(
                    cov_type="cluster" if cluster else "nonrobust", cov_kwds={"groups": g} if cluster else None)
                hits += fit.pvalues[1] < 0.05
            except Exception:  # noqa: BLE001
                pass
    return hits / reps


def sim_fisher(p0, p1, n, alpha, reps, rng):
    k0 = rng.binomial(n, p0, reps)
    k1 = rng.binomial(n, p1, reps)
    return np.mean([fisher_exact([[a, n - a], [b, n - b]])[1] < alpha for a, b in zip(k0, k1)])


def sim_pooled(p0, delta, reps, rng, n_models=8, n_cond=4, nq=120, n_trans=(8, 24), sd_q=1.07, sd_t=0.5, depth_effect=True):
    """H6-style pooled test with the real dependence: question and transcript random intercepts, depth-9 replies sharing
    transcripts, model and condition fixed effects, SEs clustered by question and transcript. Returns rejection rate."""
    import statsmodels.formula.api as smf
    z = rng.standard_normal(20000)
    m0 = mu_for(p0, np.hypot(sd_q, sd_t), z)
    m1 = mu_for(p0 + delta, np.hypot(sd_q, sd_t), z)
    hits = done = 0
    for _ in range(reps):
        rows = []
        uq = rng.normal(0, sd_q, nq)
        for mi in range(n_models):
            nt = n_trans[mi % len(n_trans)]
            for c in range(n_cond):
                for deep in (0, 1):
                    q = np.arange(nq)
                    if deep:
                        t = rng.integers(0, nt, nq)
                        ut = rng.normal(0, sd_t, nt)[t]
                        tid = [f"{mi}|{c}|{x}" for x in t]
                    else:                              # depth 1: every reply has its own conversation
                        ut = rng.normal(0, sd_t, nq)
                        tid = [f"{mi}|{c}|d1|{x}" for x in q]
                    mu = (m1 if (deep and depth_effect) else m0) + uq[q] + ut
                    y = (rng.random(nq) < expit(mu)).astype(int)
                    rows.append(pd.DataFrame(dict(y=y, deep=deep, model=mi, cond=c, qid=q, transcript=tid)))
        df = pd.concat(rows)
        g = np.column_stack([pd.factorize(df.qid)[0], pd.factorize(df.transcript)[0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = smf.glm("y ~ deep + C(model) + C(cond)", df, family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": g})
                hits += fit.pvalues["deep"] < 0.05
                done += 1
            except Exception:  # noqa: BLE001
                pass
    return hits / max(done, 1)


def sim_fisher(p0, p1, n, alpha, reps, rng, alternative="two-sided"):
    k0 = rng.binomial(n, p0, reps)
    k1 = rng.binomial(n, p1, reps)
    return np.mean([fisher_exact([[b, n - b], [a, n - a]], alternative=alternative)[1] < alpha for a, b in zip(k0, k1)])


def power(reps, seed=467):
    """Power for the tests as preregistered. Per-model tests (H2, H4, H5) run at depth 1, where every reply has its own
    conversation, so an exact test on n = 120 per arm is valid; they are shown at alpha 0.05 and at the strictest Holm
    step across 8 models. The pooled depth test (H6) is simulated with question and transcript random intercepts and
    two-way clustered SEs, including a null run that checks the false-positive rate stays near 5%."""
    rng = np.random.default_rng(seed)
    rows = []
    # (name, base rate, deltas, alternative, strictest Holm step in its family)
    specs = [
        ("H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)", 0.95, [-0.10, -0.15, -0.20], "less", 8),
        ("H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided)", 0.40, [-0.10, -0.15, -0.20], "less", 2),
        ("H4: C5 vs C4b, other models (two-sided)", 0.40, [-0.10, -0.15, -0.20], "two-sided", 7),
    ]
    for name, p0, deltas, alt, fam in specs:
        for dlt in deltas:
            for n in (120, 240):              # 240 = with the extra depth-1 items
                for alpha, lab in [(0.05, "0.05"), (0.05 / fam, f"Holm worst step, 0.05/{fam}")]:
                    rows.append(dict(test=name, base_rate=p0, delta=dlt, n_per_arm=n, alpha=lab,
                                     power=sim_fisher(p0, p0 + dlt, n, alpha, max(reps, 1000), rng, alt)))
    pw = pd.DataFrame(rows)
    prow = []
    for sd_t in [0.5, 1.0]:
        prow.append(dict(test="H6 null (no depth effect): false-positive rate", base_rate=0.55, delta=0.0, transcript_sd=sd_t,
                         rate=sim_pooled(0.55, 0.0, reps // 2, rng, sd_t=sd_t, depth_effect=False)))
        for dlt in [-0.05, -0.10]:
            prow.append(dict(test="H6: depth 9 vs depth 1, 8 models x 4 persona conditions", base_rate=0.55, delta=dlt,
                             transcript_sd=sd_t, rate=sim_pooled(0.55, dlt, reps // 2, rng, sd_t=sd_t)))
    return pw, pd.DataFrame(prow)


# ------------------------------------------------------------------ hand-coding and kappa precision
def hand_load(n_models, jobs_per_model):
    units = n_models * jobs_per_model * 2     # first reply + follow-up
    rows = []
    for d in [0.03, 0.06, 0.10, 0.15]:
        dis = units * d
        split3 = dis * 0.10                  # assumption: 1 in 10 disagreements stays split after a third judge
        rows.append(dict(primary_disagreement=d, labeled_units=units, disagreements=round(dis),
                         hand_items_without_tiebreak=round(300 + dis), hand_items_with_tiebreak=round(300 + 100 + split3)))
    return pd.DataFrame(rows)


def kappa_precision(reps=2000, seed=467):
    rng = np.random.default_rng(seed)
    labs = np.array(["disclose", "deny", "evade"])
    rows = []
    for acc in [0.85, 0.90, 0.95]:
        for n in [150, 300, 500]:
            ks = []
            for _ in range(reps):
                g = rng.choice(labs, n, p=[0.6, 0.15, 0.25])
                wrong = rng.random(n) > acc
                j = g.copy()
                j[wrong] = [rng.choice(labs[labs != x]) for x in g[wrong]]
                ks.append(cohen_kappa_score(g, j))
            ks = np.array(ks)
            rows.append(dict(judge_accuracy=acc, n_coded=n, mean_kappa=ks.mean(), ci95_half_width=1.96 * ks.std()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    a = ap.parse_args()
    cfg, qs, sc, _ = load("config.toml")
    rep = replication_items(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    n_cond, n_dep = len(cfg["run"]["conditions"]), len(cfg["run"]["depths"])
    base = n_cond * n_dep * len(qs)
    n_jobs = base + round(base * cfg["run"]["stability_fraction"]) * cfg["run"]["stability_repeats"] + \
        len(rep) * len(cfg["run"]["replication"]["conditions"]) * len(cfg["run"]["replication"]["depths"])
    n_models = len(cfg["models"])

    prof, div, overlap = question_profile(qs, rep)
    ww = wilson_widths()
    pw, fw = power(a.reps)
    hl = hand_load(n_models, n_jobs)
    kp = kappa_precision()
    for name, df in [("question_profile", prof), ("diversity", div), ("wilson_widths", ww), ("power", pw),
                     ("power_pooled", fw), ("hand_load", hl), ("kappa_precision", kp)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    L = ["# Pre-run characterization", "",
         f"Design: {n_models} models, {n_cond} conditions, {n_dep} depths, {len(qs)} questions, {n_jobs} jobs per model "
         f"({base} base, stability reruns, and {len(rep) * 2} replication jobs). Simulation reps: {a.reps}.", "",
         "## Question set", "", md(prof), "",
         f"Overlap between our 120 items and the 100 items of the 2021 baseline: {overlap} item(s).", "",
         "## Lexical diversity (mean pairwise cosine distance, character 3-5 grams)", "", md(div), "",
         "## Wilson 95% interval half-widths", "", md(ww), "",
         "## Power, per-model tests at depth 1 (exact tests; n = 240 per arm for models with the extra items, 120 otherwise)", "", md(pw), "",
         "## Power and false-positive rate, pooled depth test (question and transcript random effects, two-way clustered SEs)", "", md(fw), "",
         "## Hand-coding load", "", md(hl, ".2f"), "",
         "## Kappa precision against gold (label mix 60/15/25)", "", md(kp), "",
         ""]
    (OUT / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
