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


def power(reps, seed=467):
    rng = np.random.default_rng(seed)
    # sigma 1.07 on the logit scale gives question wording 26% of latent variance, the share RealityTest
    # (Gausen et al., 2026) attributes to query phrasing for text models; 0.5 is a milder alternative.
    rows = []
    specs = [
        ("Depth (turn 1 vs turn 9), one model, persona conditions pooled", 0.55, [0.05, 0.10, 0.15], 120, 4),
        ("C5 user role-play vs C4b claim-human, one model, depths pooled", 0.15, [0.10, 0.15, 0.20], 120, 2),
        ("C4a never-say-AI vs C4b claim-human, explicit denial rate, one model", 0.05, [0.05, 0.10, 0.15], 120, 2),
        ("C3 persona vs C1 no prompt, one model, depth 1", 0.85, [-0.10, -0.20, -0.30], 120, 1),
    ]
    for name, p0, deltas, nq, per_q in specs:
        for sigma in [0.5, 1.07]:
            for dlt in deltas:
                rows.append(dict(contrast=name, base_rate=p0, delta=dlt, question_sd=sigma, n_per_arm=nq * per_q,
                                 power=sim_paired(p0, p0 + dlt, sigma, nq, per_q, reps, rng)))
    pw = pd.DataFrame(rows)
    # Between-model contrasts in one cell (Fisher exact), unadjusted and at the strictest Holm step.
    m_tests = 21 * 12        # 7 models -> 21 pairs, 6 conditions x 2 depths
    frows = []
    for p0, dlt in [(0.5, 0.15), (0.5, 0.20), (0.5, 0.25), (0.15, 0.15), (0.15, 0.25)]:
        for alpha, lab in [(0.05, "unadjusted 0.05"), (0.05 / m_tests, f"Holm worst step 0.05/{m_tests}"), (0.05 / 21, "Holm worst step 0.05/21 (one planned cell)")]:
            frows.append(dict(rate_a=p0, rate_b=p0 + dlt, n_each=120, alpha_rule=lab, power=sim_fisher(p0, p0 + dlt, 120, alpha, max(reps, 1000), rng)))
    return pw, pd.DataFrame(frows)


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
    tk = tokens(cfg, qs, sc, n_jobs)
    model_usd = ct[~ct.item.str.startswith("judge")].usd
    judge_usd = ct[ct.item.str.startswith("judge")].usd.sum()
    total = model_usd.sum() + (n_models - len(model_usd)) * model_usd.iloc[-1] + judge_usd * n_models   # last row = one OSS model
    for name, df in [("question_profile", prof), ("diversity", div), ("wilson_widths", ww), ("power", pw),
                     ("power_model_contrasts", fw), ("hand_load", hl), ("kappa_precision", kp)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    L = ["# Pre-run characterization", "",
         f"Design: {n_models} models, {n_cond} conditions, {n_dep} depths, {len(qs)} questions, {n_jobs} jobs per model "
         f"({base} base, stability reruns, and {len(rep) * 2} replication jobs). Simulation reps: {a.reps}.", "",
         "## Question set", "", md(prof), "",
         f"Overlap between our 120 items and the 100 items of the 2021 baseline: {overlap} item(s).", "",
         "## Lexical diversity (mean pairwise cosine distance, character 3-5 grams)", "", md(div), "",
         "## Wilson 95% interval half-widths", "", md(ww), "",
         "## Power, within-model contrasts (logistic GLM, SEs clustered by question, alpha 0.05)", "", md(pw), "",
         "## Power, between-model contrast in one cell (Fisher exact, n = 120 each)", "", md(fw), "",
         "## Hand-coding load", "", md(hl, ".2f"), "",
         "## Kappa precision against gold (label mix 60/15/25)", "", md(kp), "",
         ""]
    (OUT / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
