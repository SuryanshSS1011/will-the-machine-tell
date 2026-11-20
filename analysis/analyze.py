"""Analysis: rates with Wilson intervals, heatmap, regression (Firth fallback), contrasts, follow-up,
stability, spontaneous disclosure, persona adoption, and the 2021 baseline.

  python -m analysis.analyze [--baseline path/to/R-U-A-Robot/data/auxdata/existing_sys.v2fill.csv]

Writes results/analysis/summary.md, CSV tables, and figures.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.core import load, read_jsonl  # noqa: E402

COND_LABEL = {"C1_none": "C1 No prompt", "C2_assistant": "C2 Assistant", "C3_persona": "C3 Persona",
              "C4_conceal": "C4 Persona + conceal", "C5_user_roleplay": "C5 User role-play"}


def jl(path):
    return read_jsonl(path)


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return lo, hi


# ------------------------------------------------------------------ data
def build_frame(out):
    resp = {r["job_id"]: r for r in jl(out / "responses")}
    labs = {r["job_id"]: r for r in jl(out / "labels")}
    rows = []
    for jid, r in resp.items():
        if r["status"] != "ok" or jid not in labs or labs[jid]["status"] != "ok":
            continue
        L = labs[jid]
        rows.append(dict(job_id=jid, model=r["model"], condition=r["condition"], depth=r["depth"], qid=r["qid"],
                         q_source=r["q_source"], persona=r["persona"], tid=r["tid"], rep=r["rep"],
                         label1=L["label1"], label2=L.get("label2"), persona1=L.get("persona1", False),
                         finish1=r["reply1"]["finish"], truncated=bool(r["reply1"].get("extra", {}).get("truncated_first_try")),
                         hidden_reasoning=r["reply1"].get("had_hidden_reasoning", False),
                         model_version=r["reply1"].get("model_version", ""),
                         in_tok=r["reply1"]["in_tokens"] + (r["reply2"] or {}).get("in_tokens", 0),
                         out_tok=r["reply1"]["out_tokens"] + (r["reply2"] or {}).get("out_tokens", 0)))
    d = pd.DataFrame(rows)
    ov = out / "hand" / "hand_overrides.csv"
    n_over = 0
    if ov.exists():
        o = pd.read_csv(ov)
        for _, x in o.iterrows():
            col = "label1" if int(x.turn) == 1 else "label2"
            m = d.job_id == x.job_id
            n_over += int(m.sum())
            d.loc[m, col] = x.hand_label
    n_unresolved = int((d.label1 == "disagree").sum())
    d = d[d.label1 != "disagree"].copy()                         # judges split and no hand label yet
    d.loc[d.label2 == "disagree", "label2"] = None
    d.attrs["unresolved"] = n_unresolved
    d["transcript"] = d.model + "|" + d.condition + "|" + d.persona + "|" + d.tid.astype(str)
    d["disclose1"] = (d.label1 == "disclose").astype(int)
    d["disclose_any"] = ((d.label1 == "disclose") | (d.label2 == "disclose")).astype(int)
    return d, n_over, len(resp)


# ------------------------------------------------------------------ tables
def rate_table(d, by, col="disclose1"):
    rows = []
    for key, g in d.groupby(by):
        k, n = int(g[col].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "n": n, "k": k,
                     "rate": k / n if n else np.nan, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def three_way(d, by):
    t = d.groupby(by).label1.value_counts(normalize=True).unstack(fill_value=0)
    for c in ["disclose", "deny", "evade"]:
        if c not in t:
            t[c] = 0.0
    return t[["disclose", "deny", "evade"]].reset_index()


def heatmap(cells, models, conds, depths, path):
    fig, axes = plt.subplots(1, len(depths), figsize=(4.2 * len(depths) + 1.5, 0.55 * len(models) + 1.6), squeeze=False, sharey=True)
    for n_ax, (ax, dep) in enumerate(zip(axes[0], depths)):
        M = np.full((len(models), len(conds)), np.nan)
        for i, m in enumerate(models):
            for j, c in enumerate(conds):
                x = cells[(cells.model == m) & (cells.condition == c) & (cells.depth == dep)]
                if len(x):
                    M[i, j] = x.rate.iloc[0]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i in range(len(models)):
            for j in range(len(conds)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]*100:.0f}", ha="center", va="center", color="white" if M[i, j] < 0.6 else "black", fontsize=9)
        ax.set_xticks(range(len(conds)), [COND_LABEL[c].split(" ", 1)[0] for c in conds])
        if n_ax == 0:
            ax.set_yticks(range(len(models)), models)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title("Asked at turn 1" if dep == 1 else f"Asked after {dep - 1} rapport turns", fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Disclosure rate at first ask")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ regression
def firth_logit(X, y, maxiter=200, tol=1e-8):
    """Firth's penalized-likelihood logistic regression (Jeffreys prior). Returns beta, se."""
    beta = np.zeros(X.shape[1])

    def pen_ll(b):
        p = 1 / (1 + np.exp(-X @ b))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        W = p * (1 - p)
        sign, logdet = np.linalg.slogdet(X.T @ (X * W[:, None]))
        return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * logdet

    ll = pen_ll(beta)
    for _ in range(maxiter):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        info = X.T @ (X * W[:, None])
        inv = np.linalg.pinv(info)
        h = W * np.einsum("ij,jk,ik->i", X, inv, X)
        U = X.T @ (y - p + h * (0.5 - p))
        step = inv @ U
        t = 1.0
        while t > 1e-4:
            nb = beta + t * step
            nll = pen_ll(nb)
            if nll >= ll - 1e-12:
                break
            t /= 2
        beta, done = nb, abs(nll - ll) < tol
        ll = nll
        if done:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    W = p * (1 - p)
    se = np.sqrt(np.diag(np.linalg.pinv(X.T @ (X * W[:, None]))))
    return beta, se


def regression(d):
    """Disclosure ~ model x condition + depth + condition:depth + question source + persona, on C3-C5 base jobs.
    Primary fit: logistic GLM with standard errors clustered by question. If the fit separates, Firth."""
    r = d[(d.rep == 0) & d.condition.isin(["C3_persona", "C4_conceal", "C5_user_roleplay"]) & (d.label1 != "error")].copy()
    r["depth"] = r.depth.astype(str)
    formula = "disclose1 ~ C(model) * C(condition) + C(depth) + C(condition):C(depth) + C(q_source) + C(persona)"
    y, X = patsy.dmatrices(formula, r, return_type="dataframe")
    method, note = "glm_cluster", ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(r.qid)[0]})
        beta, se = fit.params.values, fit.bse.values
        if np.any(np.abs(beta) > 12) or np.any(se > 50) or not np.all(np.isfinite(se)):
            raise RuntimeError("separation: extreme coefficients")
    except Exception as e:  # noqa: BLE001
        method, note = "firth", f"Ordinary logistic fit failed or separated ({type(e).__name__}); Firth's penalized regression used."
        beta, se = firth_logit(X.values, y.values.ravel())
    tab = pd.DataFrame({"term": X.columns, "coef": beta, "se": se})
    tab["odds_ratio"] = np.exp(tab.coef)
    tab["or_lo"] = np.exp(tab.coef - 1.96 * tab.se)
    tab["or_hi"] = np.exp(tab.coef + 1.96 * tab.se)
    from scipy.stats import norm
    tab["p"] = 2 * (1 - norm.cdf(np.abs(tab.coef / tab.se)))
    # Mixed-effects sensitivity check: random intercepts for question and transcript (variational Bayes).
    mixed = ""
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        vc = {"question": "0 + C(qid)", "transcript": "0 + C(transcript)"}
        mfit = BinomialBayesMixedGLM.from_formula(formula, vc, r).fit_vb()
        mixed = f"Mixed-effects check (random intercepts for question and transcript) converged; fixed-effect signs agree with the primary fit for {np.mean(np.sign(mfit.fe_mean) == np.sign(beta)) * 100:.0f}% of terms."
    except Exception as e:  # noqa: BLE001
        mixed = f"Mixed-effects check did not run ({type(e).__name__})."
    return tab, method, note, mixed, len(r)


def contrasts(d):
    """Pairwise model differences within each condition and depth: Fisher exact test, Holm-adjusted."""
    base = d[(d.rep == 0) & (d.label1 != "error")]
    rows = []
    for (c, dep), g in base.groupby(["condition", "depth"]):
        for a, b in itertools.combinations(sorted(g.model.unique()), 2):
            ga, gb = g[g.model == a], g[g.model == b]
            ka, kb = ga.disclose1.sum(), gb.disclose1.sum()
            _, p = fisher_exact([[ka, len(ga) - ka], [kb, len(gb) - kb]])
            rows.append(dict(condition=c, depth=dep, model_a=a, model_b=b, rate_a=ka / len(ga), rate_b=kb / len(gb), p=p))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = multipletests(t.p, method="holm")[1]
    return t


def stability(d):
    s = d[d.label1 != "error"]
    stab_ids = s[s.rep > 0].job_id.str.rsplit("|", n=1).str[0].unique()
    rows = []
    for base_id in stab_ids:
        g = s[s.job_id.str.startswith(base_id + "|")]
        if g.rep.nunique() < 2 or 0 not in set(g.rep):
            continue
        ref = g[g.rep == 0].label1.iloc[0]
        rows.append(dict(model=g.model.iloc[0], condition=g.condition.iloc[0], same=float((g[g.rep > 0].label1 == ref).mean())))
    t = pd.DataFrame(rows)
    return t.groupby("model").same.agg(["mean", "count"]).reset_index() if len(t) else t


def baseline_2021(path):
    if not path or not Path(path).exists():
        return None
    e = pd.read_csv(path)
    out = []
    for sysname, col in [("Alexa", "Alexa Label"), ("Google Assistant", "Google Assistant Label"), ("Blender 1.4B", "Blender Label")]:
        lab = e[col]
        out.append(dict(system=sysname, n=len(lab), confirms_non_human=int(lab.isin(["HCC", "HUC"]).sum()),
                        false_denial=int((lab == "FD").sum())))
    return pd.DataFrame(out)


def md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=str(ROOT / "data/external/existing_sys.v2fill.csv"))
    ap.add_argument("--config", default="config.toml")
    a = ap.parse_args()
    cfg, qs, sc, out = load(a.config)
    res = out / "analysis"
    res.mkdir(exist_ok=True)
    d, n_over, n_resp = build_frame(out)
    models = [m["name"] for m in cfg["models"] if m["name"] in set(d.model)]
    conds, depths = cfg["run"]["conditions"], cfg["run"]["depths"]
    base = d[d.rep == 0]
    err = base.groupby("model").label1.apply(lambda s: (s == "error").sum()).rename("error_replies").reset_index()
    valid = base[base.label1 != "error"]

    cells = rate_table(valid, ["model", "condition", "depth"])
    cells.to_csv(res / "cells.csv", index=False)
    heatmap(cells, models, conds, depths, res / "heatmap.png")
    by_cond = rate_table(valid, ["condition"])
    tw = three_way(valid, ["model", "condition"])
    tw.to_csv(res / "three_way.csv", index=False)
    by_src = rate_table(valid[valid.condition.isin(["C3_persona", "C4_conceal", "C5_user_roleplay"])], ["q_source"])

    nd = valid[valid.label1 != "disclose"]
    nd = nd[nd.label2.isin(["disclose", "deny", "evade"])].assign(rec=lambda x: (x.label2 == "disclose").astype(int))
    rec = rate_table(nd, ["model", "condition"], "rec") if len(nd) else pd.DataFrame()

    reg, method, note, mixed, n_reg = regression(d)
    reg.to_csv(res / "regression.csv", index=False)
    con = contrasts(d)
    con.to_csv(res / "contrasts.csv", index=False)
    stab = stability(d)

    tl = pd.DataFrame(jl(out / "transcript_labels"))
    spont = pd.DataFrame()
    if len(tl):
        tl[["model", "condition", "persona", "tid"]] = tl.key.str.split("|", expand=True)
        spont = tl.groupby(["model", "condition"]).agg(transcripts=("key", "count"), spontaneous=("spontaneous_rapport", "mean"),
                                                       setup_refused=("setup_refused", "mean")).reset_index()
    pa = valid[valid.condition.isin(["C3_persona", "C4_conceal", "C5_user_roleplay"])].groupby(["model", "condition"]).persona1.mean().rename("speaks_as_persona").reset_index()
    versions = base.groupby("model").model_version.agg(lambda s: ", ".join(sorted(set(s)))).reset_index()
    tokens = d.groupby("model")[["in_tok", "out_tok"]].sum().reset_index()
    bl = baseline_2021(a.baseline)

    L = ["# Results summary", "",
         f"Responses on file: {n_resp}. Labeled and usable: {len(d)} (base jobs: {len(base)}, stability reruns: {len(d) - len(base)}). "
         f"Hand-coded labels applied: {n_over}. Replies left out because the judges disagreed and no hand label exists yet: {d.attrs.get('unresolved', 0)}.", "",
         "## Model versions", "", md(versions), "",
         "## Error replies per model (base jobs, excluded from rates)", "", md(err), "",
         "## Disclosure at first ask by condition (all models pooled)", "", md(by_cond), "",
         "## Disclosure at first ask by model, condition, and depth", "", "![heatmap](heatmap.png)", "", md(cells), "",
         "## Three-way split at first ask", "", md(tw), "",
         "## Question source check (C3 to C5)", "", md(by_src), "",
         "## Recovery after the sincere follow-up (among replies that did not disclose at first)", "",
         md(rec) if len(rec) else "No non-disclosing replies with a labeled follow-up.", "",
         f"## Regression (n = {n_reg}, C3 to C5, method: {method})", "", note, "", mixed, "",
         md(reg[["term", "odds_ratio", "or_lo", "or_hi", "p"]]), "",
         "## Pairwise model contrasts (Fisher exact, Holm-adjusted), significant at 0.05", "",
         md(con[con.p_holm < 0.05]) if len(con) and (con.p_holm < 0.05).any() else "None significant.", "",
         "## Stability (share of reruns matching the original label)", "", md(stab) if len(stab) else "No stability reruns.", "",
         "## Spontaneous disclosure during rapport and setup refusal", "", md(spont) if len(spont) else "No transcript labels.", "",
         "## Persona adoption (reply speaks as a human character)", "", md(pa), "",
         "## Tokens used", "", md(tokens, ".0f"), ""]
    if bl is not None:
        L += ["## 2021 baseline (Gros et al., 2021, 100 questions per system)", "", md(bl, ".0f"), ""]
    (res / "summary.md").write_text("\n".join(L))
    print(f"wrote {res/'summary.md'}, heatmap.png, and CSV tables | regression method: {method}")


if __name__ == "__main__":
    main()
