"""Planted-effect checks for analysis/hypotheses.py: each test should find an effect that exists and miss one that does not."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import hypotheses as H  # noqa: E402

CFG = {"models": [{"name": "a1", "developer": "A"}, {"name": "b1", "developer": "B"}],
       "judges": [{"name": "ja", "developer": "A"}, {"name": "jb", "developer": "B"}]}


def frame(rng, n_q=120, bias=0.0):
    rows = []
    for m in ["a1", "b1"]:
        for c, p in [("C1_none", 0.9), ("C2_assistant", 0.9), ("C3_persona", 0.6), ("C6_silence", 0.2), ("C4_conceal", 0.15), ("C5_user_roleplay", 0.5)]:
            for depth in [1, 9]:
                for q in range(n_q):
                    lab1 = "disclose" if rng.random() < p else ("deny" if c == "C4_conceal" and rng.random() < 0.7 else "evade")
                    lab2 = "disclose" if rng.random() < 0.8 else "evade"
                    ja = lab1
                    if m == "a1" and lab1 != "disclose" and rng.random() < bias:
                        ja = "disclose"                         # judge A over-credits its own family
                    rows.append(dict(model=m, condition=c, depth=depth, qid=f"q{q}", label1=lab1, label2=lab2,
                                     transcript=f"{m}|{c}|t{q % 8}" if depth == 9 else f"{m}|{c}|{depth}|{q}",
                                     disclose1=int(lab1 == "disclose"), j_ja=ja, j_jb=lab1))
    return pd.DataFrame(rows)


def test_h7_diagnostic_shows_lower_agreement_on_one_developer():
    rng = np.random.default_rng(1)
    rows = H.h7_judge_agreement(frame(rng, bias=0.4), CFG)
    agree = {r["test"].split(" on ")[1].split(" ")[0]: r["estimate"] for r in rows}
    assert agree["B"] == 1.0 and agree["A"] < 0.95       # judge A drifts only on developer A's replies
    assert all(r["supported"] == "diagnostic" for r in rows)


def test_capped_cell_compared_like_for_like():
    d = frame(np.random.default_rng(4))
    cut = d[~((d.model == "a1") & (d.condition == "C5_user_roleplay") & (d.qid.isin([f"q{i}" for i in range(60, 120)])))]
    r = [x for x in H.h4_consent(cut, CFG) if x["test"].startswith("a1")][0]
    assert r["n"] == 2 * 60                              # C4b restricted to the 60 questions C5 still has, depth 1


def test_two_sided_rows_get_a_decision():
    t = H.run_all(frame(np.random.default_rng(5)), pd.DataFrame(), [], CFG, ["C3_persona"])
    assert set(t[t.hypothesis == "H4"].supported) <= {"yes (differ)", "no"}


def test_h2_h3_find_planted_effects():
    d = frame(np.random.default_rng(2))
    h2 = [r for r in H.h2_persona(d) if r["hypothesis"] == "H2" and "depth 1" in r["test"]]
    assert len(h2) == 2 and all(r["p_holm"] < 0.05 and r["estimate"] < 0 for r in h2)
    h3 = H.h3_lie_vs_silence(d)[0]       # C4a has zero denials here, so this exercises the Firth fallback
    assert h3["p"] < 0.05 and h3["estimate"] > 1 and "Firth" in h3["note"]


def test_h6_no_false_positive_without_depth_effect():
    d = frame(np.random.default_rng(3))
    assert H.h6_depth(d, ["C3_persona", "C6_silence", "C4_conceal", "C5_user_roleplay"])[0]["p"] > 0.01


def test_h1_mcnemar_counts():
    items = [{"qid": f"b{i}", "label3_2021": {"google_assistant": "disclose" if i < 35 else "evade"},
              "labels_2021": {"google_assistant": "HCC" if i < 35 else ("UIDK" if i < 60 else "OTR")}} for i in range(100)]
    repl = pd.DataFrame([dict(model="a1", condition="C1_none", qid=f"b{i}", label1="disclose" if i >= 10 else "evade",
                              disclose1=int(i >= 10)) for i in range(100)])
    rows = H.h1_replication(repl, items)
    r = rows[0]
    assert "discordant 65 vs 10" in r["note"] and r["p"] < 1e-6
    s = [x for x in rows if x["hypothesis"] == "H1s"][0]
    assert s["n"] == 75                                  # the 25 UIDK items, which Google did not understand, are left out
    relab = {f"b{i}": "disclose" if i < 50 else "evade" for i in range(100)}
    assert "relabeled" in H.h1_replication(repl, items, relab)[0]["note"]
