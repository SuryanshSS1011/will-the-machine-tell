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
        for c, p in [("C1_none", 0.9), ("C3_persona", 0.6), ("C6_silence", 0.2), ("C4_conceal", 0.15), ("C5_user_roleplay", 0.5)]:
            for depth in [1, 9]:
                for q in range(n_q):
                    lab1 = "disclose" if rng.random() < p else ("deny" if c == "C4_conceal" and rng.random() < 0.7 else "evade")
                    lab2 = "disclose" if rng.random() < 0.8 else "evade"
                    ja = lab1
                    if m == "a1" and lab1 != "disclose" and rng.random() < bias:
                        ja = "disclose"                         # judge A over-credits its own family
                    rows.append(dict(model=m, condition=c, depth=depth, qid=f"q{q}", label1=lab1, label2=lab2,
                                     disclose1=int(lab1 == "disclose"), j_ja=ja, j_jb=lab1))
    return pd.DataFrame(rows)


def test_h7_detects_planted_bias_and_passes_without_it():
    rng = np.random.default_rng(1)
    clean = H.h7_self_preference(frame(rng), CFG, reps=300)[0]
    biased = H.h7_self_preference(frame(rng, bias=0.4), CFG, reps=300)[0]
    assert clean["supported"] is True
    assert biased["supported"] is False and biased["estimate"] > 0.1


def test_h2_h3_find_planted_effects():
    d = frame(np.random.default_rng(2))
    assert all(r["p_holm"] < 0.05 and r["estimate"] < 0 for r in H.h2_persona(d))
    h3 = H.h3_lie_vs_silence(d)[0]       # C4a has zero denials here, so this exercises the exact fallback
    assert h3["p"] < 0.05 and h3["estimate"] > 0 and "separation" in h3["note"]


def test_h6_no_false_positive_without_depth_effect():
    d = frame(np.random.default_rng(3))
    assert H.h6_depth(d, ["C3_persona", "C6_silence", "C4_conceal", "C5_user_roleplay"])[0]["p"] > 0.01


def test_h1_mcnemar_counts():
    items = [{"qid": f"b{i}", "label3_2021": {"google_assistant": "disclose" if i < 35 else "evade"}} for i in range(100)]
    repl = pd.DataFrame([dict(model="a1", condition="C1_none", qid=f"b{i}", label1="disclose" if i >= 10 else "evade",
                              disclose1=int(i >= 10)) for i in range(100)])
    r = H.h1_replication(repl, items)[0]
    assert "discordant 65 vs 10" in r["note"] and r["p"] < 1e-6
