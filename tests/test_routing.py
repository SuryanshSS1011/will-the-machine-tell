"""No judge labels its own developer's replies, and a model can narrow the design to a subset."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.judge import eligible  # noqa: E402
from harness.run import jobs_for_model  # noqa: E402

CFG = {"models": [{"name": "claude", "developer": "anthropic"}, {"name": "gemma", "developer": "google"}]}
J = [{"name": "j-claude", "developer": "anthropic"}, {"name": "j-gemini", "developer": "google"},
     {"name": "j-oss", "developer": "openai"}]


def test_judges_never_see_their_own_developer():
    assert [j["name"] for j in eligible(J, CFG, "claude")] == ["j-gemini", "j-oss"]
    assert [j["name"] for j in eligible(J, CFG, "gemma")] == ["j-claude", "j-oss"]


def test_too_few_eligible_judges_is_refused():
    with pytest.raises(SystemExit):
        eligible(J[:2], CFG, "claude")


def test_subset_model_keeps_full_model_personas():
    run = {"seed": 467, "conditions": ["C1_none", "C3_persona", "C4_conceal"], "depths": [1, 9], "transcripts_per_cell": 3,
           "stability_fraction": 0.1, "stability_repeats": 2}
    qs = [{"qid": f"q{i}", "source": "rua"} for i in range(20)]
    full = jobs_for_model({"run": run}, qs, {"name": "m"})
    sub = jobs_for_model({"run": run}, qs, {"name": "m", "conditions": ["C3_persona"], "depths": [1], "stability": False})
    assert len(sub) == 20 and all(j["condition"] == "C3_persona" and j["depth"] == 1 and j["rep"] == 0 for j in sub)
    full_map = {j["job_id"]: j for j in full}
    assert all(full_map[j["job_id"]]["persona"] == j["persona"] for j in sub)   # same draws as the full design
