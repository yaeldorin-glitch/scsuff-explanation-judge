from pathlib import Path

import numpy as np
import pytest

from scsjudge.analysis import selection_null
from scsjudge.data import load_run, norm_answer
from scsjudge.masking import MASK, flip_conclusion, mask_conclusion
from scsjudge.scoring import effective_sample_size, sample_scores, scs_score
from scsjudge.stress import build_stress_items

RUN = Path(__file__).resolve().parents[1] / "data" / "run01_qwen3-0.6b_imdb_n100"


@pytest.fixture(scope="module")
def run():
    return load_run(RUN)


def test_norm_answer():
    assert norm_answer("NEGATIVE**.") == "NEGATIVE"
    assert norm_answer("**positive**") == "POSITIVE"
    assert norm_answer("MIXED") is None
    assert norm_answer("POSITIVE or NEGATIVE") is None
    assert norm_answer(None) is None
    assert norm_answer("(B)", options=("A", "B", "C")) == "B"


def test_scs_identical_alternatives_score_one():
    lp = np.log([0.2, 0.8])
    assert scs_score(lp, [lp, lp])[0] == pytest.approx(1.0)


def test_scs_uniform_weights_equal_default():
    lp = np.log([0.3, 0.7])
    alts = [np.log([0.9, 0.1]), np.log([0.4, 0.6])]
    assert scs_score(lp, alts)[0] == pytest.approx(scs_score(lp, alts, [1, 1])[0])
    # all weight on the agreeing alternative scores higher than uniform
    assert scs_score(lp, alts, [0, 1])[0] > scs_score(lp, alts)[0]


def test_reproduces_saved_scores(run):
    ours = sample_scores(run)
    saved = np.array([s.scs_score_saved for s in run.samples])
    # saved values come from float16 GPU arithmetic -> small differences only
    assert np.nanmax(np.abs(ours - saved)) < 1e-3
    assert np.nanmean(ours) == pytest.approx(run.saved_average_score, abs=1e-4)


def test_ess():
    assert effective_sample_size([1, 1, 1, 1]) == pytest.approx(4)
    assert effective_sample_size([1, 0, 0]) == pytest.approx(1)


def test_mask_hides_verdict_keeps_evidence():
    t = ("1) The acting is praised as positive. 2) The plot is criticised as dull. "
         "Therefore, we can conclude the sentiment is **Positive**.")
    m = mask_conclusion(t)
    assert "**Positive**" not in m and MASK in m
    assert "The plot is criticised as dull" in m
    assert "praised as positive" in m  # evidence polarity stays


def test_mask_removes_all_explicit_labels(run):
    import re
    pat = re.compile(r"(sentiment|label)\s+(is|as)\s+(\*\*)?\s*(positive|negative)|\*\*\s*(positive|negative)", re.I)
    texts = [s.explanation for s in run.samples] + [a.explanation for _, a in run.pairs()]
    assert sum(bool(pat.search(mask_conclusion(t))) for t in texts) == 0


def test_flip_conclusion_masks_identically():
    t = "The film has great acting. Thus the sentiment is **Positive**."
    f = flip_conclusion(t)
    assert "Negative" in f and "great acting" in f
    assert mask_conclusion(f) == mask_conclusion(t)


def test_stress_items(run):
    items = build_stress_items(run, n_per_kind=5)
    kinds = {i["kind"] for i in items}
    assert kinds == {"identity", "shuffled", "conclusion_flip", "other_review_same_answer",
                     "other_review_other_answer"}
    assert all(i["a"] == i["b"] for i in items if i["kind"] == "identity")


def test_input_stress_items(run):
    from scsjudge.stress import build_input_stress_items
    items = build_input_stress_items(run, n_per_kind=5)
    assert {i["kind"] for i in items} == {"own_review", "other_review_same_answer", "other_review_other_answer"}
    assert all(not i["alt_input"].startswith("Passage:") and "\nQuestion:" not in i["alt_input"] for i in items)


def test_prompts_format():
    from scsjudge.judge_prompts import PROMPTS
    for p in PROMPTS.values():
        p.template.format(a="A", b="B", alt_input="X")  # no stray braces


def test_selection_null_all_selected_equals_paper(run):
    r = selection_null(run, lambda s, a: True, n_iter=3)
    assert r["selected_mean"] == pytest.approx(r["paper_mean_on_these_samples"])
    assert r["null_mean"] == pytest.approx(r["selected_mean"])
