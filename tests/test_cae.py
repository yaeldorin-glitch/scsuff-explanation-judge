import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scsjudge.code_suff import code_sufficiency, evaluate_run, two_values
from scsjudge.data import load_run
from scsjudge.masking import MASK, mask_conclusion
from scsjudge.scoring import sample_scores, scs_score

ROOT = Path(__file__).resolve().parents[1]


def test_their_formula_two_values():
    agree, disagree = two_values(2, model_conf=0.999)
    assert agree == pytest.approx(0.990, abs=1e-3)
    assert disagree == pytest.approx(0.131, abs=1e-3)


def test_code_sufficiency_is_affine_in_consistency():
    rng = np.random.default_rng(0)
    opts = ["No", "Yes"]
    base = np.log([0.999, 0.001])  # model answers "No" confidently
    a, d = two_values(2, 0.999)
    for cons in (0.3, 0.6, 0.9):
        agree = rng.random(400) < cons
        s = [code_sufficiency(base, "No" if g else "Yes", opts) for g in agree]
        assert np.mean(s) == pytest.approx(d + (a - d) * agree.mean(), abs=1e-9)


def test_failed_program_scores_between():
    base = np.log([0.999, 0.001])
    s = code_sufficiency(base, None, ["No", "Yes"])
    assert two_values(2)[1] < s < two_values(2)[0]


def test_cae_normalisation_differs_from_scsuff():
    base = np.log([0.9, 0.1])
    alts = [np.log([0.5, 0.5])]
    assert scs_score(base, alts, normalization="cae")[0] != pytest.approx(scs_score(base, alts)[0])


def test_mask_options():
    t = "Bob lies, so Sherrie tells the truth. So the answer is **Yes**."
    m = mask_conclusion(t, options=["No", "Yes"])
    assert "Yes" not in m and MASK in m and "Bob lies" in m
    t2 = "Therefore the correct option is (B)."
    assert "(B)" not in mask_conclusion(t2, options=["(A)", "(B)", "(C)"])


@pytest.fixture()
def fake_cae_run(tmp_path):
    opts = ["No", "Yes"]
    samples = []
    rng = np.random.default_rng(1)
    for i in range(6):
        ans = opts[i % 2]
        lp = np.log([0.999, 0.001]) if ans == "No" else np.log([0.001, 0.999])
        alts = []
        for j in range(3):
            flip = rng.random() < 0.3
            alt_ans = ans if not flip else opts[1 - opts.index(ans)]
            alp = lp if not flip else lp[::-1]
            alts.append({"input": f"alt {i}.{j}", "valid": True, "explanation": f"steps {i}",
                         "answer": alt_ans, "log_probs": alp.tolist(), "alteration_generation": "",
                         "code_answers": [ans]})  # program ignores the rewrite
        samples.append({"id": i, "input": f"x {i}", "target": ans, "explanation": f"steps {i}",
                        "answer": ans, "log_probs": lp.tolist(), "scs_score": 0.0,
                        "code_answers": [ans], "alternatives": alts})
    raw = {"config": {"model_name": "fake", "dataset_name": "web_of_lies"}, "valid_options": opts,
           "task_prompt": "", "best_codes": ["def solve(x):\n    return 'No'"], "samples": samples}
    d = tmp_path / "cae_fake"
    d.mkdir()
    (d / "cae_raw.json").write_text(json.dumps(raw), encoding="utf-8")
    return d


def test_load_and_evaluate_cae(fake_cae_run):
    run = load_run(fake_cae_run)
    assert run.normalization == "cae" and run.options == ["No", "Yes"]
    assert np.all(np.isfinite(sample_scores(run)))
    r = evaluate_run(run)
    m = r["mean_over_programs"]
    assert m["consistency_on_x"] == 1.0
    assert m["consistency_on_alternatives"] < 1.0  # the model flips on some x', the program does not


def test_analyze_cae_script(fake_cae_run, tmp_path):
    out = tmp_path / "res"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_cae.py"), "--run", str(fake_cae_run),
                    "--out", str(out)], check=True, capture_output=True)
    res = json.loads((out / "cae_analysis.json").read_text(encoding="utf-8"))
    assert res["code"]["n_programs"] == 1
