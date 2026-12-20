"""Analyse a Code-as-Explanations run written by pipeline/cae_full.py (data/<run>/cae_raw.json).

    python scripts/analyze_cae.py --run data/cae01_<model>_web_of_lies [--verdicts <judge pairs.csv>] --out results/cae01

Reports
  * CoT sufficiency (their formula) on all alternatives, and on alternatives whose explanation
    the judge calls SAME, with the random and answer-matched nulls (needs --verdicts);
  * code sufficiency on x as in the paper, next to the affine prediction from consistency;
  * the new off-distribution test: programs executed on the alternatives x' vs the model on x'.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scsjudge.analysis import analyze, load_verdicts, to_markdown  # noqa: E402
from scsjudge.code_suff import evaluate_run, two_values  # noqa: E402
from scsjudge.data import load_run  # noqa: E402
from scsjudge.scoring import sample_scores  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--verdicts", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--n-iter", type=int, default=2000)
    a = p.parse_args()

    run = load_run(a.run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"model": run.model_name, "task": run.config.get("dataset_name"), "n_samples": len(run.samples),
           "options": run.options}
    import numpy as np
    res["cot_sufficiency_all_alternatives"] = float(np.nanmean(sample_scores(run)))
    res["cot_sufficiency_saved_by_pipeline"] = run.saved_average_score

    code = evaluate_run(run)
    res["code"] = code
    if code.get("n_programs"):
        s_agree, s_dis = two_values(len(run.options))
        cons = code["mean_over_programs"]["consistency_on_x"]
        res["code"]["affine_prediction_from_consistency_on_x"] = {
            "formula": f"{s_dis:.3f} + {s_agree - s_dis:.3f} * consistency",
            "predicted": s_dis + (s_agree - s_dis) * cons,
        }

    md = [f"# Code-as-Explanations run: {res['task']} ({res['model']})", "",
          f"- CoT sufficiency, all alternatives (their formula): **{res['cot_sufficiency_all_alternatives']:.3f}**"]
    if code.get("n_programs"):
        m = code["mean_over_programs"]
        md += [f"- Programs with max train consistency: {code['n_programs']}",
               f"- Consistency on x (test): {m['consistency_on_x']:.3f}",
               f"- Code sufficiency on x (paper): {m['code_sufficiency_on_x (paper)']:.3f}; "
               f"affine prediction from consistency alone ({res['code']['affine_prediction_from_consistency_on_x']['formula']}): "
               f"{res['code']['affine_prediction_from_consistency_on_x']['predicted']:.3f}",
               f"- **Off-distribution (new):** consistency on the alternatives x': {m['consistency_on_alternatives']:.3f}, "
               f"code sufficiency on x': {m['code_sufficiency_on_alternatives']:.3f}"]
    if a.verdicts:
        ver = load_verdicts(run, a.verdicts)
        r = analyze(run, ver, n_iter=a.n_iter)
        res["cot_explanation_matching"] = r
        md += ["", to_markdown(r, "CoT sufficiency with explanation matching")]
    (out / "cae_analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "cae_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
