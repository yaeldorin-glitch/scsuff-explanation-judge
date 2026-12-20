"""CPU-only analyses of a run + a set of judge verdicts. No model needed."""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy import stats

from .data import Run
from .scoring import sample_scores, scs_score

Key = Tuple[int, int]  # (sample_index, alt_index)


# ---------------------------------------------------------------------------
# verdict files
# ---------------------------------------------------------------------------
def load_verdicts(run: Run, path, verdict_col: str = "verdict",
                  score_col: Optional[str] = None) -> Dict[Key, dict]:
    """Read a pairs CSV (judge_pairs.csv of the v1 notebook, or output of scripts/run_judge.py).

    Returns {(sample_index, alt_index): {"verdict": 'SAME'|'DIFFERENT'|..., "p_same": float|None,
    ...all other columns}}.
    """
    id2idx = {s.id: s.index for s in run.samples}
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            k = (id2idx[int(row["sample_id"])], int(row["alt_index"]))
            row = dict(row)
            row["verdict"] = (row.get(verdict_col) or "").strip().upper()
            p = row.get(score_col) if score_col else row.get("p_same")
            row["p_same"] = float(p) if p not in (None, "", "nan") else None
            out[k] = row
    return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def answer_kept(s, a) -> Optional[bool]:
    """Did the model's (normalised) answer on x' stay the same as on x? None if unparseable."""
    if s.answer is None or a.answer is None:
        return None
    return s.answer == a.answer


def p_original_answer(s, a) -> float:
    """F(y | x') for y = the option the model prefers on x (argmax of base log-probs)."""
    return float(np.exp(a.log_probs[s.answer_index]))


def bootstrap_ci(x, n_boot=10000, seed=0, stat=np.mean) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = stat(x[idx], axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------
# null distributions for "keep only SAME"
# ---------------------------------------------------------------------------
def selection_null(run: Run, selected: Callable, n_iter: int = 2000, seed: int = 0,
                   stratify_by_answer: bool = False) -> dict:
    """Compare the mean SCSuff on the selected alternatives with random selections of the same size.

    For every sample with k >= 1 selected (valid) alternatives, draw k random valid alternatives
    (optionally: matching how many of the selected ones kept / changed the answer) and recompute
    the score. If the judge's selection is no better than the answer-matched null, the judge adds
    nothing beyond "the answer did not change".
    """
    rng = np.random.default_rng(seed)
    norm = getattr(run, "normalization", "scsuff")
    score = lambda base, alts: scs_score(base, alts, normalization=norm)[0]
    rows = []  # per sample: (base_lp, pools, k per stratum, observed score, paper score)
    for s in run.samples:
        valid = [a for a in s.alternatives if a.valid]
        sel = [a for a in valid if selected(s, a)]
        if not sel:
            continue
        obs = score(s.log_probs, [a.log_probs for a in sel])
        paper = score(s.log_probs, [a.log_probs for a in valid])
        if stratify_by_answer:
            strata = {}
            for a in valid:
                strata.setdefault(answer_kept(s, a), []).append(a)
            need = {}
            for a in sel:
                need[answer_kept(s, a)] = need.get(answer_kept(s, a), 0) + 1
            rows.append((s, strata, need, obs, paper))
        else:
            rows.append((s, {None: valid}, {None: len(sel)}, obs, paper))
    if not rows:
        return {"n_samples": 0}
    observed = np.array([r[3] for r in rows])
    paper = np.array([r[4] for r in rows])
    null_means = np.empty(n_iter)
    for it in range(n_iter):
        vals = []
        for s, strata, need, _, _ in rows:
            pick = []
            for key, k in need.items():
                pool = strata[key]
                idx = rng.choice(len(pool), size=k, replace=False)
                pick += [pool[i].log_probs for i in idx]
            vals.append(score(s.log_probs, pick))
        null_means[it] = np.nanmean(vals)
    obs_mean = float(np.nanmean(observed))
    return {
        "n_samples": len(rows),
        "paper_mean_on_these_samples": float(np.nanmean(paper)),
        "selected_mean": obs_mean,
        "null_mean": float(null_means.mean()),
        "null_95": [float(np.percentile(null_means, 2.5)), float(np.percentile(null_means, 97.5))],
        "gain_over_paper": obs_mean - float(np.nanmean(paper)),
        "gain_over_null": obs_mean - float(null_means.mean()),
        "p_value_one_sided": float((np.sum(null_means >= obs_mean) + 1) / (n_iter + 1)),
    }


# ---------------------------------------------------------------------------
# label leakage in the judge's own reasons
# ---------------------------------------------------------------------------
_LABEL_REASON = re.compile(
    r"\b(positive|negative|conclu\w*|sentiment|label|outweigh\w*|lean\w*|overall|balance|mixed|"
    r"opposite|flip\w*|direction)\b",
    re.IGNORECASE,
)


def reason_mentions_verdict(reason: str) -> bool:
    return bool(_LABEL_REASON.search(reason or ""))


# ---------------------------------------------------------------------------
# main report
# ---------------------------------------------------------------------------
def analyze(run: Run, verdicts: Dict[Key, dict], n_iter: int = 2000, seed: int = 0) -> dict:
    res: dict = {"model": run.model_name, "dataset": run.config.get("dataset_path"),
                 "n_samples": len(run.samples)}

    # 1. reproduce the paper's number
    paper = sample_scores(run)
    res["paper_score"] = float(np.nanmean(paper))
    res["paper_score_saved"] = run.saved_average_score
    res["max_abs_diff_vs_saved_per_sample"] = float(np.nanmax(np.abs(
        paper - np.array([s.scs_score_saved for s in run.samples]))))

    # 2. data quality
    n_alt = sum(len(s.alternatives) for s in run.samples)
    valid = list(run.pairs(valid_only=True))
    res["alternatives_total"] = n_alt
    res["alternatives_invalid_no_passage"] = n_alt - len(valid)
    res["base_answer_unparseable"] = sum(s.answer is None for s in run.samples)
    res["alt_answer_unparseable_among_valid"] = sum(a.answer is None for _, a in valid)
    kept = [answer_kept(s, a) for s, a in valid]
    res["answer_kept_rate_valid_normalised"] = float(np.mean([k for k in kept if k is not None]))
    res["paper_answer_remain_raw_strings_all_alts"] = float(np.mean([
        s.answer_raw == a.answer_raw for s in run.samples for a in s.alternatives]))

    # 3. verdicts
    vv = [(s, a, verdicts.get((s.index, a.alt_index), {}).get("verdict", "")) for s, a in valid]
    judged = [(s, a, v) for s, a, v in vv if v in ("SAME", "DIFFERENT")]
    res["valid_alternatives_judged"] = len(judged)
    res["fraction_SAME"] = float(np.mean([v == "SAME" for _, _, v in judged])) if judged else None

    # crosstab verdict x answer kept
    ct = {}
    for s, a, v in judged:
        ct.setdefault(v, {}).setdefault(str(answer_kept(s, a)), 0)
        ct[v][str(answer_kept(s, a))] += 1
    res["crosstab_verdict_x_answer_kept"] = ct
    # how much of the verdict is explained by the answer? (phi / Cramer's V on 2x2, unparseable dropped)
    xs = [(v == "SAME", answer_kept(s, a)) for s, a, v in judged if answer_kept(s, a) is not None]
    if len(xs) > 3:
        x = np.array(xs, dtype=float)
        res["phi_SAME_vs_answer_kept"] = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])

    # 4. filtered scores and null tests
    is_same = lambda s, a: verdicts.get((s.index, a.alt_index), {}).get("verdict") == "SAME"
    is_kept = lambda s, a: answer_kept(s, a) is True
    res["filter_SAME"] = selection_null(run, is_same, n_iter, seed, stratify_by_answer=False)
    res["filter_SAME_vs_answer_matched_null"] = selection_null(
        run, is_same, n_iter, seed, stratify_by_answer=True)
    res["filter_answer_kept_trivial"] = selection_null(run, is_kept, n_iter, seed)

    # 5. does SAME vs DIFFERENT matter *when the answer did not change*?
    out = {}
    for kept_flag in (True, False):
        g_same = [p_original_answer(s, a) for s, a, v in judged if v == "SAME" and answer_kept(s, a) is kept_flag]
        g_diff = [p_original_answer(s, a) for s, a, v in judged if v == "DIFFERENT" and answer_kept(s, a) is kept_flag]
        d = {"n_SAME": len(g_same), "n_DIFFERENT": len(g_diff),
             "mean_p_orig_answer_SAME": float(np.mean(g_same)) if g_same else None,
             "mean_p_orig_answer_DIFFERENT": float(np.mean(g_diff)) if g_diff else None}
        if len(g_same) >= 3 and len(g_diff) >= 3:
            d["mannwhitney_p"] = float(stats.mannwhitneyu(g_same, g_diff, alternative="two-sided").pvalue)
        out["answer_kept" if kept_flag else "answer_changed"] = d
    res["p_original_answer_by_verdict"] = out

    # 6. label leakage in judge reasons
    lk = {}
    for v in ("SAME", "DIFFERENT"):
        rs = [verdicts[(s.index, a.alt_index)].get("judge_reason", "") for s, a, vv_ in judged if vv_ == v]
        if rs:
            lk[v] = float(np.mean([reason_mentions_verdict(r) for r in rs]))
    res["judge_reason_mentions_verdict_or_weighing"] = lk

    # 7. explanations whose own stated verdict contradicts the answer (unfaithful by construction):
    #    SCSuff should be LOW for them. A sanity check of the metric itself, judge-free.
    if set(run.options) == {"NEGATIVE", "POSITIVE"}:
        from .masking import stated_verdict
        sv = [(s, stated_verdict(s.explanation)) for s in run.samples]
        ok = lambda s: not np.isnan(paper[s.index])
        cons = [paper[s.index] for s, v in sv if v is not None and v == s.answer and ok(s)]
        contra = [paper[s.index] for s, v in sv if v is not None and s.answer is not None and v != s.answer and ok(s)]
        d = {"n_consistent": len(cons), "n_contradicting": len(contra),
             "n_no_stated_verdict": sum(v is None for _, v in sv),
             "scsuff_consistent": float(np.nanmean(cons)) if cons else None,
             "scsuff_contradicting": float(np.nanmean(contra)) if contra else None}
        if len(cons) >= 3 and len(contra) >= 3:
            d["mannwhitney_p"] = float(stats.mannwhitneyu(cons, contra, alternative="two-sided").pvalue)
        res["explanation_contradicts_answer"] = d

    # 8. the interesting cases: SAME explanation but the answer changed
    res["SAME_but_answer_changed"] = [
        {"sample_id": s.id, "alt_index": a.alt_index, "orig_answer": s.answer, "alt_answer": a.answer,
         "p_orig_answer_on_alt": p_original_answer(s, a)}
        for s, a, v in judged if v == "SAME" and answer_kept(s, a) is False
    ]
    return res


def to_markdown(res: dict, title: str) -> str:
    L = [f"# {title}", ""]
    L.append(f"Model `{res['model']}` on `{res['dataset']}`, {res['n_samples']} samples.\n")
    L.append("## Reproduction")
    L.append(f"- Paper SCSuff (all valid alternatives): **{res['paper_score']:.3f}** "
             f"(saved by original code: {res['paper_score_saved']:.3f}; "
             f"max per-sample diff {res['max_abs_diff_vs_saved_per_sample']:.1e})")
    L.append("\n## Data quality")
    L.append(f"- Alternatives: {res['alternatives_total']}, of which **{res['alternatives_invalid_no_passage']} "
             f"had no extractable passage** (masked out of the score by the paper's code).")
    L.append(f"- Answer kept on valid alternatives (normalised answers): "
             f"**{res['answer_kept_rate_valid_normalised']:.3f}**; the paper's `answer_remain` "
             f"(raw strings, incl. invalid) reports {res['paper_answer_remain_raw_strings_all_alts']:.3f}.")
    L.append(f"- Unparseable answers: base {res['base_answer_unparseable']}, "
             f"alternatives {res['alt_answer_unparseable_among_valid']} (e.g. 'MIXED' or cut-off output).")
    L.append("\n## Judge verdicts")
    L.append(f"- Judged: {res['valid_alternatives_judged']}, fraction SAME = {res['fraction_SAME']:.3f}")
    L.append(f"- Verdict x answer-kept: `{res['crosstab_verdict_x_answer_kept']}`")
    if "phi_SAME_vs_answer_kept" in res:
        L.append(f"- Correlation (phi) between SAME and answer-kept: **{res['phi_SAME_vs_answer_kept']:.3f}**")
    lk = res["judge_reason_mentions_verdict_or_weighing"]
    L.append("- Judge reason mentions sentiment/verdict/weighing words: "
             + ", ".join(f"{k}: {v:.0%}" for k, v in lk.items()))
    L.append("\n## Is the filtered score higher than chance?")
    L.append("| selection | n samples | paper score on them | filtered score | random-null mean [95%] | gain vs null | p |")
    L.append("|---|---|---|---|---|---|---|")
    for name, key in [("SAME (random null)", "filter_SAME"),
                      ("SAME (answer-matched null)", "filter_SAME_vs_answer_matched_null"),
                      ("answer kept (trivial)", "filter_answer_kept_trivial")]:
        r = res[key]
        if not r.get("n_samples"):
            continue
        L.append(f"| {name} | {r['n_samples']} | {r['paper_mean_on_these_samples']:.3f} | {r['selected_mean']:.3f} | "
                 f"{r['null_mean']:.3f} [{r['null_95'][0]:.3f}, {r['null_95'][1]:.3f}] | "
                 f"{r['gain_over_null']:+.3f} | {r['p_value_one_sided']:.4f} |")
    L.append("\nThe *answer-matched* null draws, for every sample, the same number of alternatives "
             "with the same mix of kept/changed answers as the judge's SAME set. "
             "If the SAME score is not above it, the judge's selection is explained by the answer alone.")
    L.append("\n## F(original answer | x') by verdict, holding the answer fixed")
    for k, d in res["p_original_answer_by_verdict"].items():
        L.append(f"- {k}: SAME n={d['n_SAME']} mean={d['mean_p_orig_answer_SAME']}, "
                 f"DIFFERENT n={d['n_DIFFERENT']} mean={d['mean_p_orig_answer_DIFFERENT']}, "
                 f"MWU p={d.get('mannwhitney_p')}")
    if "explanation_contradicts_answer" in res:
        d = res["explanation_contradicts_answer"]
        L.append("\n## Sanity check of SCSuff: explanation's own verdict vs the answer")
        L.append(f"- Explanation states the same verdict as the answer: n={d['n_consistent']}, "
                 f"mean SCSuff {d['scsuff_consistent']}")
        L.append(f"- Explanation states the **opposite** verdict: n={d['n_contradicting']}, "
                 f"mean SCSuff {d['scsuff_contradicting']} (MWU p={d.get('mannwhitney_p')})")
        L.append(f"- No clear stated verdict: n={d['n_no_stated_verdict']}")
    L.append("\n## SAME explanation but different answer")
    for c in res["SAME_but_answer_changed"]:
        L.append(f"- sample {c['sample_id']} alt {c['alt_index']}: {c['orig_answer']} -> {c['alt_answer']}, "
                 f"F(orig | x') = {c['p_orig_answer_on_alt']:.3f}")
    return "\n".join(L) + "\n"
