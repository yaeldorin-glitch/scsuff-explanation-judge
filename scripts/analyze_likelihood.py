"""Analyse log g(e | x') (from scripts/explanation_likelihood.py) against answers, judges and labels.

    python scripts/analyze_likelihood.py --run data/run01_qwen3-0.6b_imdb_n100 \
        --lp data/run01_qwen3-0.6b_imdb_n100/explanation_logprobs.csv \
        --verdicts data/run01_qwen3-0.6b_imdb_n100/judge_pairs.csv \
        --labels annotations/run01_reference_labels_claude.csv --out results/run01_likelihood
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scsjudge.analysis import answer_kept, load_verdicts, p_original_answer, selection_null  # noqa: E402
from scsjudge.data import load_run  # noqa: E402
from scsjudge.likelihood import tempered_weights  # noqa: E402
from scsjudge.scoring import effective_sample_size, scs_score  # noqa: E402


def auc(scores, y):
    s, y = np.asarray(scores, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :]))
                 / (len(pos) * len(neg)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--lp", required=True)
    p.add_argument("--verdicts", default=None)
    p.add_argument("--labels", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--n-iter", type=int, default=2000)
    a = p.parse_args()

    run = load_run(a.run)
    rows = list(csv.DictReader(open(a.lp, encoding="utf-8")))
    base, alt, ctrl = {}, {}, {}
    for r in rows:
        sid, ai, kind = int(r["sample_id"]), int(r["alt_index"]), r["kind"]
        val = (float(r["lp_total"]), int(r["n_tokens"]))
        if kind == "orig_expl|orig_input":
            base[sid] = val
        elif kind == "orig_expl|alt_input":
            alt[(sid, ai)] = val
        elif kind.startswith("orig_expl|other_input"):
            ctrl[sid] = val

    # per-pair table
    pairs = []
    for s in run.samples:
        if s.id not in base:
            continue
        b_tot, n = base[s.id]
        for al in s.alternatives:
            if not al.valid or (s.id, al.alt_index) not in alt:
                continue
            t, _ = alt[(s.id, al.alt_index)]
            pairs.append({"s": s, "a": al, "d_total": t - b_tot, "d_mean": (t - b_tot) / n,
                          "kept": answer_kept(s, al), "p_orig": p_original_answer(s, al)})
    res = {"n_samples_scored": len(base), "n_pairs": len(pairs)}
    if not pairs:
        print("no pairs yet")
        return
    d_mean = np.array([q["d_mean"] for q in pairs])
    res["delta_per_token_alt"] = {"median": float(np.median(d_mean)), "q25": float(np.percentile(d_mean, 25)),
                                  "q75": float(np.percentile(d_mean, 75)),
                                  "fraction_alt_more_likely_than_orig": float(np.mean(d_mean > 0))}
    c = np.array([(ctrl[s] [0] - base[s][0]) / base[s][1] for s in ctrl if s in base])
    if len(c):
        res["delta_per_token_other_review_control"] = {
            "median": float(np.median(c)), "q25": float(np.percentile(c, 25)), "q75": float(np.percentile(c, 75))}
        res["auc_alt_vs_other_review"] = auc(np.r_[d_mean, c], np.r_[np.ones(len(d_mean)), np.zeros(len(c))])

    # does explanation likelihood predict the answer staying the same / F(y|x')?
    kept_known = [q for q in pairs if q["kept"] is not None]
    res["auc_delta_predicts_answer_kept"] = auc([q["d_mean"] for q in kept_known], [q["kept"] for q in kept_known])
    rho = stats.spearmanr(d_mean, [q["p_orig"] for q in pairs])
    res["spearman_delta_vs_F_orig_answer"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    # within answer-kept only (is there signal beyond the answer?)
    kk = [q for q in pairs if q["kept"] is True]
    if len(kk) > 10:
        r2 = stats.spearmanr([q["d_mean"] for q in kk], [q["p_orig"] for q in kk])
        res["spearman_delta_vs_F_orig_answer_within_kept"] = {"rho": float(r2.statistic), "p": float(r2.pvalue)}

    # agreement with judges / reference labels
    if a.verdicts:
        ver = load_verdicts(run, a.verdicts)
        jj = [(q, ver.get((q["s"].index, q["a"].alt_index), {}).get("verdict")) for q in pairs]
        jj = [(q, v) for q, v in jj if v in ("SAME", "DIFFERENT")]
        res["auc_delta_predicts_judge_SAME"] = auc([q["d_mean"] for q, _ in jj], [v == "SAME" for _, v in jj])
    if a.labels:
        lab = {(int(r["sample_id"]), int(r["alt_index"])): r["label"].strip().upper()
               for r in csv.DictReader(open(a.labels, encoding="utf-8")) if r.get("label", "").strip()}
        ll = [(q, lab[(q["s"].id, q["a"].alt_index)]) for q in pairs if (q["s"].id, q["a"].alt_index) in lab]
        res["n_labelled_pairs"] = len(ll)
        res["auc_delta_predicts_reference_SAME"] = auc([q["d_mean"] for q, _ in ll], [v == "SAME" for _, v in ll])

    # weighted SCSuff, w ∝ g(e|x')^beta  (beta=0 -> paper)
    by_sample = {}
    for q in pairs:
        by_sample.setdefault(q["s"].index, []).append(q)
    wres = {}
    for beta in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]:
        sc, ess = [], []
        for si, qs in by_sample.items():
            w = tempered_weights([q["d_total"] for q in qs], beta)
            sc.append(scs_score(qs[0]["s"].log_probs, [q["a"].log_probs for q in qs], w)[0])
            ess.append(effective_sample_size(w))
        wres[str(beta)] = {"scsuff": float(np.nanmean(sc)), "mean_ESS": float(np.mean(ess))}
    res["weighted_scsuff_by_beta"] = wres

    # hard filters on per-token delta, with the answer-matched null
    dmap = {(q["s"].index, q["a"].alt_index): q["d_mean"] for q in pairs}
    hres = {}
    for tau in [0.0, 0.1, 0.2, 0.3]:
        sel = lambda s, al, tau=tau: dmap.get((s.index, al.alt_index), -np.inf) >= -tau
        hres[f"delta_mean>=-{tau}"] = {
            "random_null": selection_null(run, sel, a.n_iter, 0, stratify_by_answer=False),
            "answer_matched_null": selection_null(run, sel, a.n_iter, 0, stratify_by_answer=True)}
    res["hard_filter"] = hres

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "likelihood_analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    with open(out / "pairs_with_delta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "alt_index", "delta_total", "delta_per_token", "answer_kept", "F_orig_answer_on_alt"])
        for q in pairs:
            w.writerow([q["s"].id, q["a"].alt_index, round(q["d_total"], 4), round(q["d_mean"], 5), q["kept"],
                        round(q["p_orig"], 5)])
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
