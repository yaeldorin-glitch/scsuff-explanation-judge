"""Agreement of a judge with reference labels (human, or another model) on the annotation sheet.

    python scripts/agreement.py --labels annotations/run01_reference_labels_claude.csv \
        --key annotations/run01_sheet_key.csv \
        --judge data/run01_qwen3-0.6b_imdb_n100/judge_pairs.csv --name v1-qwen8b
"""
import argparse
import csv
import json
from collections import Counter

import numpy as np


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in set(a) | set(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def auc(scores, positives):
    s, y = np.asarray(scores, float), np.asarray(positives, bool)
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :]))
                 / (len(pos) * len(neg)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True)
    p.add_argument("--key", default=None, help="sheet key with strata (v1_verdict, answer_kept)")
    p.add_argument("--judge", required=True, help="pairs CSV with sample_id, alt_index, verdict [, p_same]")
    p.add_argument("--name", default="judge")
    p.add_argument("--high-confidence-only", action="store_true")
    a = p.parse_args()

    labels = {(r["sample_id"], r["alt_index"]): r for r in csv.DictReader(open(a.labels, encoding="utf-8"))
              if r.get("label", "").strip()}
    if a.high_confidence_only:
        labels = {k: r for k, r in labels.items() if r.get("confidence", "high") == "high"}
    key = {}
    if a.key:
        key = {(r["sample_id"], r["alt_index"]): r for r in csv.DictReader(open(a.key, encoding="utf-8"))}
    judge = {(r["sample_id"], r["alt_index"]): r for r in csv.DictReader(open(a.judge, encoding="utf-8"))}

    ks = [k for k in labels if k in judge and judge[k]["verdict"].upper() in ("SAME", "DIFFERENT", "HOLDS", "BROKEN")]
    ref = np.array([labels[k]["label"].strip().upper() for k in ks])
    jv = np.array([{"HOLDS": "SAME", "BROKEN": "DIFFERENT"}.get(judge[k]["verdict"].upper(), judge[k]["verdict"].upper())
                   for k in ks])
    res = {"judge": a.name, "n": len(ks), "reference_fraction_SAME": float(np.mean(ref == "SAME")),
           "judge_fraction_SAME": float(np.mean(jv == "SAME")),
           "accuracy": float(np.mean(ref == jv)), "cohen_kappa": cohen_kappa(ref, jv),
           "confusion(ref->judge)": dict(Counter(f"{r}->{j}" for r, j in zip(ref, jv)))}
    if all(judge[k].get("p_same") not in (None, "") for k in ks):
        res["auc_p_same"] = auc([float(judge[k]["p_same"]) for k in ks], ref == "SAME")
    if key:
        by = {}
        for k, r, j in zip(ks, ref, jv):
            st = f"v1={key[k]['v1_verdict']},answer_kept={key[k]['answer_kept']}"
            by.setdefault(st, []).append((r, j))
        res["by_stratum"] = {st: {"n": len(v), "ref_SAME": sum(r == "SAME" for r, _ in v),
                                  "judge_SAME": sum(j == "SAME" for _, j in v),
                                  "agree": sum(r == j for r, j in v)} for st, v in sorted(by.items())}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
