"""Population estimate, from stratified reference labels, of how often the answer flips among rewrites
that keep the SAME evidence vs those that change it.

The annotation sheet samples pairs per stratum (v1 verdict x answer kept); each stratum's labelled
fraction SAME is scaled up to the stratum's full size. Bootstrap CI resamples labels within strata.

    python scripts/estimate_flip_rates.py --run data/run01_qwen3-0.6b_imdb_n100 \
        --verdicts data/run01_qwen3-0.6b_imdb_n100/judge_pairs.csv \
        --labels annotations/run01_reference_labels_claude.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scsjudge.analysis import answer_kept, load_verdicts  # noqa: E402
from scsjudge.data import load_run  # noqa: E402


def estimate(sizes, labels):
    """sizes: {stratum: N}; labels: {stratum: array of bool SAME}. stratum = (verdict, kept)."""
    same_flip = same_kept = diff_flip = diff_kept = 0.0
    for st, n in sizes.items():
        f = float(np.mean(labels[st]))
        kept = st[1]
        if kept:
            same_kept += n * f
            diff_kept += n * (1 - f)
        else:
            same_flip += n * f
            diff_flip += n * (1 - f)
    return {"flip_rate_same_evidence": same_flip / (same_flip + same_kept),
            "flip_rate_different_evidence": diff_flip / (diff_flip + diff_kept),
            "fraction_of_flips_with_same_evidence": same_flip / (same_flip + diff_flip),
            "fraction_same_evidence_overall": (same_flip + same_kept) / sum(sizes.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--verdicts", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--n-boot", type=int, default=5000)
    a = p.parse_args()
    run = load_run(a.run)
    ver = load_verdicts(run, a.verdicts)
    id2s = {s.id: s for s in run.samples}
    sizes, stratum_of = {}, {}
    for s, alt in run.pairs():
        v = ver.get((s.index, alt.alt_index), {}).get("verdict")
        k = answer_kept(s, alt)
        if v not in ("SAME", "DIFFERENT") or k is None:
            continue
        sizes[(v, k)] = sizes.get((v, k), 0) + 1
        stratum_of[(s.id, alt.alt_index)] = (v, k)
    labels = {}
    for r in csv.DictReader(open(a.labels, encoding="utf-8")):
        key = (int(r["sample_id"]), int(r["alt_index"]))
        if key in stratum_of and r["label"].strip():
            labels.setdefault(stratum_of[key], []).append(r["label"].strip().upper() == "SAME")
    missing = [st for st in sizes if st not in labels]
    if missing:
        raise SystemExit(f"no labels for strata {missing}")
    labels = {k: np.array(v) for k, v in labels.items()}
    point = estimate(sizes, labels)
    rng = np.random.default_rng(0)
    boots = [estimate(sizes, {k: rng.choice(v, len(v)) for k, v in labels.items()}) for _ in range(a.n_boot)]
    res = {"strata_sizes": {f"{k[0]},kept={k[1]}": n for k, n in sizes.items()},
           "labelled_per_stratum": {f"{k[0]},kept={k[1]}": [int(v.sum()), len(v)] for k, v in labels.items()},
           "overall_flip_rate": sum(n for k, n in sizes.items() if not k[1]) / sum(sizes.values())}
    for key, val in point.items():
        b = [x[key] for x in boots]
        res[key] = {"estimate": round(val, 4), "ci95": [round(float(np.percentile(b, 2.5)), 4),
                                                         round(float(np.percentile(b, 97.5)), 4)]}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
