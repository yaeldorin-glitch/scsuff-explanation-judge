"""Build a blind annotation sheet: a stratified sample of (original, alternative) pairs with
label-masked explanations, shuffled, without any judge verdict or answer.

Strata = (v1 verdict) x (answer kept). Fill the `label` column with SAME / DIFFERENT (and
optionally `notes`), then score any judge against it with scripts/agreement.py.

    python scripts/make_annotation_sheet.py --run data/run01_qwen3-0.6b_imdb_n100 \
        --verdicts data/run01_qwen3-0.6b_imdb_n100/judge_pairs.csv --per-stratum 20 \
        --out annotations/run01_sheet.csv
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scsjudge.analysis import answer_kept, load_verdicts  # noqa: E402
from scsjudge.data import load_run  # noqa: E402
from scsjudge.masking import mask_conclusion  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--verdicts", required=True)
    p.add_argument("--per-stratum", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--key-out", default=None, help="hidden key file (stratum per item)")
    a = p.parse_args()

    run = load_run(a.run)
    ver = load_verdicts(run, a.verdicts)
    strata = {}
    for s, alt in run.pairs():
        v = ver.get((s.index, alt.alt_index), {}).get("verdict")
        if v not in ("SAME", "DIFFERENT") or not alt.explanation:
            continue
        strata.setdefault((v, answer_kept(s, alt)), []).append((s, alt))
    rng = random.Random(a.seed)
    chosen = []
    for key in sorted(strata, key=str):
        pool = strata[key]
        rng.shuffle(pool)
        chosen += [(key, s, alt) for s, alt in pool[: a.per_stratum]]
    rng.shuffle(chosen)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "sample_id", "alt_index", "explanation_A_masked", "explanation_B_masked",
                    "label", "notes"])
        for i, (_, s, alt) in enumerate(chosen):
            w.writerow([i, s.id, alt.alt_index, mask_conclusion(s.explanation),
                        mask_conclusion(alt.explanation), "", ""])
    key_out = Path(a.key_out) if a.key_out else out.with_name(out.stem + "_key.csv")
    with open(key_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "sample_id", "alt_index", "v1_verdict", "answer_kept"])
        for i, (key, s, alt) in enumerate(chosen):
            w.writerow([i, s.id, alt.alt_index, key[0], key[1]])
    print(f"{len(chosen)} items -> {out}  (strata sizes: "
          + ", ".join(f"{k}: {min(len(v), a.per_stratum)}/{len(v)}" for k, v in strata.items()) + ")")


if __name__ == "__main__":
    main()
