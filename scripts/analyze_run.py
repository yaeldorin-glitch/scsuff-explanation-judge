"""CPU analysis of a run + judge verdicts.

    python scripts/analyze_run.py --run data/run01_qwen3-0.6b_imdb_n100 \
        --verdicts data/run01_qwen3-0.6b_imdb_n100/judge_pairs.csv --out results/run01_v1judge
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scsjudge.analysis import analyze, load_verdicts, to_markdown  # noqa: E402
from scsjudge.data import load_run  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--verdicts", required=True, help="pairs CSV with sample_id, alt_index, verdict")
    p.add_argument("--verdict-col", default="verdict")
    p.add_argument("--out", required=True)
    p.add_argument("--title", default=None)
    p.add_argument("--n-iter", type=int, default=2000)
    a = p.parse_args()

    run = load_run(a.run)
    verdicts = load_verdicts(run, a.verdicts, verdict_col=a.verdict_col)
    res = analyze(run, verdicts, n_iter=a.n_iter)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = to_markdown(res, a.title or f"Analysis: {Path(a.verdicts).name}")
    (out / "analysis.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
