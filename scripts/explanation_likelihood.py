"""Compute log g(e | x) and log g(e | x'_j) with the evaluated model (CPU works for Qwen3-0.6B).

Writes one row per (sample, alternative) plus negative-control rows where the explanation of
sample i is scored on the ORIGINAL input of another sample (a different review).

    python scripts/explanation_likelihood.py --run data/run01_qwen3-0.6b_imdb_n100 \
        --out data/run01_qwen3-0.6b_imdb_n100/explanation_logprobs.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scsjudge.data import load_run  # noqa: E402
from scsjudge.likelihood import ExplanationScorer  # noqa: E402
from scsjudge.paper_prompts import task_prompt_for  # noqa: E402

FIELDS = ["sample_id", "alt_index", "kind", "lp_total", "n_tokens", "lp_mean"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=None, help="defaults to the run's evaluated model")
    p.add_argument("--limit", type=int, default=None, help="only the first N samples")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kinds", default="main", choices=["main", "reference", "all"],
                   help="main: g(e|x), g(e|x'), control; reference: g(e'|x') (model's own new explanation)")
    a = p.parse_args()
    do_main = a.kinds in ("main", "all")
    do_ref = a.kinds in ("reference", "all")

    run = load_run(a.run)
    model = a.model or run.model_name
    task = task_prompt_for(run.config.get("dataset_path"))
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    sc = ExplanationScorer(model)
    print(f"model={model} device={sc.device}", flush=True)

    samples = run.samples[: a.limit] if a.limit else run.samples
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(samples))
    while np.any(perm == np.arange(len(samples))):  # derangement: never the same review
        perm = rng.permutation(len(samples))

    out = Path(a.out)
    done = set()
    if out.exists():  # resume
        with open(out, encoding="utf-8") as f:
            done = {(r["sample_id"], r["alt_index"], r["kind"]) for r in csv.DictReader(f)}
    f = open(out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if not done:
        w.writeheader()

    def emit(sid, ai, kind, inp, expl):
        key = (str(sid), str(ai), kind)
        if key in done or inp is None or not expl:
            return
        r = sc.explanation_logprob(task, inp, expl)
        w.writerow({"sample_id": sid, "alt_index": ai, "kind": kind, "lp_total": f"{r.total:.4f}",
                    "n_tokens": r.n_tokens, "lp_mean": f"{r.mean:.5f}"})
        f.flush()

    t0 = time.time()
    for n, s in enumerate(samples):
        if do_main:
            # g(e | x): original explanation on the original input (inputs as the model saw them)
            emit(s.id, -1, "orig_expl|orig_input", s.input, s.explanation)
        for alt in s.alternatives:
            if not alt.valid:
                continue
            if do_main:
                # the main quantity: original explanation on the alternative input
                emit(s.id, alt.alt_index, "orig_expl|alt_input", alt.input, s.explanation)
            if do_ref:
                # reference: the model's own explanation on the alternative input
                emit(s.id, alt.alt_index, "alt_expl|alt_input", alt.input, alt.explanation)
        if do_main:
            # negative control: this explanation on a different review
            other = samples[perm[n]]
            emit(s.id, -2, f"orig_expl|other_input:{other.id}", other.input, s.explanation)
        el = time.time() - t0
        print(f"[{n + 1}/{len(samples)}] {el / 60:.1f} min, ~{el / (n + 1):.0f}s/sample", flush=True)
    f.close()


if __name__ == "__main__":
    main()
