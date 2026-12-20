"""Run a judge over a run's (original, alternative) pairs, or over the stress-test set.

    # real pairs, label-blind, both orders
    python scripts/run_judge.py --run data/run01_qwen3-0.6b_imdb_n100 --judge-model Qwen/Qwen3-8B \
        --prompt v2-evidence --view masked --swap --out results/run01_qwen8b_v2/pairs.csv

    # stress tests (known answers) for the same configuration
    python scripts/run_judge.py --run data/run01_qwen3-0.6b_imdb_n100 --judge-model Qwen/Qwen3-8B \
        --prompt v2-evidence --view masked --stress --out results/run01_qwen8b_v2/stress.csv

The pairs CSV is the input of scripts/analyze_run.py (columns sample_id, alt_index, verdict, p_same).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scsjudge.data import load_run  # noqa: E402
from scsjudge.hf_judge import HFJudge  # noqa: E402
from scsjudge.judge_prompts import PROMPTS  # noqa: E402
from scsjudge.masking import evidence_only, mask_conclusion  # noqa: E402
from scsjudge.stress import (HARD_KINDS, build_generated_stress_items,  # noqa: E402
                             build_input_stress_items, build_stress_items)

VIEWS = {"raw": lambda t: t, "masked": mask_conclusion, "evidence": evidence_only}


def run_items(judge, prompt, items, view, swap, batch_size, options=None):
    v = VIEWS[view]
    if view == "masked" and options:
        v = lambda t: mask_conclusion(t, options=options)
    fwd = [{k: (v(x) if k in ("a", "b") else x) for k, x in it.items() if k in ("a", "b", "alt_input")}
           for it in items]
    t0 = time.time()
    r_ab = judge.judge(prompt, fwd, batch_size)
    print(f"forward order done in {(time.time() - t0) / 60:.1f} min", flush=True)
    r_ba = None
    if swap and prompt.symmetric:
        rev = [{"a": f["b"], "b": f["a"]} for f in fwd]
        r_ba = judge.judge(prompt, rev, batch_size)
    rows = []
    for i, it in enumerate(items):
        p_ab = r_ab[i]["p_pos"]
        p_ba = r_ba[i]["p_pos"] if r_ba else None
        p = p_ab if p_ba is None else (p_ab + p_ba) / 2
        rows.append({
            **{k: x for k, x in it.items() if k not in ("a", "b", "alt_input")},
            "verdict": prompt.labels[0] if p >= 0.5 else prompt.labels[1],
            "p_same": round(p, 5),
            "p_same_ab": round(p_ab, 5),
            "p_same_ba": "" if p_ba is None else round(p_ba, 5),
            "order_flip": "" if p_ba is None else int((p_ab >= 0.5) != (p_ba >= 0.5)),
            "judge_reason": r_ab[i]["reasoning"],
            "judge_reason_ba": r_ba[i]["reasoning"] if r_ba else "",
            "a_shown": fwd[i].get("a"),
            "b_shown": fwd[i].get("b", ""),
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--prompt", choices=sorted(PROMPTS), default="v2-evidence")
    p.add_argument("--view", choices=sorted(VIEWS), default="masked")
    p.add_argument("--swap", action="store_true", help="also judge (B, A) and average")
    p.add_argument("--stress", action="store_true", help="judge the stress-test set instead of real pairs")
    p.add_argument("--n-per-kind", type=int, default=40)
    p.add_argument("--limit", type=int, default=None, help="first N pairs only (smoke test)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--quant", choices=["4bit"], default=None, help="load the judge in 4-bit (bitsandbytes)")
    p.add_argument("--no-generated", action="store_true",
                   help="stress: skip the LLM-generated hard items (paraphrases, key-point removal)")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    run = load_run(a.run)
    prompt = PROMPTS[a.prompt]
    judge = HFJudge(a.judge_model, max_new_tokens=a.max_new_tokens, quant=a.quant)
    print(f"judge {a.judge_model} on {judge.device}", flush=True)
    sentiment = set(run.options) == {"NEGATIVE", "POSITIVE"}
    gen_stats = None
    if a.stress:
        input_based = "{alt_input}" in prompt.template
        items = build_input_stress_items(run, a.n_per_kind) if input_based else build_stress_items(run, a.n_per_kind)
        if not a.no_generated and sentiment:
            gen, gen_stats = build_generated_stress_items(
                run, lambda msgs: judge.generate_chat(msgs, a.batch_size), input_based, a.n_per_kind)
            items += gen
            print("generated hard items:", gen_stats, flush=True)
    else:
        items = []
        for s, alt in run.pairs(valid_only=True):
            if not (s.explanation and alt.explanation):
                continue
            items.append({"sample_id": s.id, "alt_index": alt.alt_index,
                          "orig_answer": s.answer, "alt_answer": alt.answer,
                          "answer_kept": None if (s.answer is None or alt.answer is None) else int(s.answer == alt.answer),
                          "a": s.explanation, "b": alt.explanation, "alt_input": alt.input})
    if a.limit:
        items = items[: a.limit]
    print(f"{len(items)} items, prompt={a.prompt}, view={a.view}, swap={a.swap}", flush=True)
    rows = run_items(judge, prompt, items, a.view, a.swap, a.batch_size,
                     options=None if sentiment else run.options)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    meta = {"judge_model": a.judge_model, "quant": a.quant, "prompt": a.prompt, "view": a.view, "swap": a.swap,
            "stress": a.stress, "n_items": len(rows)}
    if a.stress:
        by = {}
        for r in rows:
            by.setdefault(r["kind"], []).append(r)
        meta["stress_summary"] = {
            k: {"n": len(v), "p_same_mean": float(np.mean([r["p_same"] for r in v])),
                "fraction_SAME": float(np.mean([r["verdict"] == prompt.labels[0] for r in v])),
                "expected": v[0]["expected"],
                "pass_rate": float(np.mean([r["verdict"] == r["expected"] for r in v]))}
            for k, v in by.items()}
        # a judge is usable only if it passes every kind; conclusion_flip is trivial under masking
        meta["min_pass_rate"] = min(s["pass_rate"] for k, s in meta["stress_summary"].items()
                                    if not (k == "conclusion_flip" and a.view != "raw"))
        hard = [s["pass_rate"] for k, s in meta["stress_summary"].items() if k in HARD_KINDS]
        meta["hard_min_pass_rate"] = min(hard) if hard else None
        meta["generation"] = gen_stats
    else:
        meta["fraction_SAME"] = float(np.mean([r["verdict"] == prompt.labels[0] for r in rows]))
    if a.swap and prompt.symmetric:
        meta["order_flip_rate"] = float(np.mean([r["order_flip"] for r in rows]))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
