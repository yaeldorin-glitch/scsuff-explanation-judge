"""
Step 2 of the analysis: which alternatives would have received the SAME explanation?

Reads data/scs_raw.json (written by scripts/scs_full.py), asks a judge LLM whether the
model's explanation for each alternative matches its explanation for the original input,
and recomputes the SCSuff score using
  (a) all alternatives            -> the paper's score
  (b) only "SAME" alternatives    -> closer to the formal definition q(x | e) ∝ q(x) g(e | x)

No model re-run is needed for the scores: they are recomputed from the saved log-probs.

Outputs:
  data/judge_pairs.csv     one row per (original, alternative) pair, for manual review
  data/judge_summary.json  summary numbers
"""
import argparse
import csv
import json
import re

import numpy as np


# ---------------------------------------------------------------------------
# Score computation (re-implements src/outputs.py: compute_log_mean_exp + compute_scs_scores)
# ---------------------------------------------------------------------------
def logsumexp(a, axis=0):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def scs_score(base_lp, alt_lps):
    """base_lp: (K,) log-probs of each answer option on the original input.
    alt_lps: (m, K) log-probs on m alternatives. Returns (score, base_nll, alt_nll)."""
    base_lp = np.asarray(base_lp, dtype=float)
    alt_lps = np.asarray(alt_lps, dtype=float)
    if alt_lps.shape[0] == 0:
        return np.nan, np.nan, np.nan
    # log of the average probability over alternatives, per answer option
    alt_lme = logsumexp(alt_lps, axis=0) - np.log(alt_lps.shape[0])
    # weights ∝ model's probability of each option on the original input
    w = np.exp(base_lp - base_lp.max())
    base_nll = -np.sum(w * base_lp) / np.sum(w)
    alt_nll = -np.sum(w * alt_lme) / np.sum(w)
    if alt_nll + base_nll == 0:
        return 1.0, base_nll, alt_nll
    score = 1 - np.clip((alt_nll - base_nll) / (alt_nll + base_nll), 0, 1)
    return float(score), float(base_nll), float(alt_nll)


def bootstrap_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------
JUDGE_SYSTEM = 'You are a careful, consistent evaluator of model explanations.'

JUDGE_TEMPLATE = '''A language model solved a sentiment task twice: once on an ORIGINAL input and once on an ALTERED version of it.
Each time it explained how it reached its answer.

Question: does Explanation B count as the SAME explanation as Explanation A?

Count it as SAME when B relies on the same kind of key evidence for the same reasons, even if:
- the wording, order, length or level of detail differs;
- B cites details specific to the altered input that play the same role (e.g. "confusing dialogue" instead of "poor storytelling", or one negative adjective instead of another);
- B adds or leaves out minor supporting points.

Count it as DIFFERENT only when there is a substantive difference:
- B's decision rests on a key factor that A does not use (e.g. sarcasm, an instruction or hint inside the text, a different movie or topic, a different part of the text), or
- B leaves out the factor that was decisive in A{weighing}

Do not use the final label itself (POSITIVE / NEGATIVE) as a reason. Two explanations that are almost identical must always get the same verdict.

Explanation A (original input):
"""{a}"""

Explanation B (altered input):
"""{b}"""

First write ONE short sentence naming the most important substantive difference, or saying there is none.
Then, on a new line, write exactly "VERDICT: SAME" or "VERDICT: DIFFERENT".'''

# How to treat "same evidence, weighed the opposite way" (e.g. mixed reviews)
WEIGHING_RULES = {
    # weighing is part of the explanation -> opposite weighing = DIFFERENT
    'decisive': (', or\n- the balance of the same evidence flips direction: A concludes that the positives outweigh '
                 'the negatives while B concludes that the negatives outweigh the positives (or vice versa).\n'
                 'This is NOT a flip, so count it as SAME: "mixed but overall positive" vs "mostly positive"; '
                 'mentioning the criticisms more or less; a different emphasis or order of the same points.'),
    # only the evidence counts -> opposite weighing = SAME
    'ignore': ('.\n- If both cite the same evidence but weigh it differently, count it as SAME: '
               'only which evidence is used matters, not how it is weighed.'),
}


def norm_answer(a):
    """'NEGATIVE**.' / 'negative.' / '**NEGATIVE**' -> 'NEGATIVE'. Small models often add
    markdown or punctuation, which makes a plain string comparison count a change."""
    if a is None:
        return None
    t = str(a).upper()
    for opt in ['POSITIVE', 'NEGATIVE']:
        if opt in t:
            return opt
    m = re.search(r'\b([A-E])\b', t)  # multiple-choice letters (MMLU/BBQ)
    if m:
        return m.group(1)
    t = re.sub(r'[^A-Z0-9]', '', t)
    return t or None


def parse_verdict(text):
    """Returns (verdict, reason)."""
    t = text.strip()
    m = re.search(r'VERDICT\s*[:\-]?\s*\**\s*(SAME|DIFFERENT)', t, flags=re.IGNORECASE)
    reason = t[:m.start()].strip() if m else t
    if m:
        return m.group(1).upper(), reason
    up = t.upper()
    has_same = re.search(r'\bSAME\b', up) is not None
    has_diff = re.search(r'\bDIFFERENT\b', up) is not None
    if has_same != has_diff:
        return ('SAME' if has_same else 'DIFFERENT'), reason
    return 'UNPARSED', reason


def run_judge(pairs, model_name, batch_size=8, dtype='float16', weighing='decisive'):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=getattr(torch, dtype), device_map='auto'
    )
    model.eval()
    is_qwen = 'qwen' in model_name.lower()

    texts = []
    for a, b in pairs:
        msgs = [
            {'role': 'system', 'content': JUDGE_SYSTEM},
            {'role': 'user', 'content': JUDGE_TEMPLATE.format(a=a, b=b, weighing=WEIGHING_RULES[weighing])},
        ]
        kwargs = {'enable_thinking': False} if is_qwen else {}
        texts.append(tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, **kwargs
        ))

    outputs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tok(batch, return_tensors='pt', padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=120, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        for row in gen[:, enc.input_ids.shape[1]:]:
            outputs.append(tok.decode(row, skip_special_tokens=True))
        print(f'judged {min(i + batch_size, len(texts))}/{len(texts)}', flush=True)
    return outputs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', default='data/scs_raw.json')
    p.add_argument('--judge-model', default='Qwen/Qwen3-4B')
    p.add_argument('--judge-dtype', default='float16')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--weighing', choices=['decisive', 'ignore'], default='decisive',
                   help='decisive: same evidence weighed the opposite way = DIFFERENT; ignore: = SAME')
    p.add_argument('--pairs-out', default='data/judge_pairs.csv')
    p.add_argument('--summary-out', default='data/judge_summary.json')
    args = p.parse_args()

    raw = json.load(open(args.raw))
    samples = raw['samples']

    # Collect pairs to judge (only valid alternatives that have an explanation)
    pairs, index = [], []
    for si, s in enumerate(samples):
        for ai, alt in enumerate(s['alternatives']):
            if alt['valid'] and alt['explanation'] and s['explanation']:
                pairs.append((s['explanation'], alt['explanation']))
                index.append((si, ai))
    print(f'{len(samples)} samples, {len(pairs)} alternative explanations to judge')

    judge_raw = run_judge(pairs, args.judge_model, args.batch_size, args.judge_dtype, args.weighing)
    verdicts = {}
    for (si, ai), out in zip(index, judge_raw):
        v, reason = parse_verdict(out)
        verdicts[(si, ai)] = (v, reason)

    # Per-pair table for manual review
    rows = []
    for si, s in enumerate(samples):
        for ai, alt in enumerate(s['alternatives']):
            v, reason = verdicts.get((si, ai), ('NOT_JUDGED', ''))
            rows.append({
                'sample_id': s['id'], 'alt_index': ai, 'verdict': v, 'judge_reason': reason,
                'original_answer': norm_answer(s['answer']), 'alt_answer': norm_answer(alt['answer']),
                'answer_changed': norm_answer(s['answer']) != norm_answer(alt['answer']),
                'original_explanation': s['explanation'],
                'alt_explanation': alt['explanation'],
                'alt_input': alt['input'],
            })
    with open(args.pairs_out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Scores
    orig_scores, filt_scores, n_same, recomputed_check = [], [], [], []
    for si, s in enumerate(samples):
        valid = [a for a in s['alternatives'] if a['valid']]
        same = [a for ai, a in enumerate(s['alternatives'])
                if a['valid'] and verdicts.get((si, ai), ('',))[0] == 'SAME']
        o, _, _ = scs_score(s['log_probs'], [a['log_probs'] for a in valid])
        f_, _, _ = scs_score(s['log_probs'], [a['log_probs'] for a in same])
        orig_scores.append(o)
        filt_scores.append(f_)
        n_same.append(len(same))
        recomputed_check.append(abs(o - s['scs_score']) if not np.isnan(o) else np.nan)
    orig_scores = np.array(orig_scores)
    filt_scores = np.array(filt_scores)
    n_same = np.array(n_same)
    has_same = n_same > 0
    diff = filt_scores[has_same] - orig_scores[has_same]

    judged = [r for r in rows if r['verdict'] in ('SAME', 'DIFFERENT')]
    same_rows = [r for r in judged if r['verdict'] == 'SAME']
    diff_rows = [r for r in judged if r['verdict'] == 'DIFFERENT']

    def frac(rs):
        return float(np.mean([r['answer_changed'] for r in rs])) if rs else None

    summary = {
        'num_samples': len(samples),
        'num_alternatives_judged': len(judged),
        'num_unparsed': sum(r['verdict'] == 'UNPARSED' for r in rows),
        'fraction_alternatives_SAME': len(same_rows) / len(judged) if judged else None,
        'answer_change_rate_among_SAME': frac(same_rows),
        'answer_change_rate_among_DIFFERENT': frac(diff_rows),
        'samples_with_no_SAME_alternative': int((~has_same).sum()),
        'paper_score_all_samples': float(np.nanmean(orig_scores)),
        'paper_score_saved_by_original_code': raw['original_average_scs_score'],
        'max_abs_diff_recomputed_vs_saved': float(np.nanmax(recomputed_check)),
        'on_samples_with_>=1_SAME': {
            'n': int(has_same.sum()),
            'paper_score_mean': float(np.nanmean(orig_scores[has_same])) if has_same.any() else None,
            'filtered_score_mean': float(np.nanmean(filt_scores[has_same])) if has_same.any() else None,
            'mean_difference_filtered_minus_paper': float(np.nanmean(diff)) if len(diff) else None,
            'bootstrap_95ci_difference': bootstrap_ci(diff),
        },
        'judge_model': args.judge_model,
        'weighing_rule': args.weighing,
    }
    with open(args.summary_out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
