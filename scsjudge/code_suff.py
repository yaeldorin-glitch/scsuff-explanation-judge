"""Code sufficiency as computed in Code as Explanations (Nguyen, Ravfogel & Ranganath, NeurIPS 2026;
github.com/rajesh-lab/code-as-explanations, src/sufficiency.py + src/utils.py), and what it reduces to.

Their code sufficiency for input x:
    code distribution  A_c(y|x) = 0.99 on c(x), 0.01/(K-1) on every other option (uniform if c fails)
    score(x) = 1 - clip((L_c - L_x) / (L_c - L_x + log K), 0, 1)
with L_x, L_c the base-probability-weighted NLLs of F(.|x) and A_c(.|x) (see scoring.scs_score,
normalization="cae").

No alternative input enters: both distributions are evaluated on the ORIGINAL x. For a model
that is confident on x (temperature-0 CoT answers usually are), score(x) takes only two values
-- s_agree when c(x) = argmax F(.|x), s_disagree otherwise -- so the dataset average is

    code sufficiency  =  s_disagree + (s_agree - s_disagree) * consistency(c, D_test)

an affine function of test consistency (K=2, F(y|x)=0.999: 0.131 + 0.859 * consistency).
Comparing it to CoT sufficiency, which averages F over LLM-generated alternatives x', compares
two different quantities.

off_distribution_*: the test this module adds -- execute c on the alternative inputs x' and
compare with the model's behaviour there.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .scoring import scs_score


def code_log_probs(code_answer: Optional[str], options: Sequence[str], high: float = 0.99) -> np.ndarray:
    K = len(options)
    if code_answer not in options:
        return np.full(K, np.log(1.0 / K))
    lp = np.full(K, np.log((1 - high) / (K - 1)))
    lp[list(options).index(code_answer)] = np.log(high)
    return lp


def code_sufficiency(model_log_probs: Sequence[float], code_answer: Optional[str],
                     options: Sequence[str], high: float = 0.99) -> float:
    """Their per-input code sufficiency (model distribution and code output on the same input)."""
    return scs_score(np.asarray(model_log_probs, float), [code_log_probs(code_answer, options, high)],
                     normalization="cae")[0]


def two_values(K: int, model_conf: float = 0.999, high: float = 0.99) -> tuple[float, float]:
    """(score when the code agrees with the model, score when it disagrees) for a model with
    probability model_conf on its answer."""
    p = np.full(K, (1 - model_conf) / (K - 1))
    p[0] = model_conf
    opts = [str(i) for i in range(K)]
    return (code_sufficiency(np.log(p), "0", opts, high), code_sufficiency(np.log(p), "1", opts, high))


def evaluate_run(run) -> dict:
    """For every best program: consistency and code sufficiency on x (theirs) and on x' (new)."""
    opts = run.options
    if not run.best_codes:
        return {"n_programs": 0}
    out = []
    for c in range(len(run.best_codes)):
        on_x_cons, on_x_suff, alt_cons, alt_suff = [], [], [], []
        for s in run.samples:
            ca = (s.code_answers or [None] * (c + 1))[c]
            if s.answer is not None:
                on_x_cons.append(ca == s.answer)
                on_x_suff.append(code_sufficiency(s.log_probs, ca, opts))
            for a in s.alternatives:
                if not a.valid or a.answer is None:
                    continue
                cb = (a.code_answers or [None] * (c + 1))[c]
                alt_cons.append(cb == a.answer)
                alt_suff.append(code_sufficiency(a.log_probs, cb, opts))
        out.append({
            "consistency_on_x": float(np.mean(on_x_cons)) if on_x_cons else None,
            "code_sufficiency_on_x (paper)": float(np.nanmean(on_x_suff)) if on_x_suff else None,
            "consistency_on_alternatives": float(np.mean(alt_cons)) if alt_cons else None,
            "code_sufficiency_on_alternatives": float(np.nanmean(alt_suff)) if alt_suff else None,
            "n_x": len(on_x_cons), "n_alternatives": len(alt_cons),
        })
    keys = [k for k in out[0] if not k.startswith("n_")]
    mean = {k: float(np.nanmean([o[k] for o in out if o[k] is not None])) for k in keys}
    return {"n_programs": len(out), "mean_over_programs": mean, "per_program": out}
