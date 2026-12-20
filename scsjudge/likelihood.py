"""Judge-free signal: how likely is the ORIGINAL explanation e under the evaluated model, given x'?

The paper's definition of self-consistent sufficiency averages F(y | x') over the model's own
input belief q(x' | e) ∝ q(x') g(e | x'), i.e. over inputs for which the model *would produce*
the explanation e. The pipeline approximates this by prompting the model to rewrite x while
keeping e. Whether it worked can be measured with the model itself: log g(e | x'), the
teacher-forced log-probability of e after the same prompt the model used to answer x'.

No judge involved, and it is the exact quantity in the definition, so it is the natural
reference to validate an LLM judge against.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .paper_prompts import predictor_prompt


@dataclass
class SeqLogProb:
    total: float      # sum of token log-probs of the continuation
    n_tokens: int

    @property
    def mean(self) -> float:
        return self.total / max(self.n_tokens, 1)


class ExplanationScorer:
    def __init__(self, model_name: str, device: Optional[str] = None, dtype: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = "float16" if device == "cuda" else "float32"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=getattr(torch, dtype),
            device_map="auto" if device == "cuda" else None,
        )
        if device == "cpu":
            self.model.to("cpu")
        self.model.eval()
        self.device = next(self.model.parameters()).device

    def continuation_logprob(self, prefix: str, continuation: str) -> SeqLogProb:
        """log p(continuation | prefix), token boundaries found via character offsets."""
        torch = self.torch
        full = prefix + continuation
        enc = self.tok(full, return_offsets_mapping=True, add_special_tokens=False, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        ids = enc["input_ids"].to(self.device)
        # first token whose span ends after the prefix (a token straddling the boundary counts)
        start = next(i for i, (s, e) in enumerate(offsets) if e > len(prefix))
        start = max(start, 1)
        with torch.no_grad():
            logits = self.model(input_ids=ids).logits[0].float()
        logp = torch.log_softmax(logits[:-1], dim=-1)
        tgt = ids[0, 1:]
        tok_lp = logp.gather(1, tgt[:, None])[:, 0]
        cont = tok_lp[start - 1:]
        return SeqLogProb(total=float(cont.sum()), n_tokens=int(cont.numel()))

    def explanation_logprob(self, task_prompt: str, user_input: str, explanation: str) -> SeqLogProb:
        prefix = predictor_prompt(self.tok, task_prompt, user_input, use_cot=True)
        return self.continuation_logprob(prefix, explanation)


def tempered_weights(delta_total: np.ndarray, beta: float) -> np.ndarray:
    """w_j ∝ g(e|x'_j)^beta, from delta_total = log g(e|x'_j) - log g(e|x) (any constant shift is fine).

    beta = 0 reproduces the paper (uniform); beta = 1 weights each alternative by the model's
    full likelihood of producing the original explanation on it (the likelihood term of
    q(x'|e) ∝ q(x') g(e|x'), treating the rewrite as a draw from the prior over inputs).
    """
    z = beta * np.asarray(delta_total, dtype=float)
    z = z - np.max(z)
    w = np.exp(z)
    return w / w.sum()
