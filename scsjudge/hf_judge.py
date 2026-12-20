"""LLM judge on Hugging Face transformers (GPU or CPU).

Improvements over the v1 notebook judge:
  * label-blind input views (masking.py) so the verdict cannot be read off the conclusion;
  * a probability p(SAME) from the next-token distribution after "VERDICT:" instead of a greedy
    string -> thresholds, calibration curves and ROC against reference labels become possible;
  * optional position swap (A,B) and (B,A): reports how often the verdict flips with order and
    averages the two probabilities;
  * stress tests (stress.py) with known answers to measure the judge before trusting it.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

import numpy as np

from .judge_prompts import JudgePrompt


class HFJudge:
    def __init__(self, model_name: str, dtype: Optional[str] = None, max_new_tokens: int = 256,
                 quant: Optional[str] = None):
        """quant='4bit' loads the model in NF4 with bitsandbytes (needs CUDA), so a 14B/32B judge
        fits on 2x T4."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        cuda = torch.cuda.is_available()
        if dtype is None:
            dtype = "float16" if cuda else "float32"
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {}
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=getattr(torch, dtype))
        elif quant:
            raise ValueError(f"unknown quant {quant!r}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=getattr(torch, dtype), device_map="auto" if cuda else None, **kw)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.max_new_tokens = max_new_tokens
        self.is_qwen = "qwen" in model_name.lower()

    # -- prompt construction ------------------------------------------------------------------
    def chat(self, prompt: JudgePrompt, **fields) -> str:
        msgs = [{"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.template.format(**fields)}]
        kw = {"enable_thinking": False} if self.is_qwen else {}
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    def _label_token_ids(self, labels: Sequence[str]) -> List[int]:
        ids = []
        for lab in labels:
            t = self.tok(" " + lab, add_special_tokens=False).input_ids
            ids.append(t[0])
        if len(set(ids)) != len(ids):
            raise ValueError(f"labels {labels} share a first token; choose other labels")
        return ids

    # -- model calls --------------------------------------------------------------------------
    def generate(self, texts: List[str], batch_size: int = 8) -> List[str]:
        torch = self.torch
        outs = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          temperature=None, top_p=None, top_k=None,
                                          pad_token_id=self.tok.pad_token_id)
            for row in gen[:, enc.input_ids.shape[1]:]:
                outs.append(self.tok.decode(row, skip_special_tokens=True))
        return outs

    def generate_chat(self, user_messages: List[str], batch_size: int = 8, max_new_tokens: int = 640,
                      system: str = "You are a careful writing assistant.") -> List[str]:
        """Free generation from plain user messages (used to write hard stress items)."""
        kw = {"enable_thinking": False} if self.is_qwen else {}
        chats = [self.tok.apply_chat_template([{"role": "system", "content": system},
                                               {"role": "user", "content": m}],
                                              tokenize=False, add_generation_prompt=True, **kw)
                 for m in user_messages]
        old, self.max_new_tokens = self.max_new_tokens, max_new_tokens
        try:
            outs = []
            for i in range(0, len(chats), batch_size):
                outs += self.generate(chats[i:i + batch_size], batch_size)
                print(f"  generating {min(i + batch_size, len(chats))}/{len(chats)}", flush=True)
            return outs
        finally:
            self.max_new_tokens = old

    def label_probs(self, texts: List[str], labels: Sequence[str], batch_size: int = 8) -> np.ndarray:
        """p(label_0) after each text, renormalised over the two labels' first tokens."""
        torch = self.torch
        ids = self._label_token_ids(labels)
        res = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits[:, ids], dim=-1)
            res.append(lp[:, 0].exp().cpu().numpy())
        return np.concatenate(res) if res else np.zeros(0)

    # -- full judgement -----------------------------------------------------------------------
    def judge(self, prompt: JudgePrompt, items: List[dict], batch_size: int = 8,
              progress: bool = True) -> List[dict]:
        """items: dicts with the template fields (a, b and/or alt_input).

        Returns per item: reasoning (str), p_pos (float), verdict (labels[0] / labels[1]).
        """
        chats = [self.chat(prompt, **it) for it in items]
        if prompt.reasoning:
            reasoning = []
            for i in range(0, len(chats), batch_size):
                reasoning += self.generate(chats[i:i + batch_size], batch_size)
                if progress:
                    print(f"  reasoning {min(i + batch_size, len(chats))}/{len(chats)}", flush=True)
            reasoning = [_cut_before_verdict(r) for r in reasoning]
            scored = [c + r + "\nVERDICT:" for c, r in zip(chats, reasoning)]
        else:
            reasoning = [""] * len(chats)
            scored = [c + "VERDICT:" for c in chats]
        p = self.label_probs(scored, prompt.labels, batch_size)
        return [{"reasoning": r, "p_pos": float(pp),
                 "verdict": prompt.labels[0] if pp >= 0.5 else prompt.labels[1]}
                for r, pp in zip(reasoning, p)]


def _cut_before_verdict(text: str) -> str:
    m = re.search(r"VERDICT", text, flags=re.IGNORECASE)
    t = text[: m.start()] if m else text
    return t.rstrip()
