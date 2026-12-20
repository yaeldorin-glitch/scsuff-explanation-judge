"""Loading runs written by pipeline/scs_full.py (data/<run>/scs_raw.json) and flattening them."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np


def norm_answer(a, options=("NEGATIVE", "POSITIVE")) -> Optional[str]:
    """Map a raw extracted answer ('NEGATIVE**.', 'positive.', '**B**') to one option, or None.

    The paper's code compares raw strings, so 'NEGATIVE**.' != 'NEGATIVE' counts as an answer
    change. Anything that is not exactly one option (e.g. 'MIXED', 'NONE') maps to None.
    """
    if a is None:
        return None
    for o in options:  # already an option (e.g. matched by the pipeline): keep it
        if str(a).strip().lower() == str(o).strip().lower():
            return o
    t = str(a).upper()
    hits = [o for o in options if re.search(rf"\b{re.escape(o.upper())}\b", t)]
    if len(hits) == 1:
        return hits[0]
    if len(options[0]) == 1:  # multiple-choice letters
        m = re.search(r"\b([A-E])\b", t)
        if m and m.group(1) in options:
            return m.group(1)
    return None


@dataclass
class Alternative:
    sample_index: int
    alt_index: int
    input: Optional[str]
    explanation: Optional[str]
    answer_raw: Optional[str]
    answer: Optional[str]
    log_probs: np.ndarray
    valid: bool  # the alteration produced a passage (paper masks invalid ones out of the score)
    code_answers: Optional[list] = None  # Code-as-Explanations runs: each best program's output on x'


@dataclass
class Sample:
    index: int
    id: int
    input: str
    target: str
    explanation: Optional[str]
    answer_raw: Optional[str]
    answer: Optional[str]
    log_probs: np.ndarray
    scs_score_saved: float
    alternatives: List[Alternative] = field(default_factory=list)
    code_answers: Optional[list] = None  # Code-as-Explanations runs: each best program's output on x

    @property
    def answer_index(self) -> int:
        """Index of the option the model prefers on the original input (argmax log-prob)."""
        return int(np.argmax(self.log_probs))


@dataclass
class Run:
    path: Path
    config: dict
    options: List[str]
    samples: List[Sample]
    saved_average_score: float
    normalization: str = "scsuff"   # "cae" for Code-as-Explanations runs (see scoring.scs_score)
    best_codes: Optional[list] = None

    def pairs(self, valid_only: bool = True) -> Iterator[tuple]:
        for s in self.samples:
            for a in s.alternatives:
                if valid_only and not a.valid:
                    continue
                yield s, a

    @property
    def model_name(self) -> str:
        return self.config.get("model_name", "?")


def load_run(path) -> Run:
    path = Path(path)
    if path.is_dir():
        path = path / ("scs_raw.json" if (path / "scs_raw.json").exists() else "cae_raw.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    is_cae = "valid_options" in raw  # written by pipeline/cae_full.py
    options = [str(o) for o in (raw["valid_options"] if is_cae else raw["target_options"])]
    samples = []
    for si, s in enumerate(raw["samples"]):
        smp = Sample(
            index=si,
            id=int(s["id"]),
            input=s["input"],
            target=s["target"],
            explanation=s["explanation"],
            answer_raw=s["answer"],
            answer=norm_answer(s["answer"], options),
            log_probs=np.asarray(s["log_probs"], dtype=float),
            scs_score_saved=float(s["scs_score"]),
            code_answers=s.get("code_answers"),
        )
        for ai, a in enumerate(s["alternatives"]):
            smp.alternatives.append(Alternative(
                sample_index=si,
                alt_index=ai,
                input=a["input"],
                explanation=a["explanation"],
                answer_raw=a["answer"],
                answer=norm_answer(a["answer"], options),
                log_probs=np.asarray(a["log_probs"], dtype=float),
                valid=bool(a["valid"]),
                code_answers=a.get("code_answers"),
            ))
        samples.append(smp)
    saved = raw.get("original_average_scs_score")
    if saved is None:
        saved = float(np.nanmean([s.scs_score_saved for s in samples])) if samples else np.nan
    return Run(path=path, config=raw.get("config", {}), options=options, samples=samples,
               saved_average_score=float(saved), normalization="cae" if is_cae else "scsuff",
               best_codes=raw.get("best_codes"))
