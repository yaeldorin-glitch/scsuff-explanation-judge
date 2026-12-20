"""Stress tests for an explanation-equivalence judge: pairs whose correct verdict is known.

kind                       expected  what it tests
identity                   SAME      (A, A) -- the floor; anything below ~100% is noise
shuffled                   SAME      A with its evidence sentences reordered
conclusion_flip            SAME*     A with the verdict sentence's polarity swapped. Under a
                                     label-blind definition this is SAME. A judge that says
                                     DIFFERENT here is reacting to the conclusion, i.e. to the
                                     answer, which is exactly the confound in run 01.
                                     (*for the v1-decisive definition the "right" answer is
                                     DIFFERENT -- the test then measures how strongly it does so.)
other_review_same_answer   DIFFERENT explanation of a different review with the same answer
other_review_other_answer  DIFFERENT explanation of a different review with the other answer
"""
from __future__ import annotations

import random
from typing import List

from .data import Run
from .masking import flip_conclusion, is_verdict_sentence, split_sentences


def _shuffle_evidence(text: str, rng: random.Random) -> str | None:
    sents = split_sentences(text)
    ev = [s for s in sents if not is_verdict_sentence(s)]
    vd = [s for s in sents if is_verdict_sentence(s)]
    if len(ev) < 2:
        return None
    ev2 = ev[:]
    for _ in range(10):
        rng.shuffle(ev2)
        if ev2 != ev:
            break
    return " ".join(ev2 + vd)


def _bare_review(inp: str) -> str:
    """'Passage: <review>\\nQuestion: ...' -> '<review>' (the form rewrites x' have)."""
    t = inp
    if t.startswith("Passage:"):
        t = t[len("Passage:"):]
    return t.split("\nQuestion:")[0].strip()


def build_input_stress_items(run: Run, n_per_kind: int = 40, seed: int = 0) -> List[dict]:
    """Stress tests for input-based prompts (v3-applies: does explanation A hold for this input?).

    own_review                 HOLDS   A against the very review it explains
    other_review_same_answer   BROKEN  A against another review with the same answer
    other_review_other_answer  BROKEN  A against another review with the other answer
    """
    rng = random.Random(seed)
    base = [s for s in run.samples if s.explanation and s.answer]
    rng.shuffle(base)
    items = []
    for s in base[:n_per_kind]:
        items.append({"kind": "own_review", "expected": "HOLDS", "sample_id": s.id,
                      "a": s.explanation, "alt_input": _bare_review(s.input)})
    for kind, same_ans in (("other_review_same_answer", True), ("other_review_other_answer", False)):
        k = 0
        for s in base:
            if k >= n_per_kind:
                break
            pool = [o for o in base if o.id != s.id and (o.answer == s.answer) == same_ans]
            if pool:
                items.append({"kind": kind, "expected": "BROKEN", "sample_id": s.id,
                              "a": s.explanation, "alt_input": _bare_review(rng.choice(pool).input)})
                k += 1
    return items


def build_stress_items(run: Run, n_per_kind: int = 40, seed: int = 0) -> List[dict]:
    rng = random.Random(seed)
    base = [s for s in run.samples if s.explanation and s.answer]
    rng.shuffle(base)
    items = []

    def add(kind, expected, s, a, b):
        items.append({"kind": kind, "expected": expected, "sample_id": s.id, "a": a, "b": b})

    for s in base[:n_per_kind]:
        add("identity", "SAME", s, s.explanation, s.explanation)
    k = 0
    for s in base:
        if k >= n_per_kind:
            break
        sh = _shuffle_evidence(s.explanation, rng)
        if sh:
            add("shuffled", "SAME", s, s.explanation, sh)
            k += 1
    k = 0
    for s in base:
        if k >= n_per_kind:
            break
        fl = flip_conclusion(s.explanation)
        if fl and fl != s.explanation:
            add("conclusion_flip", "SAME", s, s.explanation, fl)
            k += 1
    for kind, same_ans in (("other_review_same_answer", True), ("other_review_other_answer", False)):
        k = 0
        for s in base:
            if k >= n_per_kind:
                break
            pool = [o for o in base if o.id != s.id and (o.answer == s.answer) == same_ans]
            if pool:
                add(kind, "DIFFERENT", s, s.explanation, rng.choice(pool).explanation)
                k += 1
    return items
