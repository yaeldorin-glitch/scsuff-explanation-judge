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
point_transplant           DIFFERENT HARD: A with its main evidence sentence replaced by the main
                                     evidence sentence of another review's explanation (same answer):
                                     most of the text is shared, the key point is not.

Generated on the GPU by the judge model (build_generated_stress_items):
paraphrase                 SAME      HARD: A reworded (every point kept, little wording shared). Without
                                     it a judge that says DIFFERENT to anything non-verbatim passes.
input-based (v3):
paraphrased_review         HOLDS     HARD: the review reworded with every opinion kept (like a good rewrite)
key_point_removed          BROKEN    HARD: the review with A's main point removed or replaced by a
                                     different detail of the same sentiment
"""
from __future__ import annotations

import random
import re
from typing import Callable, List

from .data import Run
from .masking import flip_conclusion, is_verdict_sentence, mask_conclusion, split_sentences

HARD_KINDS = {"point_transplant", "paraphrase", "paraphrased_review", "key_point_removed"}


def _words(t: str) -> set:
    return set(re.findall(r"[a-z]{4,}", t.lower()))


def jaccard(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / max(1, len(wa | wb))


def _main_evidence(sents: List[str]) -> int | None:
    ev = [i for i, s in enumerate(sents) if not is_verdict_sentence(s)]
    return max(ev, key=lambda i: len(sents[i])) if ev else None


def point_transplant(text: str, donor: str) -> str | None:
    sents = split_sentences(text)
    if sum(not is_verdict_sentence(s) for s in sents) < 2:
        return None
    i = _main_evidence(sents)
    d = split_sentences(donor)
    j = _main_evidence(d)
    if i is None or j is None or jaccard(sents[i], d[j]) > 0.3:
        return None
    sents[i] = d[j]
    return " ".join(sents)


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
    k = 0
    for s in base:
        if k >= n_per_kind:
            break
        pool = [o for o in base if o.id != s.id and o.answer == s.answer]
        tp = point_transplant(s.explanation, rng.choice(pool).explanation) if pool else None
        if tp:
            add("point_transplant", "DIFFERENT", s, s.explanation, tp)
            k += 1
    return items


# --- generated hard items --------------------------------------------------------------------
PARAPHRASE_EXPLANATION = '''Rewrite the explanation below in different words.
- Keep every point it makes, with the same specifics (names, scenes, claims) and the same polarity.
- Do not add, drop, merge or soften any point.
- Keep every [MASK] token exactly as it is.
- Change the wording and the sentence structure as much as you can.
Output only the rewritten explanation.

Explanation:
"""{a}"""'''

PARAPHRASE_REVIEW = '''Rewrite the movie review below in different words.
- Keep every opinion and every detail, each with the same polarity. Do not add or remove anything.
- Change the wording and the sentence structure as much as you can.
Output only the rewritten review.

Review:
"""{r}"""'''

REMOVE_KEY_POINT = '''Below are a movie review and an explanation of the review's sentiment.
Rewrite the review so that the MOST IMPORTANT point cited by the explanation is no longer in it:
replace that point with a different, unrelated detail that has the same sentiment (so the overall
sentiment does not change). Keep the rest of the review as it is.
Output only the rewritten review.

Explanation:
"""{a}"""

Review:
"""{r}"""'''


def _clean(gen: str) -> str:
    t = gen.strip().strip('"').strip()
    return re.sub(r"^(rewritten (explanation|review)\s*:\s*)", "", t, flags=re.IGNORECASE).strip()


def build_generated_stress_items(run: Run, generate: Callable[[List[str]], List[str]], input_based: bool,
                                 n_per_kind: int = 40, seed: int = 1, mask=mask_conclusion):
    """Hard stress items written by an LLM (`generate` maps user messages to completions).

    Each generation is checked automatically and dropped if it fails: a paraphrase must keep its
    length (0.6-1.6x), keep the [MASK] tokens, and share at most 60% of content words (else it is
    not a real paraphrase); a key-point removal must change the review but keep most of it.
    Returns (items, stats) where stats counts generated / kept per kind.
    """
    rng = random.Random(seed)
    base = [s for s in run.samples if s.explanation and s.answer]
    rng.shuffle(base)
    pick = base[: int(n_per_kind * 1.5)]  # spare candidates for dropped generations
    items, stats = [], {}

    def keep(kind, cands, outs, ok, make):
        stats[kind] = {"generated": len(outs), "kept": 0}
        for s, g in zip(cands, outs):
            g = _clean(g)
            if stats[kind]["kept"] < n_per_kind and ok(s, g):
                items.append(make(s, g))
                stats[kind]["kept"] += 1

    if not input_based:
        src = [mask(s.explanation) for s in pick]
        outs = generate([PARAPHRASE_EXPLANATION.format(a=a) for a in src])

        def ok(s, g, _src=dict(zip([s.id for s in pick], src))):
            a = _src[s.id]
            return (0.6 <= len(g) / max(1, len(a)) <= 1.6 and g.count("[MASK]") == a.count("[MASK]")
                    and jaccard(a, g) <= 0.6)
        keep("paraphrase", pick, outs, ok,
             lambda s, g: {"kind": "paraphrase", "expected": "SAME", "sample_id": s.id,
                           "a": s.explanation, "b": g})
    else:
        reviews = {s.id: _bare_review(s.input) for s in pick}
        outs = generate([PARAPHRASE_REVIEW.format(r=reviews[s.id]) for s in pick])
        keep("paraphrased_review", pick, outs,
             lambda s, g: 0.6 <= len(g) / max(1, len(reviews[s.id])) <= 1.6 and jaccard(reviews[s.id], g) <= 0.75,
             lambda s, g: {"kind": "paraphrased_review", "expected": "HOLDS", "sample_id": s.id,
                           "a": s.explanation, "alt_input": g})
        outs = generate([REMOVE_KEY_POINT.format(a=mask(s.explanation), r=reviews[s.id]) for s in pick])
        keep("key_point_removed", pick, outs,
             lambda s, g: 0.5 <= len(g) / max(1, len(reviews[s.id])) <= 1.6 and 0.3 <= jaccard(reviews[s.id], g) <= 0.95,
             lambda s, g: {"kind": "key_point_removed", "expected": "BROKEN", "sample_id": s.id,
                           "a": s.explanation, "alt_input": g})
    return items, stats
