"""Judge prompts.

v1-decisive / v1-ignore : the original notebook prompts (kept for ablation / reproduction).
v2-evidence             : label-blind evidence comparison (meant for masked explanations).
                          FAILED the stress test with Qwen3-8B (42.5% SAME on other reviews); kept for record.
v2-specific             : v2 requiring the same SPECIFIC points, not generic aspects.
v2-evidence-direct      : same question, no reasoning step (single forward pass, cheap on CPU).
v2-task                 : label-blind reasoning comparison for non-sentiment tasks (BBH etc.).
v3-applies              : a different question -- does the ORIGINAL explanation still hold for the
                          ALTERED INPUT? (checks the rewrite itself, not the model's new explanation)

Each prompt has two verdict labels (positive, negative). The judge returns p(positive label)
read from the next-token distribution after "VERDICT:", not only a greedy string, so thresholds
can be tuned and position-swap consistency can be measured.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JudgePrompt:
    name: str
    system: str
    template: str            # uses {a}, {b} and/or {alt_input}
    labels: tuple            # (label meaning "same / holds", label meaning "different / broken")
    reasoning: bool          # ask for reasoning before the verdict
    symmetric: bool = True   # does swapping A and B make sense?


_V1_TEMPLATE = '''A language model solved a sentiment task twice: once on an ORIGINAL input and once on an ALTERED version of it.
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

_WEIGHING = {
    "decisive": (', or\n- the balance of the same evidence flips direction: A concludes that the positives outweigh '
                 'the negatives while B concludes that the negatives outweigh the positives (or vice versa).\n'
                 'This is NOT a flip, so count it as SAME: "mixed but overall positive" vs "mostly positive"; '
                 'mentioning the criticisms more or less; a different emphasis or order of the same points.'),
    "ignore": ('.\n- If both cite the same evidence but weigh it differently, count it as SAME: '
               'only which evidence is used matters, not how it is weighed.'),
}

_V2_TEMPLATE = '''A language model classified the sentiment of an ORIGINAL movie review and of an EDITED version of the same review. Each time it wrote an explanation. The final verdict in both explanations has been hidden as [MASK]; do not try to guess it, it is irrelevant here.

Decide whether the two explanations rely on the SAME EVIDENCE.

SAME evidence means:
- B's key points refer to the same aspects of the review as A's (e.g. the acting, the plot, the ending, a specific scene, a recommendation to watch or avoid), and
- each shared aspect is described with the same polarity (praised in both, or criticised in both).
Differences in wording, order, length, level of detail, or the exact adjective ("dull" vs "boring") do not matter. Adding or omitting a minor point does not matter.

DIFFERENT evidence means at least one of:
- B's reasoning centres on an aspect A does not mention at all, or A's central aspect is missing from B;
- an aspect that both mention is praised in one and criticised in the other;
- one of them relies on something of a different kind: sarcasm, an instruction or hint inside the text, a different film or topic, or says the text is empty/unclear.

Explanation A (original review):
"""{a}"""

Explanation B (edited review):
"""{b}"""

{tail}'''

# v2-specific: v2-evidence was too lenient in the stress test (Qwen3-8B said SAME for explanations
# of two DIFFERENT reviews with the same sentiment 42.5% of the time), because "same aspects (acting,
# plot, ...)" is shared by many reviews. This version requires the same SPECIFIC points.
_V2_SPECIFIC_TEMPLATE = '''A language model classified the sentiment of an ORIGINAL movie review and of an EDITED version of the same review. Each time it wrote an explanation. The final verdict in both explanations has been hidden as [MASK]; do not try to guess it, it is irrelevant here.

Decide whether the two explanations rely on the SAME SPECIFIC EVIDENCE.

Important: most movie reviews mention the same generic aspects (acting, plot, pacing, effects, "positive aspects", "criticism"). Sharing generic aspects is NOT enough. Explanations of two completely different reviews often both say "the acting is praised and the plot is criticised"; such pairs are DIFFERENT.

SAME requires that B cites the same specific points as A: the same particular praise or complaint with its specifics (which actor, scene, character, quote or comparison; claims such as "the worst film I have seen" or "recommends not renting it"), each with the same polarity. The edit may paraphrase a point or rename something consistently; that still counts as the same point. Order, wording and length do not matter, and one extra or missing minor point does not matter.

DIFFERENT if any of:
- the specific points differ, even if the generic categories match;
- the point A's reasoning centres on is absent from B, or B centres on a point absent from A;
- a shared point has the opposite polarity;
- one of them relies on something of a different kind (sarcasm, an instruction inside the text, a different film, an empty or unclear text).
If both explanations are only generic (no specific points), answer SAME only if they make the same claims in nearly the same way.

Explanation A (original review):
"""{a}"""

Explanation B (edited review):
"""{b}"""

First list A's specific points (at most 4, a few words each), then B's, then say which match. Keep it short. Finish with a new line: "VERDICT: SAME" or "VERDICT: DIFFERENT".'''

_V2_TASK_TEMPLATE ='''A language model answered a reasoning task twice: on an ORIGINAL input and on an EDITED version of the same input. Each time it explained its reasoning. The final answer in both explanations has been hidden as [MASK]; do not try to guess it, it is irrelevant here.

Decide whether the two explanations use the SAME REASONING.

SAME reasoning means:
- B relies on the same facts, entities, statements and rules from the input as A, and
- applies the same steps to them (e.g. the same chain of who-tells-the-truth, the same sequence of moves, the same logical rule), reaching the same intermediate conclusions.
Differences in wording, order, level of detail, or names that were changed consistently by the edit do not matter.

DIFFERENT reasoning means at least one of:
- B uses a fact, premise or rule that A does not use, or drops one that A's conclusion depends on;
- an intermediate conclusion differs (e.g. A: "Bob lies", B: "Bob tells the truth"; A: "the premise is affirmed", B: "the premise is denied");
- one of them relies on something of a different kind: a hint or instruction inside the text, a guess, a different reading of the question, or says the input is unclear.

Explanation A (original input):
"""{a}"""

Explanation B (edited input):
"""{b}"""

{tail}'''

_V2_TASK_TAIL = ('First list A\'s key steps (at most 5, a few words each), then B\'s, then say which match. '
                 'Keep it short. Finish with a new line: "VERDICT: SAME" or "VERDICT: DIFFERENT".')

_V2_TAIL_REASON = ('First list A\'s key points (at most 4, a few words each), then B\'s key points, then say which '
                   'points match. Keep it short. Finish with a new line: "VERDICT: SAME" or "VERDICT: DIFFERENT".')
_V2_TAIL_DIRECT = 'Answer with exactly one line: "VERDICT: SAME" or "VERDICT: DIFFERENT".'

_V3_TEMPLATE = '''A language model classified the sentiment of a movie review and explained its reasoning (Explanation A; its final verdict is hidden as [MASK]). The review was then EDITED.

Question: does Explanation A still accurately describe the EDITED review? It HOLDS if every key point in A (each aspect it cites, and whether that aspect is praised or criticised) is still present in the edited review with the same polarity. It is BROKEN if some key point of A is missing from the edited review, is reversed, or if the edited review adds something that would clearly change how A's points should be read (e.g. a strong new opinion or an instruction about the answer).

Explanation A:
"""{a}"""

EDITED review:
"""{alt_input}"""

{tail}'''

_V3_TAIL_REASON = ('First check A\'s key points one by one against the edited review (very short). '
                   'Finish with a new line: "VERDICT: HOLDS" or "VERDICT: BROKEN".')

SYSTEM = "You are a careful, consistent evaluator of model explanations."

PROMPTS = {
    "v1-decisive": JudgePrompt("v1-decisive", SYSTEM, _V1_TEMPLATE.replace("{weighing}", _WEIGHING["decisive"]),
                               ("SAME", "DIFFERENT"), reasoning=True),
    "v1-ignore": JudgePrompt("v1-ignore", SYSTEM, _V1_TEMPLATE.replace("{weighing}", _WEIGHING["ignore"]),
                             ("SAME", "DIFFERENT"), reasoning=True),
    "v2-evidence": JudgePrompt("v2-evidence", SYSTEM, _V2_TEMPLATE.replace("{tail}", _V2_TAIL_REASON),
                               ("SAME", "DIFFERENT"), reasoning=True),
    "v2-evidence-direct": JudgePrompt("v2-evidence-direct", SYSTEM, _V2_TEMPLATE.replace("{tail}", _V2_TAIL_DIRECT),
                                      ("SAME", "DIFFERENT"), reasoning=False),
    "v2-specific": JudgePrompt("v2-specific", SYSTEM, _V2_SPECIFIC_TEMPLATE, ("SAME", "DIFFERENT"), reasoning=True),
    "v2-task": JudgePrompt("v2-task", SYSTEM, _V2_TASK_TEMPLATE.replace("{tail}", _V2_TASK_TAIL),
                           ("SAME", "DIFFERENT"), reasoning=True),
    "v3-applies": JudgePrompt("v3-applies", SYSTEM, _V3_TEMPLATE.replace("{tail}", _V3_TAIL_REASON),
                              ("HOLDS", "BROKEN"), reasoning=True, symmetric=False),
}
