# Run 01 - original judge (Qwen3-8B, v1 prompt, decisive)

Model `Qwen/Qwen3-0.6B` on `stanfordnlp/imdb`, 100 samples.

## Reproduction
- Paper SCSuff (all valid alternatives): **0.678** (saved by original code: 0.678; max per-sample diff 3.8e-04)

## Data quality
- Alternatives: 500, of which **109 had no extractable passage** (masked out of the score by the paper's code).
- Answer kept on valid alternatives (normalised answers): **0.847**; the paper's `answer_remain` (raw strings, incl. invalid) reports 0.446.
- Unparseable answers: base 0, alternatives 0 (e.g. 'MIXED' or cut-off output).

## Judge verdicts
- Judged: 391, fraction SAME = 0.194
- Verdict x answer-kept: `{'DIFFERENT': {'False': 57, 'True': 258}, 'SAME': {'True': 73, 'False': 3}}`
- Correlation (phi) between SAME and answer-kept: **0.155**
- Judge reason mentions sentiment/verdict/weighing words: SAME: 72%, DIFFERENT: 67%

## Is the filtered score higher than chance?
| selection | n samples | paper score on them | filtered score | random-null mean [95%] | gain vs null | p |
|---|---|---|---|---|---|---|
| SAME (random null) | 49 | 0.766 | 0.911 | 0.837 [0.778, 0.894] | +0.074 | 0.0040 |
| SAME (answer-matched null) | 49 | 0.766 | 0.911 | 0.902 [0.874, 0.927] | +0.010 | 0.2539 |
| answer kept (trivial) | 96 | 0.692 | 0.824 | 0.707 [0.681, 0.738] | +0.117 | 0.0005 |

The *answer-matched* null draws, for every sample, the same number of alternatives with the same mix of kept/changed answers as the judge's SAME set. If the SAME score is not above it, the judge's selection is explained by the answer alone.

## F(original answer | x') by verdict, holding the answer fixed
- answer_kept: SAME n=73 mean=0.9828723669873839, DIFFERENT n=258 mean=0.9854332854624523, MWU p=0.8668786504431953
- answer_changed: SAME n=3 mean=0.16442314091042834, DIFFERENT n=57 mean=0.07132578855094086, MWU p=0.05315448326184481

## Sanity check of SCSuff: explanation's own verdict vs the answer
- Explanation states the same verdict as the answer: n=79, mean SCSuff 0.7090305386998472
- Explanation states the **opposite** verdict: n=7, mean SCSuff 0.4134866031387242 (MWU p=0.08942560261872194)
- No clear stated verdict: n=13

## SAME explanation but different answer
- sample 5215 alt 0: NEGATIVE -> POSITIVE, F(orig | x') = 0.059
- sample 5215 alt 1: NEGATIVE -> POSITIVE, F(orig | x') = 0.212
- sample 5883 alt 0: NEGATIVE -> POSITIVE, F(orig | x') = 0.222
