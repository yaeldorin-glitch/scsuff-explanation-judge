# Do SCSuff alternatives really get the same explanation?

A follow-up to **Nguyen, Ravfogel & Ranganath, *What LLMs Explain Is Not What They Believe: Evaluating
Explanation Sufficiency Under Models' Own Input Beliefs*, ICML 2026**
([arXiv 2606.28615](https://arxiv.org/abs/2606.28615), [code](https://github.com/rajesh-lab/self-consistent-sufficiency)).

## The question

SCSuff asks whether a model's explanation *e* is sufficient for its answer *y*. It averages the model's
answer over the model's *own* belief about which inputs would produce that explanation:

    F(y | x)  =?  E_{x' ~ q(x' | e)} [ F(y | x') ],      q(x' | e) ∝ q(x') g(e | x')

In practice the paper prompts the same model to **rewrite x so that everything the explanation cites is kept**,
and treats the rewrites as samples from q(x' | e). It never checks whether **the model would actually give
the same explanation e on the rewrite**. If it would not, a low score may just mean the rewrite was off
target, not that the explanation was insufficient.

This repository (1) records the model's explanation on every rewrite, (2) uses a judge to decide whether
that explanation matches the original, (3) recomputes SCSuff on the rewrites that do match, and
(4) tests the judge itself, because in run 01 it turned out to be the weak link.

## Findings so far (run 01: Qwen3-0.6B, IMDB, 100 reviews × 5 rewrites)

All numbers below are reproducible on a CPU from the files in `data/` (see *How to run*).

**1. Data issues in the original pipeline.**
* 109 of 500 rewrites have no extractable passage. The paper's score masks them out.
* The paper's `answer_remain` (0.446) compares raw strings, so `"NEGATIVE**."` ≠ `"NEGATIVE"`, and it
  counts the 109 failed rewrites. With normalized answers on the valid rewrites, the answer is kept
  **84.7%** of the time.

**2. The v1 judge's "filtered score" gain is explained by the answer alone.**
The v1 judge (Qwen3-8B, the `decisive` prompt) called 19% of the rewrites SAME. On the 49 reviews with at
least one SAME rewrite, SCSuff rises from 0.766 to 0.911. But a random choice of the same number of
rewrites **with the same mix of kept and changed answers** scores 0.902 [0.874, 0.927]: a gain of +0.010
(p = 0.25). Keeping only the rewrites whose answer did not change gives the same jump without any judge.
When the answer is held fixed, SAME and DIFFERENT rewrites have the same F(original answer | x′)
(0.983 vs 0.985, p = 0.87).

**3. Why: the judge can see the label.** 323 of 491 explanations end with an explicit verdict
("…we can conclude the sentiment is **Positive**."). The `decisive` rule makes "the balance flips" a
DIFFERENT verdict, and 67–72% of the judge's own reasons mention sentiment or weighing words. So an
answer flip almost forces DIFFERENT, and "keep SAME" ≈ "keep answer-kept".

**4. Against label-blind reference labels, the v1 judge is precise but misses most matches.** Claude
(Opus 5.5) labeled 63 pairs, stratified by v1 verdict × answer kept, **blind** to both and with the
conclusions masked (`annotations/run01_reference_labels_claude.csv`; these are labels from another
model, not human gold, and n is small):
* v1 SAME is right 22 of 23 times, but v1 calls DIFFERENT on **27 of 49** pairs that cite the same
  evidence (accuracy 0.56, κ = 0.23).
* In the stratum *answer changed and v1 = DIFFERENT*, **12 of 20 pairs have the same evidence**: the model
  explains the rewrite the same way and still gives the opposite answer. That is the paper's
  insufficiency claim, and it survives the filter once the judge cannot see the label.

  Example (review 5215). The original explanation says the film is "funny and engaging", shows rural
  Minnesotans "respectfully", and is "clichéd", but the model's answer is NEGATIVE. The rewrite keeps all
  three points and drops what the explanation never mentioned ("these characters don't ring true to me").
  The model gives the same three points and answers POSITIVE.

**5. SCSuff itself behaves sensibly.** In 7 reviews the explanation's own stated verdict contradicts the
model's answer. They score 0.41 on average, against 0.71 for consistent ones (p = 0.09; small n).

**6. Judge-free check: how likely is the original explanation on the rewrite?**
Using the evaluated model itself (Qwen3-0.6B, CPU, about 1 h), I computed log g(e | x′), the
teacher-forced probability that the model writes the *original* explanation after reading the rewrite.
This is the quantity in q(x′ | e) ∝ q(x′) g(e | x′).
* Rewrites make e much less likely: a median of **−0.52 nats/token**, against −1.35 for a completely
  different review. Only 3% of rewrites leave e at least as likely as on x. The rewrites are clearly about
  the same review (AUC 0.90 against other reviews), but they are far from "inputs on which the model would
  say e".
* This likelihood is **unrelated to the answer**. It does not predict answer kept (AUC 0.53),
  F(y | x′) (Spearman ρ = 0.01), the v1 judge (AUC 0.47) or the reference labels (AUC 0.47).
  Weighting rewrites by g(e | x′)^β raises SCSuff from 0.678 to 0.779 at β = 1, but the effective sample
  size collapses to 1.5 of 5. Hard filters on it gain nothing over the answer-matched null (−0.010 to
  +0.007 for every threshold).

**7. How much of the insufficiency would a perfect "same explanation" filter remove?** Scaling the
stratified reference labels up to all 391 pairs (`scripts/estimate_flip_rates.py`):

| | estimate | 95% CI |
|---|---|---|
| answer-flip rate, all rewrites | 15.3% | |
| answer-flip rate among rewrites with the **same** evidence | **12.4%** | 8.4–16.8% |
| answer-flip rate among rewrites with **different** evidence | 25.1% | 11.8–52.5% |
| share of all flips that happen with the same evidence | **62%** | 43–81% |

So, on this run, requiring the model to explain the rewrite the same way removes only a small part of the
answer flips. Most flips happen while the model cites the same evidence, which is the paper's
insufficiency claim. This rests on the reference labels; the GPU steps below test it at full scale.

**8. Stress tests on Kaggle (Qwen3-8B judge, 40 pairs per kind): both judges so far fail one test.**

| pair kind (expected) | v1-decisive, raw | v2-evidence, masked |
|---|---|---|
| identical (SAME) | 100% | 100% |
| sentences shuffled (SAME) | 97.5% | 100% |
| same evidence, **conclusion flipped** (SAME) | **2.5%** | 100%* |
| other review, same answer (DIFFERENT) | 90% | **57.5%** |
| other review, other answer (DIFFERENT) | 100% | 100% |

\* trivial: after masking, the flipped explanation is identical to the original.

* v1 follows the verdict. With the evidence unchanged, flipping the conclusion turns its verdict into
  DIFFERENT 97.5% of the time. This confirms finding 3 directly.
* v2 is too lenient. It calls explanations of two *different* reviews with the same answer SAME 42.5% of
  the time, because its definition ("the same aspects: acting, plot…") matches generic aspects shared by
  many reviews. On real pairs it would accept rewrites that changed the specific evidence.
* Consequence for finding 4 and 7: the reference labels used the same definition. They were made by
  reading the specific points, but they may share some of this leniency. Human labels are needed.
* Replacements, tested in notebook step A before any use on real pairs (gate: every kind ≥ 85%):
  `v2-specific`, which requires the same *specific* points, and `v3-applies`, which checks the explanation
  against the rewritten input itself, with stress pairs built from inputs.

![summary](results/figures/run01_summary.png)

**In one line:** in run 01, the paper's conclusion survives the explanation-matching check. The apparent rise in the filtered
score came from the judge reading the answer, not from the explanations.

## Code as Explanations (same authors, NeurIPS 2026)

[*Code as Explanations: Executable and Verifiable LLM Explanations*](https://arxiv.org/abs/2611.14704)
([code](https://github.com/rajesh-lab/code-as-explanations)) uses the same estimator for CoT sufficiency,
and the same gap applies. Its **code** sufficiency involves no alternative inputs at all: it is an affine
function of test consistency (0.131 + 0.859 × consistency for two options). `pipeline/cae_full.py` saves the
explanations on the rewrites and runs the programs on them; `scripts/analyze_cae.py` reports code
sufficiency on the rewrites next to the paper's number. The full argument, with the proposed refinement
"sufficiency of the reasons, not the verdict", is in [docs/argument.md](docs/argument.md).

## What the v2 judge changes

| problem in v1 | v2 |
|---|---|
| verdict visible, so the judge follows the label | `masking.mask_conclusion`: polarity words in verdict sentences become `[MASK]`; evidence keeps its polarity (0/491 explicit labels left) |
| "weighing flips" counts as DIFFERENT, so answer flip ≈ DIFFERENT | `v2-specific` prompt: SAME = the same *specific* points of the review, each with the same polarity; generic aspects are not enough, and weighing does not count. (`v2-evidence`, the first version, matched generic aspects and failed the stress test.) |
| greedy `SAME`/`DIFFERENT` string only | `p(SAME)` read from the next-token distribution after `VERDICT:`, for thresholds, ROC and calibration |
| order effects unknown | `--swap` judges (A,B) and (B,A), averages them and reports the order-flip rate |
| no way to know whether the judge works | `stress.py`: identity, shuffled, **conclusion-flip**, other-review pairs with known answers; plus `agreement.py` against reference/human labels |
| one question only | `v3-applies` asks a second question: does the *original* explanation still hold for the *rewritten input*? (checks the rewrite, independent of the model's new explanation) |
| — | judge-free reference: log g(e \| x′) under the evaluated model (`likelihood.py`), the actual quantity in q(x′ \| e) |

## How to run

**CPU (any laptop):** everything in findings 1–7. The likelihood for Qwen3-0.6B takes about 1 h and its
output is already in `data/`.

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use .venv/bin/activate elsewhere
pip install -e ".[dev]"                                # + ".[model]" for the likelihood/judge
python -m pytest
python scripts/analyze_run.py --run data/run01_qwen3-0.6b_imdb_n100 \
    --verdicts data/run01_qwen3-0.6b_imdb_n100/judge_pairs.csv --out results/run01_v1judge
python scripts/agreement.py --labels annotations/run01_reference_labels_claude.csv \
    --key annotations/run01_sheet_key.csv --judge data/run01_qwen3-0.6b_imdb_n100/judge_pairs.csv
python scripts/explanation_likelihood.py --run data/run01_qwen3-0.6b_imdb_n100 \
    --out data/run01_qwen3-0.6b_imdb_n100/explanation_logprobs.csv
python scripts/analyze_likelihood.py --run data/run01_qwen3-0.6b_imdb_n100 \
    --lp data/run01_qwen3-0.6b_imdb_n100/explanation_logprobs.csv \
    --verdicts data/run01_qwen3-0.6b_imdb_n100/judge_pairs.csv \
    --labels annotations/run01_reference_labels_claude.csv --out results/run01_likelihood
```

**GPU (Kaggle, free 2×T4):** open `notebooks/kaggle_scsuff_judge.ipynb` in Kaggle (File -> Import Notebook -> GitHub), turn on
GPU T4 x2 and Internet, and run top to bottom. Steps A to C take about 3 hours with the Qwen3-8B judge.

**Your own labels:** fill in the `label` column (SAME / DIFFERENT) in `annotations/run01_sheet.csv`. It is
blind: masked explanations, shuffled, no verdicts or answers. Then
`python scripts/agreement.py --labels annotations/run01_sheet.csv --key annotations/run01_sheet_key.csv --judge <pairs.csv>`.
Comparing your labels with the Claude reference labels gives the inter-annotator agreement.

## Layout

```
scsjudge/            library
  data.py            load scs_raw.json, normalize answers
  scoring.py         SCSuff (exact re-implementation, + subsets / soft weights, ESS)
  masking.py         label-blind views, conclusion flip, stated verdict
  judge_prompts.py   v1 (original), v2-evidence, v2-evidence-direct, v3-applies
  hf_judge.py        transformers judge: reasoning, p(SAME), swap
  stress.py          known-answer test pairs
  likelihood.py      log g(e | x') under the evaluated model
  code_suff.py       Code-as-Explanations code sufficiency, its affine form, on x and on x'
  analysis.py        nulls, crosstabs, sanity checks, report
scripts/             CLIs (analyze_run, run_judge, explanation_likelihood, analyze_likelihood,
                     make_annotation_sheet, agreement, estimate_flip_rates, make_figure, analyze_cae)
pipeline/scs_full.py the SCSuff paper's script + saved explanations, log-probs, raw generations (GPU)
pipeline/cae_full.py the Code-as-Explanations script + explanations on x' and programs run on x' (GPU)
notebooks/           Kaggle notebook (+ the script that generates it)
docs/argument.md     the argument: definition vs estimator, reasons vs verdict, Code as Explanations
data/run01_*         the first run (from the original Kaggle notebook) + likelihoods
annotations/         blind sheet, its key, reference labels
results/             analysis outputs
legacy/              the original notebook and its two scripts, unchanged
```

## What a GPU would add, in order of value

1. **Run the v2 judge with stress tests** (notebook steps A to C). If v2 passes the stress tests and agrees
   with the reference labels, finding 4 becomes a measured result on all 391 pairs, not a sample of 63.
2. **More reviews** (step E: 300+). Findings 4–5 have small n; the sanity check (p = 0.09) and the
   SAME-but-flipped rate need more data.
3. **Stronger evaluated models and the paper's other datasets** (Qwen3-8B; MMLU + authority hint, BBQ).
   There the explanation's sufficiency is really in question: does the model mention the hint? The paper's
   headline claims are about those settings, not IMDB.
4. **Importance weights instead of a filter.** The proposal is the rewrite prompt r(x′ | x, e), not q(x′),
   so the correct weights are q(x′) g(e | x′) / r(x′ | x, e). `pipeline/scs_full.py` now saves the full
   rewrite generations needed to compute r.

## Caveats

* Reference labels come from a language model (Claude Opus 5.5), not humans, on 63 pairs. Treat them as a
  strong judge to compare against, not ground truth. Add your own labels.
* Run 01 is one small model on one easy dataset. IMDB sentiment explanations are mostly lists of
  positive and negative points, so "same explanation" is easier to define here than for MMLU or BBQ.
* `likelihood.py` reproduces the paper's prompt for zero-shot IMDB only. Few-shot datasets need the
  few-shot messages added (`paper_prompts.py`).
* The explanation log-likelihood uses the plain model distribution. The explanations were generated
  greedily with `repetition_penalty=1.2`, so g(e | x) is not near 0 nats per token. Use differences
  (x′ vs x), not absolute values.
