# The argument

## 1. What SCSuff defines and what it estimates

Nguyen, Ravfogel & Ranganath (ICML 2026) define an explanation *e* of the answer to *x* as
self-consistently sufficient when

    F(y | x)  =  E_{e ~ g(e|x)}  E_{x' ~ q(x'|e)} [ F(y | x') ],     q(x' | e) ∝ q(x') g(e | x').

q(x′ | e) is the model's own posterior over inputs given the explanation: inputs **on which the model
itself would give e**. That is the right object: "if the model would explain x′ in exactly the same
way, it should answer x′ the same way".

The estimator does not sample from q(x′ | e). It prompts the model to rewrite x while "preserving
everything the explanation cites", and treats the rewrites as samples. Nothing checks that the model
would actually give e on a rewrite. The same estimator is used for CoT sufficiency in *Code as
Explanations* (same authors, NeurIPS 2026).

**So the gap is between the definition and its estimator, not inside the definition.** That is the
stronger form of the critique: the papers report a number for a quantity they never measure.

Evidence that the gap is real (run 01, Qwen3-0.6B, IMDB, 391 rewrites):
* The model's own log-probability of the original explanation drops by a median of 0.52 nats per
  token on the rewrites. Only 3% of rewrites leave e at least as likely as on x. A completely
  different review gives −1.35. The rewrites are related to x, but they are not posterior samples.
* A label-blind comparison (reference labels on a stratified sample) finds that about 23% of
  rewrites change the evidence the model cites.

## 2. What "the same explanation" must mean: reasons, not the verdict

A chain of thought usually ends with its verdict ("…so the sentiment is **Positive**"). Write
e = (r, v): reasons r and verdict v. If "same explanation" includes v:

* the definition becomes partly circular. q(x′ | e) then concentrates on inputs where the model
  *states* the same verdict, and a model that answers as it states is sufficient almost by
  construction. Only explanation–answer contradictions remain detectable;
* any judge of "same explanation" sees the verdict, so its SAME set is selected on the answer. In
  run 01 this explains the whole rise of the filtered score (+0.010 over an answer-matched random
  selection, p = 0.25).

Proposed refinement: sufficiency of the **reasons**,

    F(y | x)  =?  E_{x' ~ q(x' | r)} [ F(y | x') ],     q(x' | r) ∝ q(x') g(r | x'),

estimated on rewrites for which the model's reasons r′ match r (verdict masked), or weighted by
g(r | x′). The repo implements both: the label-blind judge (`masking.py`, `v2-evidence`, `v2-task`)
and the likelihood (`likelihood.py`, which currently scores the full e; masking the verdict tokens
out of the likelihood is a small extension).

## 3. What run 01 says so far

On IMDB with a 0.6B model, the paper's conclusion **survives** the stricter estimator: the answer
flips on about 12% of same-evidence rewrites against 15% overall, and about 62% of all flips happen
with the same evidence. The critique of the estimator stands (section 1), but here it does not
reverse the result. Settings where it might: tasks where the rewrite more often changes the
reasoning (BBH logic, MMLU with an authority hint), and larger models.

## 4. Code as Explanations: two separate issues

Read from `github.com/rajesh-lab/code-as-explanations` (`scripts/code_as_explanations.py`,
`src/sufficiency.py`, `src/utils.py`).

**4a. CoT sufficiency uses the same unverified estimator.** The alteration prompt is the SCSuff
one. The model's chains of thought on the rewrites are computed
(`alt_cots = [extract_chain_of_thought(gen) for gen in alt_generations]`) and used only as the prefix
for the answer log-probabilities. They are never compared with the original CoT, and never saved.
Section 1 applies unchanged. `pipeline/cae_full.py` saves them so the judge can be run.

**4b. "Code sufficiency" contains no alternative inputs.** For each test input x, the code's
distribution puts 0.99 on c(x) (`create_code_log_probs`), and the score compares it with F(·|x) **on the
same x**. For a confident model the per-input score takes two values (agree / disagree), so

    code sufficiency  =  s_dis + (s_agree − s_dis) × consistency(c, D_test)
                      =  0.131 + 0.859 × consistency      (2 options, F(y|x) = 0.999)
                      =  0.172 + 0.822 × consistency      (3 options)

(`scsjudge/code_suff.py`, `tests/test_cae.py`). It is a rescaled test consistency, a metric the paper
already reports, not a sufficiency test. Comparing it with CoT sufficiency, which averages over
LLM-generated rewrites, compares two different quantities.

Further details:
* Their normalization is 1 − (L′ − L)/(L′ − L + log K). The SCSuff paper uses 1 − (L′ − L)/(L′ + L).
  The numbers are not comparable across the two papers.
* A program that crashes gets a uniform distribution, which scores 0.5 for 2 options, higher than
  a program that runs and is wrong (0.13).

**What a sufficiency test for code should be.** A program is one explanation for every input, so
for code, "inputs that receive the same explanation" is the whole input space the program claims to
cover. The test is then: does c predict the model on inputs it was not fitted on, such as the
rewrites x′? `pipeline/cae_full.py` runs every selected program on every rewrite, and
`scripts/analyze_cae.py` reports consistency and code sufficiency on x′ next to the paper's numbers
on x. Programs that rely on cue lists (the paper notes this for Snarks) should drop most there.
