import json, sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# SCSuff explanation judge v2 (Kaggle GPU)

Runs the GPU parts of [scsuff-explanation-judge](README.md):

| step | what | GPU time (2x T4, Qwen3-8B judge, rough) |
|---|---|---|
| A | **stress tests**: does the judge get pairs with a known answer right? Includes hard cases (paraphrases, one key point replaced) | ~45 min |
| B | **v2 judge on all 391 real pairs**, label-masked, both orders | ~1.5 h |
| C | **v3 "does the original explanation still hold for the rewritten input?"** | ~45 min |
| D | analyses (CPU, seconds) | - |
| E | *(optional)* a **new, larger run** of the paper's method with full raw outputs, then the explanation likelihood + judge on it | hours |
| F | *(optional)* **Code as Explanations**: their pipeline, saving explanations on x' and running the programs on x' | hours |

Before running: **Settings -> Accelerator -> GPU T4 x2**, **Settings -> Internet -> On**.
Each step writes its outputs to `results/` and skips work that is already done, so you can run the steps in separate sessions.
""")

code("""
import os, subprocess
WORK = '/kaggle/working' if os.path.exists('/kaggle/working') else '/content'
REPO_URL = 'https://github.com/yaeldorin-glitch/scsuff-explanation-judge'
os.chdir(WORK)
if not os.path.exists('scsuff-explanation-judge'):
    subprocess.run(['git', 'clone', REPO_URL], check=True)
os.chdir(f'{WORK}/scsuff-explanation-judge')
os.environ['HF_HOME'] = '/tmp/hf'            # model weights outside the saved output folder
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
!pip install -q -e . transformers==4.57.1 accelerate==1.10.1
!nvidia-smi -L
print('ready in', os.getcwd())
""")

md("""
## Settings
`RUN` is the data folder of the run to judge. `run01` is the Qwen3-0.6B / IMDB / 100-review run from the first notebook.
""")

code("""
N_GPUS = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.count('GPU ')
RUN = 'data/run01_qwen3-0.6b_imdb_n100'
JUDGE = 'Qwen/Qwen3-8B' if N_GPUS > 1 else 'Qwen/Qwen3-4B'
QUANT = ''               # a stronger judge: JUDGE = 'Qwen/Qwen3-14B' (or 'Qwen/Qwen3-32B', slower) with QUANT = '4bit'
if QUANT:
    !pip install -q bitsandbytes
QARG = f'--quant {QUANT}' if QUANT else ''
TAG = JUDGE.split('/')[-1].lower() + (f'-{QUANT}' if QUANT else '')
OUT = f'results/run01_{TAG}'
BATCH = 8
print('GPUs:', N_GPUS, '| judge:', JUDGE, '| out:', OUT)
""")

md("""
## Step A: stress tests
Pairs whose correct verdict is known: identical explanations, the same explanation with its sentences shuffled,
the same evidence with the **conclusion flipped**, and explanations of **other reviews** (with the same / the other answer).
For v3 (explanation vs. input): the explanation against its own review, and against other reviews.

**Hard cases**, where a judge can actually be wrong:
* `paraphrase` (SAME): the explanation reworded, every point kept. Written by the judge model and checked
  automatically (length kept, [MASK] kept, at most 60% shared words). Without it, a judge that says DIFFERENT
  to anything not word-for-word identical would pass.
* `point_transplant` (DIFFERENT): the same explanation with its main evidence sentence replaced by the main
  point of another review's explanation (same answer). Most of the text is shared; the key point is not.
* v3: `paraphrased_review` (HOLDS) and `key_point_removed` (BROKEN, the review with the explanation's main point
  replaced by an unrelated detail of the same sentiment).

A judge is used on the real pairs (step B) only if it passes **every** kind (`min_pass_rate` >= 0.85).
Passing is necessary, not sufficient: the final test is agreement with human labels (step D).

Already done (Qwen3-8B, first Kaggle run): v1-decisive follows the label (conclusion_flip: 2.5% SAME);
v2-evidence is too lenient (other_review_same_answer: 42.5% SAME). Both fail. This step tests their replacements.
""")

code("""
import os, json
STRESS = [('v2-specific', 'masked'), ('v3-applies', 'masked')]   # add ('v1-decisive','raw'), ('v2-evidence','masked') to repeat
for prompt, view in STRESS:
    f = f'{OUT}/stress_{prompt}_{view}.csv'
    if not os.path.exists(f):
        !python scripts/run_judge.py --run {RUN} --judge-model {JUDGE} {QARG} --prompt {prompt} --view {view} --stress --batch-size {BATCH} --out {f}
passed = {}
for prompt, view in STRESS:
    m = json.load(open(f'{OUT}/stress_{prompt}_{view}.meta.json'))
    passed[prompt] = m['min_pass_rate']
    print(prompt, {k: round(v['pass_rate'], 3) for k, v in m['stress_summary'].items()}, '-> min', round(m['min_pass_rate'], 3))
    print('   generated hard items:', m.get('generation'))
""")

md("""
## Step B: the explanation judge on all real pairs (only if it passed step A)
Label-masked explanations, reasoning first, the verdict read as a probability, and both orders (A,B) and (B,A).
""")

code("""
PAIR_PROMPT = 'v2-specific'
if passed.get(PAIR_PROMPT, 0) >= 0.85:
    f = f'{OUT}/pairs_{PAIR_PROMPT}_masked_swap.csv'
    if not os.path.exists(f):
        !python scripts/run_judge.py --run {RUN} --judge-model {JUDGE} {QARG} --prompt {PAIR_PROMPT} --view masked --swap --batch-size {BATCH} --out {f}
else:
    print(f'{PAIR_PROMPT} did not pass the stress tests (min pass rate {passed.get(PAIR_PROMPT)}); not running it on real pairs.')
""")

md("""
## Step C: does the original explanation still hold for the rewritten input?
A different question from step B. Step B asks whether the model explained x' the same way.
Step C asks whether the rewrite x' still contains everything the original explanation cites,
which is what the paper's rewriting prompt is supposed to guarantee.
""")

code("""
if passed.get('v3-applies', 0) >= 0.85:
    if not os.path.exists(f'{OUT}/pairs_v3-applies_masked.csv'):
        !python scripts/run_judge.py --run {RUN} --judge-model {JUDGE} {QARG} --prompt v3-applies --view masked --batch-size {BATCH} --out {OUT}/pairs_v3-applies_masked.csv
else:
    print(f"v3-applies did not pass the stress tests (min pass rate {passed.get('v3-applies')}); not running it on real pairs.")
""")

md("""
## Step D: analyses (CPU)
* `analyze_run.py`: filtered SCSuff compared with a random null and an **answer-matched** null
  (does the judge add anything beyond "the answer stayed the same"?)
* `agreement.py`: agreement with the reference labels in `annotations/` (and with yours, once you fill in `annotations/run01_sheet.csv`).
""")

code("""
import glob
for f in sorted(glob.glob(f'{OUT}/pairs_*.csv')):
    name = os.path.basename(f)[:-4]
    !python scripts/analyze_run.py --run {RUN} --verdicts {f} --out {OUT}/analysis_{name} --title "{name} ({JUDGE})"
    !python scripts/agreement.py --labels annotations/run01_reference_labels_claude.csv --key annotations/run01_sheet_key.csv --judge {f} --name {name}
    # your own labels: fill the `label` column of annotations/run01_sheet.csv, commit it, and re-clone
    import csv
    if any(r.get('label', '').strip() for r in csv.DictReader(open('annotations/run01_sheet.csv', encoding='utf-8'))):
        !python scripts/agreement.py --labels annotations/run01_sheet.csv --key annotations/run01_sheet_key.csv --judge {f} --name {name}_vs_human
""")

md("""
## Step E (optional): a new, larger run
Runs the paper's method again with `pipeline/scs_full.py`, which also saves the full raw generations.
Then it computes the explanation likelihood log g(e | x') (the model's own probability of the original explanation on each rewrite),
runs the judge, and runs the analyses.
Defaults: Qwen3-0.6B on 300 IMDB reviews. The first run used 100 (about 3x the statistical power).
""")

code("""
NEW_MODEL = 'Qwen/Qwen3-0.6B'
NEW_N = 300
NEW_RUN = f'data/run02_{NEW_MODEL.split("/")[-1].lower()}_imdb_n{NEW_N}'
RUN_NEW = False          # <-- set True to run step E
if RUN_NEW and not os.path.exists(f'{NEW_RUN}/scs_raw.json'):
    if not os.path.exists('paper'):
        !git clone https://github.com/rajesh-lab/self-consistent-sufficiency paper
        !sed -i "s/dtype=torch.bfloat16/dtype=torch.float16/" paper/src/models.py
    !cp pipeline/scs_full.py paper/scripts/scs_full.py
    os.makedirs(NEW_RUN, exist_ok=True)
    !cd paper && PYTHONPATH=. python scripts/scs_full.py --model-name {NEW_MODEL} --dataset-path stanfordnlp/imdb --dataset-name plain_text --num-samples {NEW_N} --num-few-shot-examples 0 --num-alternatives 5 --seed 42 --raw-output ../{NEW_RUN}/scs_raw.json
""")

code("""
if RUN_NEW and os.path.exists(f'{NEW_RUN}/scs_raw.json'):
    NOUT = f'results/{os.path.basename(NEW_RUN)}_{TAG}'
    !python scripts/explanation_likelihood.py --run {NEW_RUN} --out {NEW_RUN}/explanation_logprobs.csv --kinds all
    !python scripts/run_judge.py --run {NEW_RUN} --judge-model {JUDGE} {QARG} --prompt {PAIR_PROMPT} --view masked --swap --batch-size {BATCH} --out {NOUT}/pairs_{PAIR_PROMPT}_masked_swap.csv
    !python scripts/analyze_run.py --run {NEW_RUN} --verdicts {NOUT}/pairs_{PAIR_PROMPT}_masked_swap.csv --out {NOUT}/analysis_v2
    !python scripts/analyze_likelihood.py --run {NEW_RUN} --lp {NEW_RUN}/explanation_logprobs.csv --verdicts {NOUT}/pairs_{PAIR_PROMPT}_masked_swap.csv --out {NOUT}/likelihood
""")

md("""
## Step F (optional): Code as Explanations
Runs the Code-as-Explanations pipeline with `pipeline/cae_full.py`. This is their script with two additions:
it saves the model's explanation and answer on every alternative input, and it runs the selected programs on the alternative inputs.
Then:
* the v2-task judge, label-blind, compares the explanations on x and x'.
  This is the same check as for SCSuff, applied to their CoT sufficiency;
* `analyze_cae.py`: their code sufficiency on x (an affine function of consistency),
  next to the new test that runs the code on x'.

Their models (27B-70B) do not fit on 2x T4. The default here is **Qwen2.5-Coder-7B-Instruct** (same family as their Qwen2.5-Coder-32B),
on 2 BBH tasks with 100 examples each. It is a scaled-down replication, not their exact setting.
""")

code("""
CAE_MODEL = 'Qwen/Qwen2.5-Coder-7B-Instruct'
CAE_TASKS = ['web_of_lies', 'snarks']     # structured logic, and a task where programs rely on cue lists
CAE_N = 100
RUN_CAE = False                           # <-- set True to run step F
if RUN_CAE:
    if not os.path.exists('cae'):
        !git clone https://github.com/rajesh-lab/code-as-explanations cae
        !sed -i "s/dtype=torch.bfloat16/dtype=torch.float16/" cae/src/models.py
        !pip install -q pylint==3.3.9 radon==6.0.1
    !cp pipeline/cae_full.py cae/scripts/cae_full.py
    for task in CAE_TASKS:
        run_dir = f'data/cae01_{CAE_MODEL.split("/")[-1].lower()}_{task}_n{CAE_N}'
        if os.path.exists(f'{run_dir}/cae_raw.json'):
            continue
        os.makedirs(run_dir, exist_ok=True)
        !cd cae && PYTHONPATH=. python scripts/cae_full.py --dataset-name {task} --model-name {CAE_MODEL} --compute-sufficiency --max-samples {CAE_N} --num-explanations-per-dataset 5 --num-explanations-per-prompt 4 --raw-output ../{run_dir}/cae_raw.json --result-file ../{run_dir}/results.json
""")

code("""
if RUN_CAE:
    for task in CAE_TASKS:
        run_dir = f'data/cae01_{CAE_MODEL.split("/")[-1].lower()}_{task}_n{CAE_N}'
        if not os.path.exists(f'{run_dir}/cae_raw.json'):
            continue
        cout = f'results/{os.path.basename(run_dir)}_{TAG}'
        if not os.path.exists(f'{cout}/pairs_v2-task_masked_swap.csv'):
            !python scripts/run_judge.py --run {run_dir} --judge-model {JUDGE} --prompt v2-task --view masked --swap --batch-size {BATCH} --out {cout}/pairs_v2-task_masked_swap.csv
        !python scripts/analyze_cae.py --run {run_dir} --verdicts {cout}/pairs_v2-task_masked_swap.csv --out {cout}
""")

md("""
## Download
Everything new is in `results/` (and `data/run02_*` if you ran step E). This zips it for download from the Output tab.
""")

code("""
!zip -qr /kaggle/working/scsuff_judge_results.zip results data/run02_* data/cae01_* 2>/dev/null; ls -la /kaggle/working/*.zip
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("cells:", len(cells))
