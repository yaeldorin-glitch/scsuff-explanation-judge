"""README figure: (a) filtered SCSuff vs nulls, (b) log g(e|x') - log g(e|x) per token.

    python scripts/make_figure.py --analysis results/run01_v1judge/analysis.json \
        --lp-pairs results/run01_likelihood/pairs_with_delta.csv \
        --lp data/run01_qwen3-0.6b_imdb_n100/explanation_logprobs.csv --out results/figures/run01_summary.png
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3 (light)
NULL = "#9c9c9c"

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def panel_a(ax, res):
    f, m, k = res["filter_SAME"], res["filter_SAME_vs_answer_matched_null"], res["filter_answer_kept_trivial"]
    rows = [  # label, value, interval, color
        ("Paper: all rewrites", f["paper_mean_on_these_samples"], None, S1),
        ("Keep v1-judge SAME only", f["selected_mean"], None, S1),
        ("Random rewrites, same count", f["null_mean"], f["null_95"], NULL),
        ("Random rewrites, same count\nand same answer kept/changed mix", m["null_mean"], m["null_95"], NULL),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, ci, c) in zip(y, rows):
        if ci:
            ax.plot(ci, [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot([v], [yi], "o", ms=9, color=c, mec="white", mew=2, zorder=3)
        ax.text(v, yi + 0.28, f"{v:.3f}", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.7, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"mean SCSuff on the {f['n_samples']} reviews with ≥1 SAME rewrite")
    ax.set_title("(a) The judge's gain is explained by the answer", loc="left", color=INK, fontsize=11)
    ax.text(0.7, -0.55, f"gain over answer-matched null: {m['gain_over_null']:+.3f} (p = {m['p_value_one_sided']:.2f}); "
            "intervals: 95% of 2,000 draws", color=INK2, fontsize=8, va="bottom")


def panel_b(ax, pairs_csv, lp_csv):
    rows = list(csv.DictReader(open(pairs_csv, encoding="utf-8")))
    kept = [float(r["delta_per_token"]) for r in rows if r["answer_kept"] == "True"]
    changed = [float(r["delta_per_token"]) for r in rows if r["answer_kept"] == "False"]
    base, ctrl = {}, {}
    for r in csv.DictReader(open(lp_csv, encoding="utf-8")):
        if r["kind"] == "orig_expl|orig_input":
            base[r["sample_id"]] = (float(r["lp_total"]), int(r["n_tokens"]))
        elif r["kind"].startswith("orig_expl|other_input"):
            ctrl[r["sample_id"]] = float(r["lp_total"])
    other = [(ctrl[s] - base[s][0]) / base[s][1] for s in ctrl if s in base]
    groups = [("Rewrite, answer kept", kept, S1), ("Rewrite, answer changed", changed, S2),
              ("A different review\n(control)", other, S3)]
    rng = np.random.default_rng(0)
    y = np.arange(len(groups))[::-1]
    for yi, (lab, vals, c) in zip(y, groups):
        v = np.asarray(vals)
        ax.scatter(v, yi + rng.uniform(-0.22, 0.22, len(v)), s=12, color=c, alpha=0.45, lw=0)
        med = np.median(v)
        ax.plot([med, med], [yi - 0.32, yi + 0.32], color=INK, lw=2, solid_capstyle="round")
        ax.text(med, yi + 0.36, f"median {med:.2f}  (n={len(v)})", ha="center", va="bottom", color=INK, fontsize=9)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, [g[0] for g in groups])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(groups) - 0.25)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("log g(e | input) − log g(e | x), nats per token  (0 = as likely as on the original review)")
    ax.set_title("(b) How likely is the original explanation e after the rewrite?", loc="left", color=INK, fontsize=11)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--analysis", required=True)
    p.add_argument("--lp-pairs", required=True)
    p.add_argument("--lp", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = json.loads(Path(a.analysis).read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), gridspec_kw={"height_ratios": [1, 1], "hspace": 0.55})
    panel_a(ax1, res)
    panel_b(ax2, a.lp_pairs, a.lp)
    fig.text(0.01, 0.005, "Run 01: Qwen3-0.6B, IMDB, 100 reviews × 5 rewrites. v1 judge: Qwen3-8B.",
             color=INK2, fontsize=8)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160, bbox_inches="tight", facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
