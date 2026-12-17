"""
Task 3b/4: real regression dataset (sklearn diabetes, Efron et al. 2004).

Regions:  'in-dist' = random held-out patients;
          'shift'   = patients with BMI above the 80th percentile, absent from
                      training (covariate shift / extrapolation).
Owner: Apurva Verma
Run:   python run_real.py --splits 5
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)  # outputs go to results/ and figures/ under the repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_diabetes_regions
from metrics import evaluate
from models_factory import real_models
from plotting import style, MODEL_COLORS, INK, INK2
import matplotlib.pyplot as plt

REGIONS = ["in-dist", "shift"]


def main(n_splits):
    rows = []
    for s in range(n_splits):
        D = load_diabetes_regions(seed=s)
        for name, m in real_models(s).items():
            m.fit(D["x_train"], D["t_train"])
            for r in REGIONS:
                X, t = D["test"][r]
                rows.append(dict(split=s, model=name, region=r,
                                 **evaluate(m.predict(X), t)))
        print("split", s, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/real_all_splits.csv", index=False)
    df.groupby(["region", "model"]).agg(["mean", "std"]).drop(columns="split") \
      .to_csv("results/real_summary.csv")
    latex(df)
    plot(df)


def latex(df):
    g = df.groupby(["region", "model"]).mean(numeric_only=True)
    s = df.groupby(["region", "model"]).std(numeric_only=True)
    order = list(dict.fromkeys(df.model))
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Region & Model & MSE & NLL & Cov$_{90}$ & Wid$_{90}$ & Cov$_{95}$ & Wid$_{95}$ \\",
         r"\midrule"]
    for r in REGIONS:
        for i, m in enumerate(order):
            a, b = g.loc[(r, m)], s.loc[(r, m)]
            f = lambda k: (f"{a[k]:.1e}" if abs(a[k]) >= 1e3 else f"{a[k]:.2f}\\,{{\\scriptsize$\\pm${b[k]:.2f}}}")
            L.append(f"{r if i == 0 else ''} & {m} & {f('MSE')} & {f('NLL')} & "
                     f"{f('Cov90')} & {f('Wid90')} & {f('Cov95')} & {f('Wid95')} \\\\")
        L.append(r"\midrule" if r != REGIONS[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    open("results/real_table.tex", "w").write("\n".join(L))


def plot(df):
    style()
    g = df.groupby(["region", "model"]).mean(numeric_only=True)
    order = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    w = 0.8 / len(order); xs = np.arange(len(REGIONS))
    for ax, key, title in zip(axes, ["MSE", "NLL", "Cov95"],
                              ["Test MSE (standardised units)", "Predictive NLL",
                               "Coverage of nominal 95% interval"]):
        for i, m in enumerate(order):
            ax.bar(xs + (i - (len(order) - 1) / 2) * w,
                   [g.loc[(r, m), key] for r in REGIONS], w * 0.92,
                   color=MODEL_COLORS[m], label=m)
        if key == "Cov95":
            ax.axhline(0.95, color=INK, ls="--", lw=1); ax.set_ylim(0, 1.02)
        if key in ("MSE", "NLL"):
            ax.set_ylim(0, 5 if key == "NLL" else 3)
            ax.text(1.45, ax.get_ylim()[1] * 0.97, "bars clipped", fontsize=6,
                    ha="right", va="top", color=INK2)
        ax.set_xticks(xs, REGIONS); ax.set_title(title, loc="left", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(); fig.savefig("figures/fig_real_metrics.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", type=int, default=5)
    main(ap.parse_args().splits)
