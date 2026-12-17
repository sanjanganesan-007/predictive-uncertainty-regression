"""
Tasks 1-4 on the synthetic process: fit all models over several seeds and
report MSE, NLL, 90/95% coverage and width *separately per input region*.

Owners: Shriya Soni (data/regions), Apurva Verma (evaluation loop & tables)
Run:    python run_synthetic.py --seeds 5
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)  # outputs go to results/ and figures/ under the repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import (make_synthetic, f_true, sigma_true, REGIONS, REGION_ORDER,
                  X_DOMAIN)
from metrics import evaluate, coverage_curve
from models_factory import synthetic_models, is_nn
from plotting import style, shade_regions, MODEL_COLORS, INK, INK2
import matplotlib.pyplot as plt

OUT, FIG = "results", "figures"


def predict(model, name, x):
    return model.predict(x[:, None] if is_nn(name) else x)


def main(n_seeds):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    rows, fitted0, curves = [], None, {}
    for seed in range(n_seeds):
        D = make_synthetic(seed)
        x, t = D["x_train"], D["t_train"]
        models = synthetic_models(seed)
        for name, m in models.items():
            m.fit(x[:, None] if is_nn(name) else x, t)
            for r in REGION_ORDER:
                xt, tt = D["test"][r]
                p = predict(m, name, xt)
                e = evaluate(p, tt, f_true(xt))
                rows.append(dict(seed=seed, model=name, region=r, **e))
                if seed == 0:
                    curves[(name, r)] = coverage_curve(p, tt)
            print(f"seed {seed} {name:16s} done", flush=True)
        if seed == 0:
            fitted0 = (D, models)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/synthetic_all_seeds.csv", index=False)
    agg = df.groupby(["region", "model"]).agg(["mean", "std"]).drop(columns="seed")
    agg.to_csv(f"{OUT}/synthetic_summary.csv")
    write_latex_table(df, f"{OUT}/synthetic_table.tex")

    D, models = fitted0
    blr = models["BLR"]
    json.dump({"BLR_alpha": blr.alpha, "BLR_noise_var": 1 / blr.beta,
               "BLR_gamma_eff_params": blr.gamma,
               "BLR_log_evidence": blr.log_evidence,
               "OLS_sigma2_hat": models["OLS (plug-in)"].sigma2,
               "n_train": int(len(D["x_train"]))},
              open(f"{OUT}/synthetic_hyperparams_seed0.json", "w"), indent=2)
    plot_data(D)
    plot_predictive(D, models)
    plot_region_bars(df)
    plot_calibration(curves)


# --------------------------------------------------------------------------
def write_latex_table(df, path):
    g = df.groupby(["region", "model"]).mean(numeric_only=True)
    s = df.groupby(["region", "model"]).std(numeric_only=True)
    order = list(dict.fromkeys(df.model))
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Region & Model & MSE & NLL & Cov$_{90}$ & Wid$_{90}$ & Cov$_{95}$ & Wid$_{95}$ \\",
             r"\midrule"]
    for r in REGION_ORDER:
        for i, mname in enumerate(order):
            a, b = g.loc[(r, mname)], s.loc[(r, mname)]
            def fm(k, d=2):
                v = a[k]
                if abs(v) >= 1e3:
                    return f"{v:.1e}"
                return f"{v:.{d}f}\\,{{\\scriptsize$\\pm${b[k]:.{d}f}}}"
            lines.append(f"{r if i == 0 else ''} & {mname} & {fm('MSE')} & {fm('NLL')} & "
                         f"{fm('Cov90')} & {fm('Wid90')} & {fm('Cov95')} & {fm('Wid95')} \\\\")
        lines.append(r"\midrule" if r != REGION_ORDER[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines))


def plot_data(D):
    style()
    xs = np.linspace(*X_DOMAIN, 600)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.set_ylim(-3.5, 4.2)
    shade_regions(ax, REGIONS, y=4.1)
    ax.fill_between(xs, f_true(xs) - 1.96 * sigma_true(xs),
                    f_true(xs) + 1.96 * sigma_true(xs), color="#9c9a92",
                    alpha=0.25, lw=0, label=r"$f(x)\pm1.96\,\sigma(x)$")
    ax.plot(xs, f_true(xs), color=INK, lw=1.4, label="$f(x)$")
    ax.scatter(D["x_train"], D["t_train"], s=8, color="#2a78d6",
               edgecolor="white", linewidth=0.4, zorder=3, label="training data")
    ax.set_xlabel("$x$"); ax.set_ylabel("$t$")
    ax.legend(loc="lower right", ncol=3)
    ax.set_title(f"Synthetic process with dense, sparse, gap and extrapolation regions "
                 f"(n = {len(D['x_train'])})", loc="left")
    fig.savefig(f"{FIG}/fig_data_regions.png"); plt.close(fig)


def plot_predictive(D, models):
    style()
    xs = np.linspace(*X_DOMAIN, 600)
    names = ["OLS (plug-in)", "BLR", "Het-NN", "Deep Ens. (M=5)"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), names):
        p = predict(models[name], name, xs)
        c = MODEL_COLORS[name]
        ax.set_ylim(-3.5, 4.5)
        shade_regions(ax, REGIONS, y=4.4)
        h_obs = 1.96 * np.sqrt(p["var_pred"])
        h_lat = 1.96 * np.sqrt(np.maximum(p["var_mean"], 0))
        ax.fill_between(xs, p["mean"] - h_obs, p["mean"] + h_obs, color=c,
                        alpha=0.18, lw=0, label="95% interval for new $t$")
        ax.fill_between(xs, p["mean"] - h_lat, p["mean"] + h_lat, color=c,
                        alpha=0.45, lw=0, label="95% band for latent mean")
        ax.plot(xs, f_true(xs), color=INK, lw=1.0, ls="--", label="true $f$")
        ax.plot(xs, p["mean"], color=c, lw=1.8, label="predictive mean")
        ax.scatter(D["x_train"], D["t_train"], s=4, color=INK2, alpha=0.5, lw=0)
        ax.set_title(name, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    for ax in axes[1]:
        ax.set_xlabel("$x$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$t$")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_predictive_bands.png"); plt.close(fig)


def plot_region_bars(df):
    style()
    g = df.groupby(["region", "model"]).mean(numeric_only=True)
    order = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    w = 0.8 / len(order)
    xs = np.arange(len(REGION_ORDER))
    for k, (ax, key, title) in enumerate(zip(
            axes, ["Cov95", "Wid95", "NLL"],
            ["Empirical coverage of nominal 95% interval",
             "Mean width of 95% interval", "Predictive NLL (lower is better)"])):
        for i, m in enumerate(order):
            vals = [g.loc[(r, m), key] for r in REGION_ORDER]
            if key == "NLL":
                vals = np.clip(vals, None, 6)
            ax.bar(xs + (i - (len(order) - 1) / 2) * w, vals, w * 0.92,
                   color=MODEL_COLORS[m], label=m)
        if key == "Cov95":
            ax.axhline(0.95, color=INK, lw=1, ls="--")
            ax.set_ylim(0, 1.05)
        if key == "NLL":
            ax.set_ylim(-1, 6.2); ax.text(3.4, 6.05, "clipped at 6", fontsize=6,
                                           ha="right", color=INK2)
        ax.set_xticks(xs, REGION_ORDER)
        ax.set_title(title, loc="left", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_region_metrics.png"); plt.close(fig)


def plot_calibration(curves):
    style()
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, r in zip(axes, REGION_ORDER):
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
        for (name, rr), (lv, cv) in curves.items():
            if rr == r:
                ax.plot(lv, cv, color=MODEL_COLORS[name], label=name)
        ax.set_title(r, loc="left"); ax.set_xlabel("nominal level")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("empirical coverage")
    axes[0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_calibration_curves.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    main(ap.parse_args().seeds)
