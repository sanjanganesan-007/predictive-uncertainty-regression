"""
Task 5: narrow-but-inaccurate intervals and a three-way error decomposition.

Owner: Sanjan Ganesan

For a fitted predictive mean mu_D(x) (D = random training set) the expected
squared error for a NEW observation t* at x splits exactly as

  E_{D,t*}[(t* - mu_D(x))^2] =  sigma^2(x)                       observation noise
                              + (f*(x) - f(x))^2                  approximation bias
                              + (E_D mu_D(x) - f*(x))^2           estimation bias
                              + Var_D mu_D(x)                     estimation variance
                                                                  (limited data)
where f* is the best function the model class reaches given (practically)
unlimited data from the same design.  We estimate every term by Monte Carlo
(R independent training sets, f* = fit on a 20x larger set) and compare with
what each model *reports*:
    reported aleatoric = var_noise(x)      reported epistemic = var_mean(x)

Run: python run_failure_case.py --R 20
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)  # outputs go to results/ and figures/ under the repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import (make_synthetic, f_true, sigma_true, sample_t, REGIONS,
                  REGION_ORDER, X_DOMAIN, region_of)
from linear_models import BayesianLinearRegression, PolyFeatures
from models_factory import SYN_FEATURES, NN_SYN
from nn_model import HeteroscedasticNN, DeepEnsemble
from metrics import evaluate
from plotting import style, shade_regions, MODEL_COLORS, PALETTE, INK, INK2
import matplotlib.pyplot as plt

XS = np.linspace(*X_DOMAIN, 400)


def builders():
    return {
        "BLR (RBF basis)": (lambda s: BayesianLinearRegression(SYN_FEATURES), False),
        "BLR (linear: inadequate class)":
            (lambda s: BayesianLinearRegression(PolyFeatures(1)), False),
        "Het-NN": (lambda s: HeteroscedasticNN(seed=s, **NN_SYN), True),
    }


def fitpred(model, nn, x, t, xs=XS):
    model.fit(x[:, None] if nn else x, t)
    return model.predict(xs[:, None] if nn else xs)


def decomposition(R):
    rows, curves = [], {}
    big = make_synthetic(seed=999, n_dense=6000, n_sparse=240)
    for name, (build, nn) in builders().items():
        fstar = fitpred(build(999), nn, big["x_train"], big["t_train"])["mean"]
        mus, vn, vm = [], [], []
        for r in range(R):
            D = make_synthetic(seed=1000 + r)
            p = fitpred(build(r), nn, D["x_train"], D["t_train"])
            mus.append(p["mean"]); vn.append(p["var_noise"]); vm.append(p["var_mean"])
        mus, vn, vm = map(np.array, (mus, vn, vm))
        if nn:   # epistemic for the NN family is reported by a deep ensemble
            D = make_synthetic(seed=1000)
            vm_rep = fitpred(DeepEnsemble(M=5, seed=7, **NN_SYN), True,
                             D["x_train"], D["t_train"])["var_mean"]
            vm_rep = np.broadcast_to(vm_rep, mus.shape)
        else:
            vm_rep = vm
        c = dict(noise=sigma_true(XS) ** 2,
                 approx_bias2=(fstar - f_true(XS)) ** 2,
                 est_bias2=(mus.mean(0) - fstar) ** 2,
                 est_var=mus.var(0),
                 rep_noise=vn.mean(0), rep_epi=vm_rep.mean(0))
        curves[name] = c
        reg = region_of(XS)
        for rg in REGION_ORDER:
            k = reg == rg
            rows.append(dict(model=name, region=rg,
                             **{key: float(np.mean(v[k])) for key, v in c.items()}))
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/decomposition_by_region.csv", index=False)
    latex_decomp(df)
    plot_decomp(curves)
    return df


def latex_decomp(df):
    L = [r"\begin{tabular}{llrrrr|rr}", r"\toprule",
         r" & & \multicolumn{4}{c|}{True (Monte Carlo)} & \multicolumn{2}{c}{Reported by model} \\",
         r"Model & Region & $\sigma^2$ & approx.\ bias$^2$ & est.\ bias$^2$ & est.\ var & aleatoric & epistemic \\",
         r"\midrule"]
    for m in dict.fromkeys(df.model):
        sub = df[df.model == m]
        for i, (_, r) in enumerate(sub.iterrows()):
            f = lambda v: f"{v:.3f}" if v < 100 else f"{v:.1e}"
            L.append(f"{m if i == 0 else ''} & {r.region} & {f(r.noise)} & {f(r.approx_bias2)} & "
                     f"{f(r.est_bias2)} & {f(r.est_var)} & {f(r.rep_noise)} & {f(r.rep_epi)} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    open("results/decomposition_table.tex", "w").write("\n".join(L).replace("Het-NN &", "Het-NN$^\\dagger$ &"))


def plot_decomp(curves):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
    for ax, (name, c) in zip(axes, curves.items()):
        ax.set_yscale("log"); ax.set_ylim(1e-5, 1e2)
        shade_regions(ax, REGIONS, y=60)
        ax.plot(XS, c["noise"], color=INK, lw=1.6, label=r"true noise $\sigma^2(x)$")
        ax.plot(XS, c["rep_noise"], color=PALETTE[0], lw=1.6, ls="--",
                label="reported aleatoric")
        ax.plot(XS, c["est_var"], color=PALETTE[2], lw=1.6,
                label=r"true estimation var. $\mathrm{Var}_D\,\mu_D$")
        ax.plot(XS, np.maximum(c["rep_epi"], 1e-6), color=PALETTE[2], lw=1.6, ls="--",
                label="reported epistemic")
        ax.plot(XS, np.maximum(c["approx_bias2"] + c["est_bias2"], 1e-6),
                color=PALETTE[7], lw=1.6, label=r"bias$^2$ (approx.+estim.)")
        ax.set_title(name, loc="left", fontsize=9); ax.set_xlabel("$x$")
    axes[0].set_ylabel("variance / squared error")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07))
    axes[2].text(0.98, 0.04, "epistemic from 5-member ensemble", transform=axes[2].transAxes,
                 ha="right", fontsize=6.5, color=INK2)
    fig.tight_layout(); fig.savefig("figures/fig_decomposition.png"); plt.close(fig)


# --------------------------------------------------------------------------
def narrow_but_wrong():
    """Two constructed failures."""
    rng = np.random.default_rng(3)
    # (A) inadequate class + plenty of data  -> posterior over w collapses
    x = rng.uniform(-4, 4, 2000); t = sample_t(x, rng)
    blr_lin = BayesianLinearRegression(PolyFeatures(1)).fit(x, t)
    xt = rng.uniform(-4, 4, 20000); tt = sample_t(xt, rng)
    pA = blr_lin.predict(xt)
    eA = evaluate(pA, tt, f_true(xt))
    eA["latent_band_width95"] = float(np.mean(2 * 1.96 * np.sqrt(pA["var_mean"])))
    # conditional coverage in x-bins
    bins = np.linspace(-4, 4, 33); mid = (bins[1:] + bins[:-1]) / 2
    lo, hi = pA["mean"] - 1.96 * np.sqrt(pA["var_pred"]), pA["mean"] + 1.96 * np.sqrt(pA["var_pred"])
    inside = (tt >= lo) & (tt <= hi)
    cond_cov = [inside[(xt >= a) & (xt < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
    hl = 1.96 * np.sqrt(pA["var_mean"])
    f_in = np.abs(f_true(xt) - pA["mean"]) <= hl
    cond_covf = [f_in[(xt >= a) & (xt < b)].mean() for a, b in zip(bins[:-1], bins[1:])]

    # (B) single heteroscedastic NN on the standard design: sparse/gap/extrap
    D = make_synthetic(seed=0)
    nn = HeteroscedasticNN(seed=0, **NN_SYN).fit(D["x_train"][:, None], D["t_train"])
    ens = DeepEnsemble(M=5, seed=0, **NN_SYN).fit(D["x_train"][:, None], D["t_train"])
    eB = {}
    for r in REGION_ORDER:
        xr, tr = D["test"][r]
        eB[r] = {"Het-NN": evaluate(nn.predict(xr[:, None]), tr),
                 "Deep Ens.": evaluate(ens.predict(xr[:, None]), tr)}
    rows = [dict(case="A: BLR linear, n=2000", region="[-4,4]", model="BLR-linear", **eA)]
    for r in REGION_ORDER:
        for m, e in eB[r].items():
            rows.append(dict(case="B: NN extrapolation", region=r, model=m, **e))
    pd.DataFrame(rows).to_csv("results/narrow_but_wrong.csv", index=False)

    style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2),
                             gridspec_kw=dict(width_ratios=[1.2, 0.8, 1.2]))
    xs = np.linspace(-4, 4, 400); p = blr_lin.predict(xs)
    ax = axes[0]
    ax.scatter(x[::4], t[::4], s=3, color=INK2, alpha=0.35, lw=0)
    ax.fill_between(xs, p["mean"] - 1.96 * np.sqrt(p["var_pred"]),
                    p["mean"] + 1.96 * np.sqrt(p["var_pred"]), color=PALETTE[1],
                    alpha=0.18, lw=0, label="95% interval for $t$")
    ax.fill_between(xs, p["mean"] - 1.96 * np.sqrt(p["var_mean"]),
                    p["mean"] + 1.96 * np.sqrt(p["var_mean"]), color=PALETTE[1],
                    alpha=0.9, lw=0, label=f"95% latent band (width {eA['latent_band_width95']:.3f})")
    ax.plot(xs, f_true(xs), color=INK, ls="--", lw=1.1, label="true $f$")
    ax.set_title("(A) Linear BLR, n = 2000: confident and biased", loc="left", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper left"); ax.set_xlabel("$x$")
    ax = axes[1]
    ax.bar(mid - 0.06, cond_cov, width=0.11, color="#9c9a92", label="interval for $t$ covers $t$")
    ax.bar(mid + 0.06, cond_covf, width=0.11, color=PALETTE[1], label="latent band covers $f$")
    ax.axhline(0.95, color=INK, ls="--", lw=1)
    ax.set_ylim(0, 1.25); ax.set_xlabel("$x$ (bins of width 0.25)")
    ax.legend(fontsize=6.3, loc="upper left", ncol=1)
    ax.set_title("(A) 95% coverage within $x$-bins", loc="left", fontsize=9)
    ax = axes[2]
    xs = np.linspace(-2, 6, 400)
    ax.set_ylim(-3, 4.3); ax.set_xlim(-2, 6)
    shade_regions(ax, {k: v for k, v in REGIONS.items()}, y=4.2)
    for mdl, c, lab in [(nn, PALETTE[2], "single Het-NN"), (ens, PALETTE[3], "deep ensemble")]:
        q = mdl.predict(xs[:, None]); h = 1.96 * np.sqrt(q["var_pred"])
        ax.fill_between(xs, q["mean"] - h, q["mean"] + h, color=c, alpha=0.25, lw=0)
        ax.plot(xs, q["mean"], color=c, lw=1.6, label=lab)
    ax.plot(xs, f_true(xs), color=INK, ls="--", lw=1.1, label="true $f$")
    ax.scatter(D["x_train"], D["t_train"], s=5, color=INK2, lw=0)
    ax.set_title("(B) Single Het-NN off the data: narrow and wrong", loc="left", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 0.9)); ax.set_xlabel("$x$")
    fig.tight_layout(); fig.savefig("figures/fig_narrow_but_wrong.png"); plt.close(fig)
    return eA, eB


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--R", type=int, default=20)
    a = ap.parse_args()
    eA, eB = narrow_but_wrong()
    print("Case A:", {k: round(v, 4) for k, v in eA.items()})
    for r, d in eB.items():
        print("Case B", r, {m: (round(e['Cov95'], 3), round(e['Wid95'], 3)) for m, e in d.items()})
    print(decomposition(a.R).round(4).to_string())
