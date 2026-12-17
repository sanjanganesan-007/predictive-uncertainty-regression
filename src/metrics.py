"""
Evaluation metrics, computed per input region.

Owner: Apurva Verma

For a Gaussian predictive N(m, s^2) (or Student-t when `dof` is given):
    MSE        = mean (t - m)^2
    NLL        = mean -log p(t | x)
    coverage_a = fraction of t inside the central a-interval
    width_a    = mean length of that interval
"""
from __future__ import annotations

import numpy as np
from scipy import stats

LEVELS = (0.90, 0.95)


def _q(level, dof):
    p = 0.5 + level / 2
    return stats.norm.ppf(p) if dof is None else stats.t.ppf(p, dof)


def predictive_nll(t, mean, var, dof=None):
    s = np.sqrt(var)
    if dof is None:
        return float(-np.mean(stats.norm.logpdf(t, mean, s)))
    return float(-np.mean(stats.t.logpdf(t, dof, mean, s)))


def interval(mean, var, level, dof=None):
    h = _q(level, dof) * np.sqrt(var)
    return mean - h, mean + h


def evaluate(pred: dict, t: np.ndarray, f_true: np.ndarray | None = None):
    m, v, dof = pred["mean"], pred["var_pred"], pred.get("dof")
    out = {"MSE": float(np.mean((t - m) ** 2)),
           "NLL": predictive_nll(t, m, v, dof)}
    for a in LEVELS:
        lo, hi = interval(m, v, a, dof)
        k = int(round(a * 100))
        out[f"Cov{k}"] = float(np.mean((t >= lo) & (t <= hi)))
        out[f"Wid{k}"] = float(np.mean(hi - lo))
    if f_true is not None:
        # coverage of the TRUE latent mean by the model's latent-mean band
        vm = np.maximum(pred["var_mean"], 1e-300)
        lo, hi = interval(m, vm, 0.95)
        out["CovF95_latent"] = float(np.mean((f_true >= lo) & (f_true <= hi)))
        # how often the observation-interval is (wrongly) used for f
        out["MSE_f"] = float(np.mean((f_true - m) ** 2))
    return out


def coverage_curve(pred, t, levels=np.linspace(0.05, 0.99, 30)):
    m, v, dof = pred["mean"], pred["var_pred"], pred.get("dof")
    cov = []
    for a in levels:
        lo, hi = interval(m, v, a, dof)
        cov.append(np.mean((t >= lo) & (t <= hi)))
    return levels, np.array(cov)
