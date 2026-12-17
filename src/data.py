"""
Data generation and loading.

Owner: Shriya Soni  (synthetic process, region design)
       Apurva Verma (real-data split, see load_diabetes_regions)

Synthetic process
-----------------
    t = f(x) + sigma(x) * eps,      eps ~ N(0, 1)
    f(x)     = sin(1.5 x) + 0.3 x
    sigma(x) = 0.1 + 0.1 |x|          (heteroscedastic, known)

Input regions on x in [-4, 6]
    dense   : [-4.0, -1.5]  and [2.0, 4.0]   many training points
    sparse  : [-1.5,  0.5]                   few training points
    gap     : ( 0.5,  2.0)                   NO training points (unobserved interval)
    extrap  : ( 4.0,  6.0]                   NO training points, outside the hull
"""
from __future__ import annotations

import numpy as np

REGIONS = {
    "dense":  [(-4.0, -1.5), (2.0, 4.0)],
    "sparse": [(-1.5, 0.5)],
    "gap":    [(0.5, 2.0)],
    "extrap": [(4.0, 6.0)],
}
REGION_ORDER = ["dense", "sparse", "gap", "extrap"]
X_DOMAIN = (-4.0, 6.0)


def f_true(x: np.ndarray) -> np.ndarray:
    return np.sin(1.5 * x) + 0.3 * x


def sigma_true(x: np.ndarray) -> np.ndarray:
    return 0.1 + 0.1 * np.abs(x)


def sample_t(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return f_true(x) + sigma_true(x) * rng.standard_normal(x.shape)


def _uniform_in(intervals, n, rng):
    lens = np.array([b - a for a, b in intervals])
    idx = rng.choice(len(intervals), size=n, p=lens / lens.sum())
    lo = np.array([intervals[i][0] for i in idx])
    hi = np.array([intervals[i][1] for i in idx])
    return lo + (hi - lo) * rng.random(n)


def make_synthetic(seed: int = 0, n_dense: int = 300, n_sparse: int = 12,
                   n_test_per_region: int = 2000):
    """Return dict with train arrays and per-region test arrays."""
    rng = np.random.default_rng(seed)
    x_dense = _uniform_in(REGIONS["dense"], n_dense, rng)
    x_sparse = _uniform_in(REGIONS["sparse"], n_sparse, rng)
    x_tr = np.concatenate([x_dense, x_sparse])
    t_tr = sample_t(x_tr, rng)

    test = {}
    for r in REGION_ORDER:
        xt = _uniform_in(REGIONS[r], n_test_per_region, rng)
        test[r] = (xt, sample_t(xt, rng))
    return {"x_train": x_tr, "t_train": t_tr, "test": test}


def region_of(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=object)
    for r, ivs in REGIONS.items():
        for a, b in ivs:
            out[(x >= a) & (x <= b)] = r
    return out


# --------------------------------------------------------------------------
# Real dataset: sklearn diabetes (Efron et al., 2004), 442 patients, 10 feats.
# Two test regions:
#   "in-dist" : random held-out patients from the same covariate range
#   "shift"   : patients with BMI above the 80th percentile, never seen in
#               training  (a covariate-shift / extrapolation region)
# --------------------------------------------------------------------------
def load_diabetes_regions(seed: int = 0, shift_quantile: float = 0.8,
                          test_frac: float = 0.25):
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True)
    rng = np.random.default_rng(seed)
    bmi = X[:, 2]
    thr = np.quantile(bmi, shift_quantile)
    shift = bmi > thr
    idx_in = np.where(~shift)[0]
    rng.shuffle(idx_in)
    n_te = int(round(test_frac * len(idx_in)))
    te_in, tr = idx_in[:n_te], idx_in[n_te:]
    te_sh = np.where(shift)[0]

    # standardise with training statistics only
    mx, sx = X[tr].mean(0), X[tr].std(0)
    my, sy = y[tr].mean(), y[tr].std()
    Z = (X - mx) / sx
    T = (y - my) / sy
    return {
        "x_train": Z[tr], "t_train": T[tr],
        "test": {"in-dist": (Z[te_in], T[te_in]), "shift": (Z[te_sh], T[te_sh])},
        "y_scale": sy,
    }
