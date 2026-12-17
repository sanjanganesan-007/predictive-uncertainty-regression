"""Central place where every compared model is configured."""
import numpy as np

from linear_models import (OLSGaussian, BayesianLinearRegression,
                           RBFFeatures, AffineFeatures)
from nn_model import HeteroscedasticNN, DeepEnsemble

# Same 1-D basis for OLS and BLR: 9 Gaussian bumps on the training hull
SYN_FEATURES = RBFFeatures(np.linspace(-4, 4, 9), lengthscale=1.0)
NN_SYN = dict(hidden=(64, 64), epochs=2000, warmup=300, lr=3e-3,
              weight_decay=1e-4)
NN_REAL = dict(hidden=(32, 32), epochs=1000, warmup=200, lr=3e-3,
               weight_decay=1e-3, val_frac=0.2, patience=100)
# ablation: same network without early stopping (overfits the variance)
NN_REAL_NOES = dict(hidden=(32, 32), epochs=1000, warmup=200, lr=3e-3,
                    weight_decay=1e-3)


def synthetic_models(seed):
    return {
        "OLS (plug-in)": OLSGaussian(SYN_FEATURES, mode="plugin"),
        "OLS (full, t)": OLSGaussian(SYN_FEATURES, mode="full"),
        "BLR": BayesianLinearRegression(SYN_FEATURES),
        "Het-NN": HeteroscedasticNN(seed=seed, **NN_SYN),
        "Deep Ens. (M=5)": DeepEnsemble(M=5, seed=seed, **NN_SYN),
    }


def real_models(seed):
    f = AffineFeatures()
    return {
        "OLS (plug-in)": OLSGaussian(f, mode="plugin"),
        "OLS (full, t)": OLSGaussian(f, mode="full"),
        "BLR": BayesianLinearRegression(f),
        "Het-NN": HeteroscedasticNN(seed=seed, **NN_REAL),
        "Deep Ens. (M=5)": DeepEnsemble(M=5, seed=seed, **NN_REAL),
        "Het-NN (no early stop)": HeteroscedasticNN(seed=seed, **NN_REAL_NOES),
    }


def is_nn(name):
    return "NN" in name or "Ens" in name
