"""
Linear-in-parameters regression models.

Owner: Priyanshu Gupta (features + least squares with estimated noise variance)
       Sajal Mutneja   (Bayesian linear regression + evidence optimisation)

Every model exposes
    predict(X) -> dict(mean, var_mean, var_noise, var_pred)
where
    var_mean  : uncertainty about the latent mean  E[t|x]   (epistemic part)
    var_noise : variance of observation noise                (aleatoric part)
    var_pred  : variance used for a NEW noisy observation t* (what intervals use)
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------
# Feature maps
# --------------------------------------------------------------------------
class RBFFeatures:
    """phi(x) = [1, x, exp(-(x-c_j)^2 / (2 l^2))_j]  for 1-D inputs."""

    def __init__(self, centers, lengthscale=0.7):
        self.c = np.asarray(centers, float)
        self.l = float(lengthscale)

    def __call__(self, x):
        x = np.asarray(x, float).reshape(-1)
        rbf = np.exp(-0.5 * ((x[:, None] - self.c[None, :]) / self.l) ** 2)
        return np.column_stack([np.ones_like(x), x, rbf])


class PolyFeatures:
    def __init__(self, degree=1):
        self.d = degree

    def __call__(self, x):
        x = np.asarray(x, float).reshape(-1)
        return np.column_stack([x ** k for k in range(self.d + 1)])


class AffineFeatures:
    """[1, x] for multivariate x (used on the real dataset)."""

    def __call__(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return np.column_stack([np.ones(len(X)), X])


# --------------------------------------------------------------------------
# 1a. Least squares + estimated constant Gaussian noise variance
# --------------------------------------------------------------------------
class OLSGaussian:
    """
    w_hat     = argmin ||t - Phi w||^2               (minimum-norm via lstsq)
    sigma2_hat= ||t - Phi w_hat||^2 / (N - p)        (unbiased estimator)

    Predictive distributions
      plug-in   : t* ~ N(phi^T w_hat, sigma2_hat)    -- ignores parameter error
      full      : (t* - phi^T w_hat) / s ~ Student-t_{N-p},
                  s^2 = sigma2_hat (1 + phi^T (Phi^T Phi)^+ phi)
    Latent-mean confidence variance: sigma2_hat * phi^T (Phi^T Phi)^+ phi
    """

    def __init__(self, features, ridge=1e-8, mode="plugin"):
        self.phi = features
        self.ridge = ridge
        self.mode = mode

    def fit(self, X, t):
        P = self.phi(X)
        N, p = P.shape
        A = P.T @ P + self.ridge * np.eye(p)
        self.w = np.linalg.solve(A, P.T @ t)
        r = t - P @ self.w
        self.dof = max(N - p, 1)
        self.sigma2 = float(r @ r / self.dof)
        self.A_inv = np.linalg.inv(A)
        return self

    def predict(self, X):
        P = self.phi(X)
        mean = P @ self.w
        lev = np.einsum("ij,jk,ik->i", P, self.A_inv, P)
        var_mean = self.sigma2 * lev
        var_noise = np.full_like(mean, self.sigma2)
        if self.mode == "plugin":
            var_pred = var_noise
        else:
            var_pred = var_noise + var_mean
        return dict(mean=mean, var_mean=var_mean, var_noise=var_noise,
                    var_pred=var_pred,
                    dof=None if self.mode == "plugin" else self.dof)


# --------------------------------------------------------------------------
# 1b. Bayesian linear regression with evidence-optimised alpha, beta
# --------------------------------------------------------------------------
class BayesianLinearRegression:
    """
    Prior       w ~ N(0, alpha^{-1} I)
    Likelihood  t | x, w ~ N(phi(x)^T w, beta^{-1})
    Posterior   w | D ~ N(m_N, S_N),  S_N^{-1} = alpha I + beta Phi^T Phi,
                                       m_N = beta S_N Phi^T t
    Predictive  latent mean  : f(x)|D ~ N(phi^T m_N, phi^T S_N phi)
                observation  : t*|D   ~ N(phi^T m_N, 1/beta + phi^T S_N phi)

    alpha, beta are set by maximising the marginal likelihood (type-II ML,
    MacKay 1992; Bishop 2006, Sec. 3.5) using the fixed-point updates
        gamma = sum_i lam_i / (alpha + lam_i)
        alpha = gamma / m_N^T m_N,  1/beta = ||t - Phi m_N||^2 / (N - gamma)
    """

    def __init__(self, features, alpha=1.0, beta=1.0, optimise=True,
                 max_iter=500, tol=1e-6):
        self.phi = features
        self.alpha, self.beta = alpha, beta
        self.optimise = optimise
        self.max_iter, self.tol = max_iter, tol

    def _posterior(self, P, t):
        p = P.shape[1]
        S_inv = self.alpha * np.eye(p) + self.beta * P.T @ P
        S = np.linalg.inv(S_inv)
        m = self.beta * S @ P.T @ t
        return m, S

    def fit(self, X, t):
        P = self.phi(X)
        N, p = P.shape
        eig0 = np.linalg.eigvalsh(P.T @ P)
        for _ in range(self.max_iter if self.optimise else 1):
            m, S = self._posterior(P, t)
            if not self.optimise:
                break
            lam = self.beta * eig0
            gamma = float(np.sum(lam / (self.alpha + lam)))
            a_new = gamma / float(m @ m)
            r = t - P @ m
            b_new = (N - gamma) / float(r @ r)
            conv = abs(a_new - self.alpha) / self.alpha < self.tol and \
                abs(b_new - self.beta) / self.beta < self.tol
            self.alpha, self.beta = a_new, b_new
            if conv:
                break
        self.m, self.S = self._posterior(P, t)
        self.gamma = float(np.sum(self.beta * eig0 / (self.alpha + self.beta * eig0)))
        self.log_evidence = self._log_evidence(P, t)
        return self

    def _log_evidence(self, P, t):
        N, p = P.shape
        r = t - P @ self.m
        E = 0.5 * self.beta * r @ r + 0.5 * self.alpha * self.m @ self.m
        _, logdetA = np.linalg.slogdet(np.linalg.inv(self.S))
        return float(0.5 * p * np.log(self.alpha) + 0.5 * N * np.log(self.beta)
                     - E - 0.5 * logdetA - 0.5 * N * np.log(2 * np.pi))

    def predict(self, X):
        P = self.phi(X)
        mean = P @ self.m
        var_mean = np.einsum("ij,jk,ik->i", P, self.S, P)
        var_noise = np.full_like(mean, 1.0 / self.beta)
        return dict(mean=mean, var_mean=var_mean, var_noise=var_noise,
                    var_pred=var_noise + var_mean, dof=None)


def gaussian_or_t_quantile(level, dof=None):
    q = 0.5 + level / 2
    return stats.norm.ppf(q) if dof is None else stats.t.ppf(q, dof)
