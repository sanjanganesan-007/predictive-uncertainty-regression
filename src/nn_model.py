"""
Heteroscedastic (mean-variance) neural network.

Owner: Vansh Madhwani

Model
    t | x, theta ~ N( mu_theta(x), v_theta(x) )

Negative log-likelihood (per data set of N points)
    NLL(theta) = sum_n [ 1/2 log(2 pi) + 1/2 log v_theta(x_n)
                         + (t_n - mu_theta(x_n))^2 / (2 v_theta(x_n)) ]

Positive variance parametrisation
    v_theta(x) = softplus(s_theta(x)) + v_min,   softplus(s) = log(1 + e^s)

    * softplus is smooth, monotone and ~linear for large s, so gradients do
      not explode the way exp(s) does (Lakshminarayanan et al., 2017).
    * v_min > 0 is a floor. Without it the NLL is unbounded below: a flexible
      network can drive mu(x_n) -> t_n and v(x_n) -> 0 at a training point,
      sending -1/2 log v -> +inf. The floor also bounds the gradient of the
      residual term by 1/v_min. We choose v_min = (1e-3 * std(t_train))^2,
      i.e. far below any plausible noise level, so it acts only as a
      numerical safeguard and never as an informative prior.

Training tricks
    * inputs / targets standardised;
    * warm-up: first `warmup` epochs fit mu with MSE only, then optimise the
      full NLL (avoids the "variance explains everything" local minimum,
      Nix & Weigend 1994; Seitzer et al. 2022);
    * optional beta-NLL (Seitzer et al. 2022): weight each term by v^beta
      (stop-gradient). beta=0 recovers the plain NLL.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


class MeanVarianceMLP(nn.Module):
    def __init__(self, d_in, hidden=(64, 64), v_min=1e-6):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 2)
        self.v_min = v_min

    def forward(self, x):
        h = self.head(self.body(x))
        mu = h[:, 0]
        v = F.softplus(h[:, 1]) + self.v_min
        return mu, v


def gaussian_nll(mu, v, t, beta=0.0):
    nll = 0.5 * (torch.log(2 * torch.pi * v) + (t - mu) ** 2 / v)
    if beta > 0:
        nll = nll * v.detach() ** beta
    return nll.mean()


class HeteroscedasticNN:
    def __init__(self, hidden=(64, 64), epochs=3000, warmup=500, lr=3e-3,
                 weight_decay=1e-4, beta=0.0, v_floor_rel=1e-3, seed=0,
                 val_frac=0.0, patience=200):
        self.val_frac, self.patience = val_frac, patience
        self.hidden, self.epochs, self.warmup = hidden, epochs, warmup
        self.lr, self.wd, self.beta = lr, weight_decay, beta
        self.v_floor_rel, self.seed = v_floor_rel, seed

    def fit(self, X, t):
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[0] == 1 and len(t) != 1:
            X = X.T
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-12
        self.mt, self.st = float(np.mean(t)), float(np.std(t))
        Xs = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
        ts = torch.tensor((t - self.mt) / self.st, dtype=torch.float32)
        torch.manual_seed(self.seed)
        # optional early stopping on a held-out validation NLL
        Xv = tv = None
        if self.val_frac > 0:
            perm = torch.randperm(len(ts))
            nv = int(round(self.val_frac * len(ts)))
            iv, it = perm[:nv], perm[nv:]
            Xv, tv, Xs, ts = Xs[iv], ts[iv], Xs[it], ts[it]
        best, best_state, since = np.inf, None, 0
        # floor in standardised units: (v_floor_rel * std(t))^2 / std(t)^2
        self.net = MeanVarianceMLP(X.shape[1], self.hidden,
                                   v_min=self.v_floor_rel ** 2)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                               weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        self.history = []
        for ep in range(self.epochs):
            opt.zero_grad()
            mu, v = self.net(Xs)
            if ep < self.warmup:
                loss = F.mse_loss(mu, ts)
            else:
                loss = gaussian_nll(mu, v, ts, self.beta)
            loss.backward()
            opt.step()
            sched.step()
            self.history.append(float(loss.detach()))
            if Xv is not None and ep >= self.warmup:
                with torch.no_grad():
                    vl = float(gaussian_nll(*self.net(Xv), tv))
                if vl < best - 1e-4:
                    best, since = vl, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    since += 1
                    if since > self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.stopped_epoch = ep
        return self

    @torch.no_grad()
    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] != len(self.mx):
            X = X.T
        Xs = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
        mu, v = self.net(Xs)
        mean = mu.numpy() * self.st + self.mt
        var_noise = v.numpy() * self.st ** 2
        return dict(mean=mean, var_mean=np.zeros_like(mean),
                    var_noise=var_noise, var_pred=var_noise, dof=None)


class DeepEnsemble:
    """
    M independently initialised mean-variance networks (Lakshminarayanan et
    al., 2017). Predictive = uniform mixture, moment-matched to a Gaussian:
        mu*   = mean_m mu_m
        v*    = mean_m v_m  +  var_m mu_m
                 aleatoric      epistemic (disagreement)
    """

    def __init__(self, M=5, **kw):
        self.M, self.kw = M, kw

    def fit(self, X, t):
        base = self.kw.pop("seed", 0)
        self.members = [HeteroscedasticNN(seed=base + 100 * m, **self.kw).fit(X, t)
                        for m in range(self.M)]
        return self

    def predict(self, X):
        preds = [m.predict(X) for m in self.members]
        mus = np.stack([p["mean"] for p in preds])
        vs = np.stack([p["var_noise"] for p in preds])
        mean = mus.mean(0)
        var_noise = vs.mean(0)
        var_mean = mus.var(0)
        return dict(mean=mean, var_mean=var_mean, var_noise=var_noise,
                    var_pred=var_noise + var_mean, dof=None, member_means=mus)
