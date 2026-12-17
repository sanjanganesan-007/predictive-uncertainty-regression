# Regression with Predictive Uncertainty

Regressors that output both a prediction and a full predictive distribution, and a careful check of **where those distributions can be trusted and where they cannot**.

We compare least squares, Bayesian linear regression, a mean–variance neural network and a deep ensemble. Every metric (MSE, NLL, interval coverage and width) is reported **separately per input region**, because aggregate numbers hide exactly the failures that matter: sparse data, unobserved gaps, extrapolation and covariate shift.

Group project for *Foundations of Data Science* (Project 2, November 2026). The full write-up is in [`report/report.pdf`](report/report.pdf) and the slides are in [`slides/`](slides/).

![Predictive bands of every model across the four input regions](figures/fig_predictive_bands.png)

## Contents
- [Models](#models)
- [Experimental design](#experimental-design)
- [Key results](#key-results)
- [What each predictive distribution represents](#what-each-predictive-distribution-represents)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Team](#team)
- [References](#references)

## Models

| Model | Mean | Predictive variance |
|---|---|---|
| **OLS (plug-in)** | Least squares on 9 RBF features | Constant unbiased estimate $\hat\sigma^2 = \lVert t-\Phi\hat w\rVert^2/(N-p)$ |
| **OLS (full, t)** | Same | Student-t$_{N-p}$ predictive that adds parameter uncertainty through the leverage $\phi^\top(\Phi^\top\Phi)^{-1}\phi$ |
| **BLR** | Posterior mean, same features | $\beta^{-1} + \phi^\top S_N \phi$, with $\alpha,\beta$ set by evidence maximisation (MacKay 1992) |
| **Het-NN** | Mean–variance MLP trained on Gaussian NLL | Input-dependent $v_\theta(x) = \mathrm{softplus}(s_\theta(x)) + v_{\min}$, with MSE warm-up and early stopping |
| **Deep Ensemble (M=5)** | Average of 5 Het-NNs | Mixture variance: mean aleatoric plus member disagreement (Lakshminarayanan et al. 2017) |

All models are implemented from scratch in NumPy (linear models) and PyTorch (networks).

## Experimental design

**Synthetic process** with a known mean and heteroscedastic noise:

$$t = f(x) + \sigma(x)\,\varepsilon,\qquad f(x) = \sin(1.5x) + 0.3x,\qquad \sigma(x) = 0.1 + 0.1|x|,\qquad \varepsilon\sim\mathcal N(0,1)$$

| Region | Inputs | Training points |
|---|---|---|
| dense | $[-4,-1.5]\cup[2,4]$ | 300 |
| sparse | $[-1.5, 0.5]$ | 12 |
| gap | $(0.5, 2)$ | none (unobserved interval) |
| extrap | $(4, 6]$ | none (outside the training hull) |

![Training data and the four input regions](figures/fig_data_regions.png)

Results are averaged over 5 seeds, with 2,000 test points per region.

**Real data:** the sklearn diabetes dataset (Efron et al. 2004, 442 patients, 10 features). The *in-dist* test set is random held-out patients. The *shift* test set is every patient with BMI above the 80th percentile, none of whom are seen in training. Results are averaged over 5 splits.

**Failure analysis:** two constructed cases where a model reports narrow but wrong intervals, and a Monte-Carlo decomposition of the error into noise, approximation bias, estimation bias and limited-data variance (R = 20 training sets).

## Key results

### 1. Every model is fine where data are dense; the differences appear elsewhere

95% interval coverage on the synthetic process (mean over 5 seeds, nominal 0.95):

| Region | OLS plug-in | OLS full (t) | BLR | Het-NN | Deep Ens. |
|---|---|---|---|---|---|
| dense | 0.94 | 0.95 | 0.94 | 0.93 | 0.93 |
| sparse | 1.00 | 1.00 | 1.00 | **0.78** | **0.81** |
| gap | 0.96 | 1.00 | 1.00 | **0.75** | **0.81** |
| extrap | **0.44** | 0.89 | 0.93 | 0.82 | 0.87 |

- In the dense region all models reach MSE ≈ 0.16 and near-nominal coverage.
- The neural networks are **overconfident with little or no data**: in the sparse region the Het-NN's 95% intervals are 0.52 wide on average, narrower than the true noise band alone (≈ 0.64).
- **Plug-in least squares collapses in extrapolation** (coverage 0.44, NLL 19.9) because its constant width ignores parameter uncertainty. The Student-t version recovers coverage but with intervals ~3× wider than BLR's.
- **BLR gives the best calibration/sharpness trade-off** in the gap and in extrapolation (extrap MSE 0.52, coverage 0.93, NLL 1.12).

![Per-region MSE, NLL and coverage](figures/fig_region_metrics.png)
![Calibration curves per region](figures/fig_calibration_curves.png)

### 2. Covariate shift on real data

On diabetes patients with high BMI (never seen in training):

| Model | MSE (in-dist → shift) | 95% coverage (in-dist → shift) |
|---|---|---|
| OLS (full, t) | 0.66 → 0.79 | 0.95 → 0.93 |
| BLR | 0.67 → 0.80 | 0.94 → 0.93 |
| Deep Ens. (M=5) | 0.93 → 1.82 | 0.92 → 0.88 |
| Het-NN | 1.00 → 2.14 | 0.88 → **0.73** |
| Het-NN, no early stopping | 1.26 → 2.31 | 0.46 → **0.17** |

The simple linear models stay calibrated under shift. Without early stopping the mean–variance network drives its variance towards zero on the training points, and its NLL explodes (> 10⁵).

![Real-data metrics](figures/fig_real_metrics.png)

### 3. Narrow but wrong intervals

- **Case A, wrong function class with plenty of data.** A linear BLR fitted to 2,000 points from the non-linear $f$ produces a 95% band for the latent mean that is only 0.088 wide on average, yet contains the true $f(x)$ at just **4.6%** of inputs. The posterior concentrates around the best *linear* approximation, not the truth. The model absorbs the bias into an inflated noise estimate (0.32 against a true average of 0.15) instead.
- **Case B, flexible model with little data.** A single Het-NN reports intervals narrower than the true noise in the sparse region and the gap, because it has no term for its own estimation error.

![Narrow but wrong intervals](figures/fig_narrow_but_wrong.png)

### 4. Separating noise, limited data and bias

$$\mathbb E\big[(t^\ast-\mu_{\mathcal D}(x))^2\big] = \underbrace{\sigma^2(x)}_{\text{noise}} + \underbrace{(f^\star(x)-f(x))^2}_{\text{approx. bias}} + \underbrace{(\mathbb E_{\mathcal D}\mu_{\mathcal D}(x)-f^\star(x))^2}_{\text{est. bias}} + \underbrace{\mathrm{Var}_{\mathcal D}\,\mu_{\mathcal D}(x)}_{\text{limited data}}$$

- BLR's epistemic term has the right *shape* (largest in the gap and in extrapolation) but is conservative in the sparse region and the gap.
- The deep ensemble's disagreement **underestimates the true sampling variance by one to two orders of magnitude** in the sparse region (0.0003 against 0.011). Five members trained on the same data agree far more than models trained on different datasets would.
- For the linear BLR the approximation bias (0.14 to 3.2) dominates every other term, while the reported epistemic variance is only ~10⁻³.

![Monte-Carlo decomposition against reported variances](figures/fig_decomposition.png)

## What each predictive distribution represents

| Model | Observation noise | Limited data | Function-class bias |
|---|---|---|---|
| OLS plug-in | yes, constant | **no** | no (absorbed into $\hat\sigma^2$) |
| OLS full (t) | yes, constant | yes, through leverage | no |
| BLR | yes, constant | yes, conditional on the basis | no |
| Het-NN | yes, input-dependent | **no** | no |
| Deep ensemble | yes, input-dependent | partly, usually underestimated | no |

**Every interval implemented here is conditional on the model class being correct.** Bias can only be detected from outside the model: by comparing model classes, checking residuals, or measuring held-out coverage per region, as done here.

## Reproducing the results

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python run_all.py      # about 10 minutes on 2 CPU cores
```

`run_all.py` runs the three experiments in turn and overwrites `results/` and `figures/`. They can also be run separately:

```bash
python run_synthetic.py --seeds 5      # synthetic process, Tasks 1-4
python run_real.py --splits 5          # diabetes covariate shift
python run_failure_case.py --R 20      # narrow-but-wrong cases and decomposition
```

The scripts can be launched from any folder; outputs always go to `results/` and `figures/` in the repository root. No data download is needed, because the diabetes dataset ships with scikit-learn.

To rebuild the report (needs a LaTeX installation):

```bash
cd report && latexmk -pdf report.tex
```

## Repository layout

```
├── run_all.py              # reproduces every table and figure
├── run_synthetic.py        # synthetic experiment over seeds, per-region tables and figures
├── run_real.py             # diabetes in-distribution vs covariate-shift experiment
├── run_failure_case.py     # narrow-but-wrong cases and Monte-Carlo decomposition
├── src/
│   ├── data.py             # synthetic process, regions, diabetes split
│   ├── linear_models.py    # feature maps, OLS (plug-in and Student-t), Bayesian linear regression
│   ├── nn_model.py         # mean-variance MLP and deep ensemble (PyTorch)
│   ├── metrics.py          # MSE, NLL, coverage, width, calibration curves
│   ├── models_factory.py   # shared model configurations
│   └── plotting.py         # shared figure style
├── results/                # CSV and LaTeX tables produced by the scripts
├── figures/                # figures produced by the scripts
├── report/                 # report.tex and the compiled report.pdf
└── slides/                 # presentation
```

## Team

| Member | Contribution |
|---|---|
| Shriya Soni | Synthetic data generator, design of the dense/sparse/gap/extrapolation regions, multi-seed experiment driver, figures |
| Priyanshu Gupta | Feature maps; least squares with estimated noise variance; plug-in and Student-t predictives |
| Sajal Mutneja | Bayesian linear regression with evidence maximisation; latent vs observation predictive |
| Vansh Madhwani | Mean–variance neural network (NLL, softplus variance floor, warm-up, early stopping) and deep ensemble |
| Apurva Verma | Metrics and per-region evaluation; diabetes covariate-shift experiment and early-stopping ablation |
| Sanjan Ganesan | Narrow-but-inaccurate failure cases; Monte-Carlo noise/bias/variance decomposition; reported vs true uncertainty |

## References

- C. M. Bishop (2006). *Pattern Recognition and Machine Learning*, Ch. 3. Springer.
- D. J. C. MacKay (1992). Bayesian interpolation. *Neural Computation* 4(3).
- D. A. Nix and A. S. Weigend (1994). Estimating the mean and variance of the target probability distribution. *IEEE ICNN*.
- B. Lakshminarayanan, A. Pritzel and C. Blundell (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
- Y. Ovadia et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS*.
- E. Hüllermeier and W. Waegeman (2021). Aleatoric and epistemic uncertainty in machine learning. *Machine Learning* 110.
- S. Geman, E. Bienenstock and R. Doursat (1992). Neural networks and the bias/variance dilemma. *Neural Computation* 4(1).

The full bibliography is in the report.

## License

Code is released under the [MIT License](LICENSE).
