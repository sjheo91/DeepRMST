# DeepRMST

Simulation code for the paper

> Heo S-J, Jung I. **DeepRMST: deep nuisance learning for doubly robust causal inference on restricted mean survival time.**

DeepRMST estimates the nuisance functions of doubly robust estimators of the difference in restricted mean survival time (RMST), namely the event-time survival function, the censoring survival function and the propensity score, with one three-branch neural network. The branches are trained jointly with a loss on a censoring-adjusted pseudo-outcome of the RMST, and the network is combined with cross-fitting and targeted minimum loss-based estimation (TMLE). This repository reproduces every simulation of the paper and its Supplementary Material. The application to MIMIC-IV is not included because the data cannot be shared.

## Layout

```
code/
  utils.py            constants (lambda_0, beta, tau = 25), EstimatorConfig (3-fold cross-fitting, truncation 0.05)
  data_generator.py   data-generating mechanisms: Scenarios 1-9 and the variants of Supplementary Section S3.8
  rmst_estimator.py   nuisance models (Cox PH, RSF, DeepRMST) and the RMST estimators (G-formula, AIPTW, TMLE, ...)
  simulation.py       settings of every reported simulation (studies, models), runner and summaries
  run_all.py          command-line front end
  csf_grf.R           causal survival forest (R package grf), Supplementary Section S6
```

## Installation

Python 3.11 or later. The simulations run on CPUs; no GPU is needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The causal survival forest additionally needs R with `install.packages(c("grf", "data.table", "R.utils"))`.

## Usage

```bash
cd code
python run_all.py --list                      # studies, their settings and the tables/figures they produce
python run_all.py design                      # Table 1 with truth, confounding bias, censoring, propensity range
python run_all.py main --B 500 --n-jobs 36    # one study (resumable: rerun the same command after an interruption)
python run_all.py all --B 500 --n-jobs 36     # every study
python run_all.py csf --B 500 --n-jobs 36     # causal survival forest (Rscript)
python run_all.py main --summary              # write results/main_summary.csv
python run_all.py main --quick                # smoke test: 2 replications, 5 training epochs, results_quick/
```

From Python:

```python
import simulation as sim
sim.run("alignment", B=500, n_jobs=36)
s = sim.summary("alignment")                  # bias, empirical SE, RMSE, model SE/empirical SE, coverage, ...
sim.paired("main", "deeprmst", "cox")         # paired difference in absolute error (Table S2)
```

Results are stored per nuisance model in `results/raw/{model}.csv`, one row per replication and estimator, with the true value, the estimate, its standard error, the confidence interval and the error-decomposition diagnostics. Settings shared by several studies (for example Scenario 6 at n = 2000) are therefore computed once. Replication b uses seed b for data generation and model fitting, so all models see the same data sets and can be compared pairwise. The calibrated censoring rates and variant parameters are cached in `results/calibration.json`. Set `RMST_RESULTS` to write elsewhere.

With 36 worker processes on a 24-core Intel Xeon Gold 5220R server, one replication at n = 2000 took about 1.5 s with Cox PH, 19 s with DeepRMST and 115 s with RSF (Table S15).

## Studies and the paper

| Study | Settings | Models | Paper |
|---|---|---|---|
| `main` | Scenarios 1-9, n = 2000 | Cox PH, RSF, DeepRMST, independent networks | Table 2; Tables S1-S3, S6, S13 |
| `sample_size` | Scenarios 2, 5, 6; n = 500, 1000, 2000, 4000, 8000 | Cox PH, RSF, DeepRMST | Figure 1; Tables S4, S15 |
| `noise` | Scenario 6 with 0, 10, 25, 50, 100 noise covariates | Cox PH, RSF, DeepRMST | Figure 2; Table S5 |
| `alignment` | Scenarios 5, 6; kappa = 0, 0.25, 0.5, 0.75, 1; kappa = 0 with gamma_pi = 1 | Cox PH, RSF, DeepRMST | Figure 3; Table S7 |
| `rmst_weight` | Scenarios 4-6 | lambda_RMST = 0, 0.5, 1, 2, 4; lambda_RMST = 1 + TR (also with pi detached) | Table S8; Figure S1 |
| `ablation` | Scenarios 2, 5, 6; n = 1000, 2000 | DeepRMST and five training variants | Table S12; Figure S2 |
| `shared_trunk` | Scenarios 4-6 | separate branches (lambda_RMST = 0, 1, 2), shared trunk with and without cross-fitting | Table S14; Figure S3 |
| `nonph` | Scenarios 2, 6; log-normal AFT, Weibull with covariate-dependent shape | Cox PH, RSF, DeepRMST | Table S9 |
| `censoring` | Scenarios 4, 5; 30%, 50%, 60% censoring | Cox PH, DeepRMST | Table S10 |
| `rare_treatment` | Scenario 6, 10% treated, gamma_pi = 0.6 and 1.0, truncation 0.01 | Cox PH, RSF, DeepRMST, lambda_RMST = 1 + TR | Table S11 |
| `csf` | Scenarios 1-9, n = 2000 | causal survival forest (R grf) | Table S19 |

All studies use 500 replications. The error decomposition (R_out, R_cens and the correlation between the errors of the outcome and propensity-score models, Table S6) is computed in every replication.

## Scenarios

| Scenario | Event time | Censoring | Treatment | Note |
|---|---|---|---|---|
| 1 | linear | none | randomized | validation |
| 2 | linear | linear | linear | |
| 3 | linear | nonlinear | linear | |
| 4 | nonlinear | linear | nonlinear | aligned confounding |
| 5 | nonlinear | nonlinear | nonlinear | aligned confounding |
| 6 | nonlinear | nonlinear | nonlinear | aligned confounding, terms on a rotation of Z |
| 7 | nonlinear | linear | linear | |
| 8 | linear | linear | nonlinear | |
| 9 | nonlinear | nonlinear | linear | |

## DeepRMST specification

`rmst_estimator.DEEP_DEFAULTS` and `DEEP_LAMBDAS` hold the specification of Supplementary Section S2.2: three branches (event, censoring, treatment) with three hidden layers of 128 units, layer normalization, ELU and dropout 0.05; loss weights 1 for the event, censoring and treatment likelihoods and lambda_RMST = 2 for the Huber loss on the AIPCW pseudo-outcome; AdamW (learning rate 1e-3, weight decay 1e-5) with full-batch updates, gradient clipping at 5, learning-rate halving after 10 and early stopping after 30 epochs without improvement on a random 20% validation split (at most 500 epochs); 3-fold cross-fitting. The variants used in the paper are listed in `simulation.MODELS`.

```python
import data_generator as dg, rmst_estimator as est
data = dg.generate(2000, seed=1, scenario=5)
res = est.estimate_rmst(data, backend="deep", seed=1)     # backend = "cox" | "rsf" | "deep"
print(res["tmle"].estimate, res["tmle"].ci())
```

## License

MIT (see `LICENSE`).
