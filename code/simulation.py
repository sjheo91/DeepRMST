"""
simulation.py - settings and runner of the simulation study
===========================================================
Every simulation reported in the paper is defined here as a *study*: a list of design cells
(scenario and data-generating variant) crossed with a list of nuisance models. ``run_all.py`` is the
command-line front end.

    import simulation as sim
    sim.list_studies()                       # what each study is and which tables/figures it feeds
    sim.run("main", B=500, n_jobs=36)        # run (resumable)
    s = sim.summary("main")                  # bias, empirical SE, RMSE, coverage, ... per cell x model x method
    sim.paired("main", "deeprmst", "cox")    # paired difference in absolute error on the same data sets

Storage
-------
Results are kept per nuisance model in ``results/raw/{model}.csv`` (one row = replication x estimator),
not per study. A (cell, model, seed) that several studies share - for example Scenario 6 at n = 2000,
which is part of the main study, the sample-size study, the noise study and the alignment sweep - is
therefore computed once. Replication b uses the seed b for data generation and model fitting, so all
models and all studies see the same data sets and can be compared pairwise.
Do not run two processes that write the same model file at the same time.
"""
from __future__ import annotations

import os
import time
import warnings
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import data_generator as dg
from utils import A_PS, DEFAULT, N_GRID, RESULTS_DIR, TARGET_CENSORING, TAU, pin_threads

__all__ = ["Cell", "MODELS", "STUDIES", "METHODS", "PAPER_METHODS", "list_studies", "cells_for",
           "run", "run_replication", "load", "summary", "paired", "export_csf", "import_csf"]

#: The 13 estimators stored for every replication (Table S1), in the two-layer order of rmst_estimator.
METHODS = ("naive", "ipcw", "bj", "dr", "gformula", "iptw", "iptw_ipcw", "iptw_bj", "iptw_aipcw",
           "aiptw_ipcw", "aiptw_bj", "aiptw_aipcw", "tmle")
#: Estimators of the main tables (G-formula = initial estimate, AIPTW = one-step, TMLE = final estimate).
PAPER_METHODS = ("gformula", "aiptw_aipcw", "tmle")
Z95 = 1.959963984540054
RAW_DIR = RESULTS_DIR / "raw"


# =============================================================================
# 1. Design cells
# =============================================================================
@dataclass(frozen=True)
class Cell:
    """One setting of the data-generating mechanism (Section 3.1 and Supplementary Section S3.8).

    scenario          1-9 (Table 1)
    n                 sample size
    p_noise           number of added noise covariates
    pi_strength       strength gamma_pi of the treatment mechanism (0.6 main, 1.0 stronger)
    kappa             alignment parameter (None = 1 = main design)
    event_model       "exponential" (main) | "lognormal_aft" | "weibull_shape"
    target_censoring  censoring proportion (0.30 main)
    target_prev       proportion treated (None = about 0.5, main)
    trunc             truncation of the estimated propensity scores and censoring probabilities (None = 0.05)
    """
    scenario: int
    n: int = 2000
    p_noise: int = 0
    pi_strength: float = A_PS
    kappa: float | None = None
    event_model: str = "exponential"
    target_censoring: float = TARGET_CENSORING
    target_prev: float | None = None
    trunc: float | None = None

    def __post_init__(self):
        if self.kappa is not None and float(self.kappa) == 1.0:       # kappa = 1 is the main design
            object.__setattr__(self, "kappa", None)

    @property
    def label(self) -> str:
        """Unique, readable identifier used as the key of the stored results, e.g. ``S6|kappa=0.5``."""
        parts = [f"S{self.scenario}"]
        if self.n != 2000:
            parts.append(f"n={self.n}")
        if self.p_noise:
            parts.append(f"noise={self.p_noise}")
        if self.kappa is not None:
            parts.append(f"kappa={self.kappa:g}")
        if self.event_model != "exponential":
            parts.append(self.event_model)
        if self.target_censoring != TARGET_CENSORING:
            parts.append(f"cens={self.target_censoring:g}")
        if self.target_prev is not None:
            parts.append(f"prev={self.target_prev:g}")
        if self.pi_strength != A_PS:
            parts.append(f"gamma_pi={self.pi_strength:g}")
        if self.trunc is not None:
            parts.append(f"trunc={self.trunc:g}")
        return "|".join(parts)

    def _variant(self) -> dict:
        return dict(pi_strength=self.pi_strength, kappa=self.kappa, event_model=self.event_model,
                    target_censoring=self.target_censoring, target_prev=self.target_prev)

    def generate(self, seed: int, return_truth: bool = False):
        return dg.generate(self.n, seed, scenario=self.scenario, p_noise=self.p_noise,
                           return_truth=return_truth, **self._variant())

    @property
    def truth(self) -> float:
        return _truth(self.scenario, **self._variant())

    def prepare(self) -> None:
        """Compute the calibrations (lambda_C, variant parameters, truth) once, in the parent process,
        so that the parallel workers read them from the cache instead of recomputing them."""
        _ = self.truth
        if self.scenario != 1 and dg.is_main_mechanism(self.kappa, self.event_model, self.target_prev):
            dg.calibrate_lambda_C(self.target_censoring, scenario=self.scenario, pi_strength=self.pi_strength)

    def row(self) -> dict:
        d = asdict(self)
        d["cell"] = self.label
        return d


@lru_cache(maxsize=None)
def _truth(scenario, **kw) -> float:
    return float(dg.true_value(scenario=scenario, **kw))


def _cells(scenarios=range(1, 10), **kw) -> list[Cell]:
    return [Cell(scenario=s, **kw) for s in scenarios]


# =============================================================================
# 2. Nuisance models
# =============================================================================
#: name -> (backend, deep_kwargs). "deeprmst" is the proposed specification (Supplementary Section S2.2);
#: the other deep_* models change one component of it (Sections 3.3 and 3.4, Supplementary Section S4).
MODELS: dict[str, tuple[str, dict | None]] = {
    "cox":                 ("cox", None),
    "rsf":                 ("rsf", None),
    "deeprmst":            ("deep", {}),
    # weight of the RMST loss (lambda_RMST = 0 trains the three branches independently)
    "deep_indep":          ("deep", dict(lambdas=dict(rmst=0.0))),
    "deep_lam0.5":         ("deep", dict(lambdas=dict(rmst=0.5))),
    "deep_lam1":           ("deep", dict(lambdas=dict(rmst=1.0))),
    "deep_lam4":           ("deep", dict(lambdas=dict(rmst=4.0))),
    # lambda_RMST = 1 plus the targeted regularization term, and the same with pi detached in H
    "deep_lam1_tr":        ("deep", dict(lambdas=dict(rmst=1.0, tr=1.0))),
    "deep_lam1_tr_detach": ("deep", dict(lambdas=dict(rmst=1.0, tr=1.0), tr_detach_pi=True)),
    # ablation of the training specification (Table S12)
    "deep_minibatch":      ("deep", dict(full_batch=False, batch_size=256)),
    "deep_squared":        ("deep", dict(loss="squared")),
    "deep_small":          ("deep", dict(hidden_dim=64, dropout=0.10, weight_decay=1e-4)),
    # one trunk shared by the three heads, with and without cross-fitting (Table S14)
    "deep_shared":         ("deep", dict(encoder="shared", lambdas=dict(rmst=1.0, tr=1.0))),
    "deep_shared_nocf":    ("deep", dict(encoder="shared", lambdas=dict(rmst=1.0, tr=1.0), K=None)),
}
MODEL_LABELS = {"cox": "Cox PH", "rsf": "RSF", "deeprmst": "DeepRMST", "deep_indep": "Independent networks",
                "deep_lam0.5": "lambda_RMST=0.5", "deep_lam1": "lambda_RMST=1", "deep_lam4": "lambda_RMST=4",
                "deep_lam1_tr": "lambda_RMST=1 + TR", "deep_lam1_tr_detach": "lambda_RMST=1 + TR, pi detached",
                "deep_minibatch": "Mini-batch training", "deep_squared": "Squared-error loss",
                "deep_small": "Smaller network", "deep_shared": "Shared trunk, cross-fitted",
                "deep_shared_nocf": "Shared trunk, no cross-fitting", "csf": "Causal survival forest"}


# =============================================================================
# 3. Studies of the paper
# =============================================================================
_MAIN3 = ("cox", "rsf", "deeprmst")

#: name -> (cell factory, models, description with the tables and figures it produces)
STUDIES: dict[str, tuple] = {
    "main": (lambda: _cells(),
             ("cox", "rsf", "deeprmst", "deep_indep"),
             "Scenarios 1-9, n = 2000. Table 2; Tables S1-S3, S6 (error decomposition), S13; Table S19 with 'csf'."),
    "sample_size": (lambda: [Cell(s, n=n) for n in (500, 1000, 2000, 4000, 8000) for s in (2, 5, 6)],
                    _MAIN3,
                    "Scenarios 2, 5, 6 with n = 500-8000. Figure 1; Tables S4 and S15 (computing time)."),
    "noise": (lambda: [Cell(6, p_noise=q) for q in (0, 10, 25, 50, 100)],
              _MAIN3,
              "Scenario 6 with 0-100 noise covariates. Figure 2; Table S5."),
    "alignment": (lambda: [Cell(s, kappa=k) for s in (5, 6) for k in (0.0, 0.25, 0.5, 0.75, 1.0)]
                          + [Cell(s, kappa=0.0, pi_strength=1.0) for s in (5, 6)],
                  _MAIN3,
                  "Alignment sweep kappa = 0-1 (and kappa = 0 with gamma_pi = 1) in Scenarios 5, 6. Figure 3; Table S7."),
    "rmst_weight": (lambda: _cells((4, 5, 6)),
                    ("deep_indep", "deep_lam0.5", "deep_lam1", "deeprmst", "deep_lam4",
                     "deep_lam1_tr", "deep_lam1_tr_detach"),
                    "lambda_RMST = 0, 0.5, 1, 2, 4 and lambda_RMST = 1 + TR in Scenarios 4-6. Table S8; Figure S1; S4.3."),
    "ablation": (lambda: [Cell(s, n=n) for n in (1000, 2000) for s in (2, 5, 6)],
                 ("deeprmst", "deep_lam1", "deep_lam1_tr", "deep_minibatch", "deep_squared", "deep_small"),
                 "Training-specification variants in Scenarios 2, 5, 6 at n = 1000, 2000. Table S12; Figure S2."),
    "shared_trunk": (lambda: _cells((4, 5, 6)),
                     ("deep_indep", "deep_lam1", "deeprmst", "deep_shared", "deep_shared_nocf"),
                     "Separate branches versus one shared trunk in Scenarios 4-6. Table S14; Figure S3."),
    "nonph": (lambda: [Cell(s, event_model=m) for s in (2, 6) for m in ("lognormal_aft", "weibull_shape")],
              _MAIN3,
              "Non-proportional hazards (log-normal AFT, Weibull with covariate-dependent shape), Scenarios 2, 6. Table S9."),
    "censoring": (lambda: [Cell(s, target_censoring=c) for s in (4, 5) for c in (0.30, 0.50, 0.60)],
                  ("cox", "deeprmst"),
                  "Censoring proportions 30%, 50%, 60% in Scenarios 4, 5. Table S10."),
    "rare_treatment": (lambda: [Cell(6, target_prev=0.10, trunc=0.01),
                                Cell(6, target_prev=0.10, pi_strength=1.0, trunc=0.01)],
                       ("cox", "rsf", "deeprmst", "deep_lam1_tr"),
                       "10% treated in Scenario 6 (gamma_pi = 0.6, 1.0), truncation [0.01, 0.99]. Table S11; S4.3."),
}


def list_studies() -> None:
    for k, (cf, models, desc) in STUDIES.items():
        print(f"  {k:<15s} {len(cf()):>2d} cells x {len(models)} models  {desc}")
    print(f"  {'csf':<15s} {9:>2d} cells x 1 model   Causal survival forest (R grf) on the main data sets. Table S19.")


def cells_for(study: str) -> list[Cell]:
    if study == "csf":
        return _cells()
    if study not in STUDIES:
        raise ValueError(f"unknown study {study!r}; choose from {sorted(STUDIES) + ['csf']}")
    return STUDIES[study][0]()


# =============================================================================
# 4. One replication
# =============================================================================
#: Diagnostics stored per replication (Supplementary Section S4.1).
DIAG_COLS = ("R_out", "R_cens", "corr_e1p", "corr_e0p", "l2_mu0", "l2_mu1", "l2_pi",
             "tmle_eps", "tmle_frac_out")
_ROW_COLS = (["cell", *Cell.__dataclass_fields__, "model", "backend", "seed", "truth", "method",
              "est", "se", "ci_lo", "ci_hi", "covered", *DIAG_COLS,
              "eps_train_mean", "eps_train_absmax", "epochs_mean", "cens_rate", "prev", "elapsed_s"])


def diagnostics(ei, truth: dict) -> dict:
    """Error decomposition of the AIPTW estimator, available only in a simulation (true mu_a, pi, T known).

    R_out          (1/n) sum[(pi_hat - pi)(mu1_hat - mu1) / pi_hat - (pi - pi_hat)(mu0_hat - mu0) / (1 - pi_hat)]
    R_cens         (1/n) sum[A / pi_hat (psi_hat - T^tau) - (1 - A) / (1 - pi_hat) (psi_hat - T^tau)]
    corr_e1p/e0p   correlation over the n observations between mu_a_hat - mu_a and pi_hat - pi
    l2_*           root mean squared errors of mu_0, mu_1 and pi
    tmle_eps       fluctuation parameter of the final targeting step
    tmle_frac_out  proportion of targeted conditional RMSTs outside [0, tau]
    """
    import rmst_estimator as est
    pi_hat, A = ei.propensity, ei.A
    e1, e0, ep = ei.mu1 - truth["mu1"], ei.mu0 - truth["mu0"], pi_hat - truth["pi"]
    rT = est.aipcw_pseudo(ei) - truth["Ttau"]
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    t = est.apply_tmle_targeting(ei)
    mt = np.r_[t.mu0, t.mu1]
    return dict(R_out=float(np.mean(ep * e1 / pi_hat) - np.mean(-ep * e0 / (1 - pi_hat))),
                R_cens=float(np.mean(A / pi_hat * rT) - np.mean((1 - A) / (1 - pi_hat) * rT)),
                corr_e1p=corr(e1, ep), corr_e0p=corr(e0, ep),
                l2_mu0=float(np.sqrt(np.mean(e0 ** 2))), l2_mu1=float(np.sqrt(np.mean(e1 ** 2))),
                l2_pi=float(np.sqrt(np.mean(ep ** 2))),
                tmle_eps=float(t.extra.get("epsilon", np.nan)),
                tmle_frac_out=float(np.mean((mt < 0) | (mt > ei.tau))))


def run_replication(cell: Cell, model: str, seed: int, *, truth: float = np.nan,
                    max_epochs: int | None = None, patience: int | None = None) -> list[dict]:
    """Generate the data set ``seed`` of ``cell``, fit ``model`` and return one row per estimator."""
    import rmst_estimator as est
    pin_threads(1)
    t0 = time.time()
    backend, dk = MODELS[model]
    dk = None if dk is None else dict(dk)
    if dk is not None:
        if max_epochs is not None:
            dk["max_epochs"] = max_epochs
        if patience is not None:
            dk["patience"] = patience
    config = DEFAULT if cell.trunc is None else DEFAULT.with_(ps_trunc=cell.trunc, g_trunc=cell.trunc)
    data, tr = cell.generate(seed, return_truth=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, ei = est.estimate_rmst(data, backend, tau=TAU, config=config, seed=seed,
                                    deep_kwargs=dk, return_est_input=True)
    base = dict.fromkeys(_ROW_COLS, np.nan)
    base.update(cell.row(), model=model, backend=backend, seed=int(seed), truth=float(truth),
                cens_rate=float((data["delta"] == 0).mean()), prev=float(data["A"].mean()))
    try:
        base.update(diagnostics(ei, tr))
    except Exception:                                  # a failed diagnostic must not lose the estimates
        pass
    eps = (ei.extra or {}).get("eps_train")
    if eps:
        base.update(eps_train_mean=float(np.mean(eps)), eps_train_absmax=float(np.max(np.abs(eps))),
                    epochs_mean=float(np.mean(ei.extra["epochs"])))
    base["elapsed_s"] = round(time.time() - t0, 2)
    rows = []
    for name in METHODS:
        r = res[name]
        e_ = float(r.estimate)
        se = float(r.se) if r.se is not None else np.nan
        lo, hi = (e_ - Z95 * se, e_ + Z95 * se) if np.isfinite(se) else (np.nan, np.nan)
        cov = float(lo <= truth <= hi) if np.isfinite(lo) else np.nan
        rows.append({**base, "method": name, "est": e_, "se": se, "ci_lo": lo, "ci_hi": hi, "covered": cov})
    return rows


# =============================================================================
# 5. Running a study
# =============================================================================
def _raw_path(model: str) -> Path:
    return RAW_DIR / f"{model}.csv"


def _done(model: str) -> set:
    p = _raw_path(model)
    if not p.exists():
        return set()
    d = pd.read_csv(p, usecols=["cell", "seed"])
    return set(zip(d["cell"], d["seed"].astype(int)))


def _progress(total: int, label: str):
    try:
        from tqdm.auto import tqdm
        bar = tqdm(total=total, desc=label, unit="rep")
        return bar.update
    except ImportError:
        t0, k = time.time(), [0]

        def update(m):
            k[0] += m; el = time.time() - t0
            print(f"  [{label}] {k[0]}/{total}  {el / 60:.1f} min, ~{el / k[0] * (total - k[0]) / 60:.1f} min left",
                  flush=True)
        return update


def run(study: str, *, B: int = 500, n_jobs: int = -1, models=None, seed0: int = 1,
        max_epochs: int | None = None, patience: int | None = None, chunk: int | None = None) -> pd.DataFrame:
    """Run a study (resumable): replications seed0..seed0+B-1 of every cell x model not yet stored.

    models         subset of the study's models (default: all of them)
    max_epochs, patience   override the DeepRMST training budget (only for quick checks)
    """
    from joblib import Parallel, delayed
    if study == "csf":
        raise ValueError("the causal survival forest runs in R: use run_all.py csf (export_csf, Rscript, import_csf)")
    cells = cells_for(study)
    models = list(models or STUDIES[study][1])
    for m in models:
        if m not in MODELS:
            raise ValueError(f"unknown model {m!r}; choose from {sorted(MODELS)}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{study}] preparing {len(cells)} cells", flush=True)
    for c in cells:
        c.prepare()
    workers = (os.cpu_count() or 1) if n_jobs in (-1, None) else int(n_jobs)
    chunk = chunk or max(1, 4 * workers)
    for m in models:
        done = _done(m)
        jobs = [(c, s) for c in cells for s in range(seed0, seed0 + B) if (c.label, s) not in done]
        if not jobs:
            print(f"[{study}/{m}] nothing to do", flush=True)
            continue
        print(f"[{study}/{m}] {len(jobs)} replications on {workers} workers", flush=True)
        bar = _progress(len(jobs), f"{study}/{m}")
        out = _raw_path(m)
        for i in range(0, len(jobs), chunk):
            packs = Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(run_replication)(c, m, s, truth=c.truth, max_epochs=max_epochs, patience=patience)
                for c, s in jobs[i:i + chunk])
            pd.DataFrame([r for p in packs for r in p], columns=list(_ROW_COLS)).to_csv(
                out, mode="a", header=not out.exists(), index=False)
            bar(len(packs))
    return load(study)


# =============================================================================
# 6. Results and summaries
# =============================================================================
def load(study: str | None = None, models=None) -> pd.DataFrame:
    """Raw results (one row = replication x estimator) of a study, or of everything stored if study=None."""
    if study is not None:
        labels = {c.label for c in cells_for(study)}
        models = list(models or (("csf",) if study == "csf" else STUDIES[study][1]))
    else:
        labels = None
        models = list(models or [p.stem for p in sorted(RAW_DIR.glob("*.csv"))])
    frames = [pd.read_csv(_raw_path(m)) for m in models if _raw_path(m).exists()]
    if not frames:
        return pd.DataFrame(columns=list(_ROW_COLS))
    d = pd.concat(frames, ignore_index=True)
    if labels is not None:
        d = d[d["cell"].isin(labels)]
    return d.drop_duplicates(["cell", "model", "seed", "method"], keep="last").reset_index(drop=True)


def _summ(g: pd.DataFrame) -> dict:
    v = g["est"].to_numpy(float); ok = np.isfinite(v); v = v[ok]; B = v.size
    truth = float(g["truth"].iloc[0])
    if B == 0:
        return dict(B=0, truth=truth)
    err = v - truth
    sd = float(v.std(ddof=1)) if B > 1 else np.nan
    r = dict(B=B, truth=truth, bias=float(err.mean()), mcse_bias=sd / np.sqrt(B) if B > 1 else np.nan,
             emp_se=sd, rmse=float(np.sqrt(np.mean(err ** 2))),
             median_err=float(np.median(err)), err_p5=float(np.percentile(err, 5)),
             err_p95=float(np.percentile(err, 95)), max_abs_err=float(np.abs(err).max()),
             n_out_of_range=int(np.sum(np.abs(v) > TAU)))
    se = g["se"].to_numpy(float)[ok]
    if np.isfinite(se).any():
        r["mean_se"] = float(np.nanmean(se))
        r["se_ratio"] = r["mean_se"] / sd if sd and sd > 0 else np.nan
        r["cover95"] = float(np.nanmean(g["covered"].to_numpy(float)[ok]))
        r["mcse_cover"] = float(np.sqrt(r["cover95"] * (1 - r["cover95"]) / B))
        r["cover_be"] = float(np.mean(np.abs(v - v.mean()) <= Z95 * se))    # bias-eliminated coverage
    for c in (*DIAG_COLS, "eps_train_mean", "eps_train_absmax", "epochs_mean", "cens_rate", "prev", "elapsed_s"):
        if c in g:
            x = g[c].to_numpy(float)[ok]
            r[c] = float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
    if "tmle_frac_out" in g:
        x = g["tmle_frac_out"].to_numpy(float)[ok]
        r["tmle_frac_out_max"] = float(np.nanmax(x)) if np.isfinite(x).any() else np.nan
    return r


def summary(study_or_df, methods=PAPER_METHODS, save: bool = True) -> pd.DataFrame:
    """Performance per cell x model x estimator (Section 3.5 of the paper).

    bias, mcse_bias (Monte Carlo SE of the bias), emp_se (empirical SE), rmse, se_ratio (mean model-based SE /
    empirical SE), cover95 and mcse_cover, cover_be (bias-eliminated coverage: intervals containing the mean of
    the estimates), error quantiles, n_out_of_range (|estimate| > tau), and the means of the diagnostics
    (R_out, R_cens, correlations of the errors, ...), the censoring proportion and the computing time.
    With a study name and save=True the table is written to results/{study}_summary.csv.
    """
    d = load(study_or_df) if isinstance(study_or_df, str) else study_or_df
    if d.empty:
        return pd.DataFrame()
    d = d[d["method"].isin(methods)]
    order_c = {c.label: i for i, c in enumerate(cells_for(study_or_df))} if isinstance(study_or_df, str) else {}
    rows = []
    for (cell, model, method), g in d.groupby(["cell", "model", "method"], sort=False):
        first = g.iloc[0]
        rows.append(dict(cell=cell, scenario=int(first["scenario"]), n=int(first["n"]), model=model,
                         model_label=MODEL_LABELS.get(model, model), method=method, **_summ(g)))
    out = pd.DataFrame(rows)
    out["_c"] = out["cell"].map(order_c).fillna(len(order_c))
    out["_m"] = out["model"].map({m: i for i, m in enumerate(MODELS)}).fillna(len(MODELS))
    out["_e"] = out["method"].map({m: i for i, m in enumerate(METHODS)})
    out = out.sort_values(["_c", "_m", "_e"]).drop(columns=["_c", "_m", "_e"]).reset_index(drop=True)
    if save and isinstance(study_or_df, str):
        out.to_csv(RESULTS_DIR / f"{study_or_df}_summary.csv", index=False)
    return out


def paired(study_or_df, a: str = "deeprmst", b: str = "cox", method: str = "tmle") -> pd.DataFrame:
    """Paired comparison on the same data sets: mean of |est_a - truth| - |est_b - truth| with its MCSE and
    the proportion of replications in which model a is closer to the truth (Table S2)."""
    d = load(study_or_df) if isinstance(study_or_df, str) else study_or_df
    d = d[(d["method"] == method) & d["model"].isin([a, b])]
    rows = []
    for cell, g in d.groupby("cell", sort=False):
        w = g.pivot_table(index="seed", columns="model", values="est").dropna()
        if a not in w or b not in w or len(w) < 2:
            continue
        tr = float(g["truth"].iloc[0])
        diff = (w[a] - tr).abs() - (w[b] - tr).abs()
        rows.append(dict(cell=cell, a=a, b=b, B=len(diff), diff=float(diff.mean()),
                         mcse=float(diff.std(ddof=1) / np.sqrt(len(diff))), a_closer=float((diff < 0).mean())))
    return pd.DataFrame(rows)


# =============================================================================
# 7. Causal survival forest (R package grf) - Table S19
# =============================================================================
def export_csf(B: int = 500, seed0: int = 1, out_dir=None) -> Path:
    """Write the data sets of the main scenarios for csf_grf.R: one gzipped CSV per cell with a seed column."""
    out_dir = Path(out_dir or RESULTS_DIR / "csf_in"); out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, c in enumerate(cells_for("csf")):
        f = out_dir / f"cell_{i:02d}.csv.gz"
        if not f.exists():
            frames = []
            for s in range(seed0, seed0 + B):
                d = c.generate(s)
                xv = [k for k in d.columns if k.startswith("X") and k[1:].isdigit()]
                frames.append(d[xv + ["A", "time", "delta"]].assign(seed=s))
            pd.concat(frames).to_csv(f, index=False, compression="gzip")
        meta.append(dict(c.row(), file=f.name, truth=c.truth))
        print(f"  {f.name}  {c.label}", flush=True)
    pd.DataFrame(meta).to_csv(out_dir / "cells.csv", index=False)
    return out_dir


def import_csf(results_csv=None, in_dir=None) -> pd.DataFrame:
    """Read the output of csf_grf.R and store it as model 'csf', method 'csf' in results/raw/csf.csv."""
    in_dir = Path(in_dir or RESULTS_DIR / "csf_in")
    results_csv = Path(results_csv or RESULTS_DIR / "csf_out.csv")
    meta = pd.read_csv(in_dir / "cells.csv")
    r = pd.read_csv(results_csv).merge(meta, on="file", how="left")
    r["model"], r["backend"], r["method"] = "csf", "grf", "csf"
    r["ci_lo"], r["ci_hi"] = r["est"] - Z95 * r["se"], r["est"] + Z95 * r["se"]
    r["covered"] = ((r["ci_lo"] <= r["truth"]) & (r["truth"] <= r["ci_hi"])).astype(float)
    r.loc[~np.isfinite(r["est"]), "covered"] = np.nan
    out = r.reindex(columns=list(_ROW_COLS))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(_raw_path("csf"), index=False)
    return out
