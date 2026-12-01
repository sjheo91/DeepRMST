"""
utils.py - shared constants, configuration, and numerical utilities
===================================================================
Code shared by all other modules (data_generator / rmst_estimator / simulation / run_all).

Contents
--------
  1. Constants       : LAMBDA_0, LOG_HR, TAU, TARGET_CENSORING (30%), A_T/A_C/A_PS
  2. EstimatorConfig : estimator switches (PS model, cross-fitting, truncation)
  3. RMSTResult      : result container (estimate / se / ci())
  4. Numerical tools : area under a curve (rmst_area / tail_area), conditional expectation Q_S,
                       row-wise interpolation
  5. Run utilities   : seeding, single-thread pinning (for parallel workers), covariate detection
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np

# =============================================================================
# 1. Simulation constants
# =============================================================================
# -----------------------------------------------------------------------------
# Paths - relative to the location of this file, NOT the current working directory,
# so results always land in the same place wherever the code is run from.
#   DeepRMST/                 <- PROJECT_ROOT
#     code/*.py               <- these files
#     results/                <- RESULTS_DIR
# If the .py files sit flat in the project root instead of code/, that folder is the root.
# The environment variable RMST_RESULTS overrides the results folder.
# -----------------------------------------------------------------------------
#: Code version.
BUILD = "2026-12-01"

_CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _CODE_DIR.parent if _CODE_DIR.name == "code" else _CODE_DIR
RESULTS_DIR = Path(os.environ.get("RMST_RESULTS", PROJECT_ROOT / "results"))




LAMBDA_0 = 0.05        #: baseline event hazard
LOG_HR = -0.4          #: treatment log hazard ratio (negative -> beneficial -> Delta > 0)
TAU = 25.0             #: RMST truncation time tau
N_GRID = 100           #: number of integration grid points on [0, tau]

#: Default target censoring rate. data_generator calibrates lambda_C per scenario, p and
#: censoring type so that this rate is attained.
TARGET_CENSORING = 0.30

A_T = 1.3    #: coefficient of the shared nonlinear signal f(X) in the outcome model eta_T
A_C = 0.9    #: coefficient of f(X) in the censoring model eta_C
A_PS = 0.6   #: coefficient of f(X) in the propensity eta_pi (alignment strength; 0.6 -> overlap ~ [0.15, 0.80])


# =============================================================================
# 2. Estimator configuration
# =============================================================================
PropensityModel = Literal["auto", "logistic", "forest", "oracle"]


@dataclass(frozen=True)
class EstimatorConfig:
    """Switches that determine estimator behavior.

    Attributes
    ----------
    propensity_model : "auto" follows the backend (cox -> logistic, rsf -> forest, deep -> the network
        itself). It can be fixed to "logistic" / "forest", or set to "oracle" (inject the true pi)
        for diagnostics.
    crossfit_folds : number of cross-fitting folds for Cox/RSF/DeepRMST nuisance models. None fits on the
        full sample. Nonparametric learners need cross-fitting for DR theory. **Default 3** -
        K sets the number of fits directly, so it dominates run time.
        S8, n=1000, RSF, measured (aiptw_aipcw, 6 seeds)::

            K=5   bias -0.132   sd 0.545   27.8 s/rep
            K=3   bias -0.107   sd 0.419   10.9 s/rep   <- default
            K=2   bias -0.277   sd 0.779    4.9 s/rep

        Going from 5 to 3 is **2.6x** faster with no loss in bias or variance. With 2, the training
        sample is halved and the variance grows.
    g_trunc / ps_trunc : lower truncation of the censoring survival G and the propensity pi, to
        prevent exploding IPCW/IPTW weights. The truncation itself can induce bias, so sensitivity
        is examined in the ``trunc`` study.
    surv_floor : numerical lower bound for survival estimates (avoids division by zero).
    """
    propensity_model: PropensityModel = "auto"
    crossfit_folds: int | None = 3
    g_trunc: float = 0.05
    ps_trunc: float = 0.05
    surv_floor: float = 1e-3

    def __post_init__(self):
        if self.crossfit_folds is not None and self.crossfit_folds < 2:
            raise ValueError("crossfit_folds must be None or an integer >= 2")
        for name in ("g_trunc", "ps_trunc", "surv_floor"):
            v = getattr(self, name)
            if not 0.0 < v < 0.5:
                raise ValueError(f"{name} must lie in (0, 0.5): {v}")

    def with_(self, **overrides) -> "EstimatorConfig":
        """New config with only some fields changed. Example: ``DEFAULT.with_(g_trunc=0.01)``"""
        return replace(self, **overrides)

    def resolved_propensity_model(self, backend: str) -> str:
        """Return the propensity learner that will actually be used for a backend name."""
        if self.propensity_model != "auto":
            return self.propensity_model
        return {"coxph": "logistic", "cox": "logistic", "rsf": "forest"}.get(backend, "logistic")


#: Default configuration of all estimation functions.
DEFAULT = EstimatorConfig()


# =============================================================================
# 3. Result container
# =============================================================================
@dataclass(frozen=True)
class RMSTResult:
    """Result of an RMST-difference estimate.

    Attributes
    ----------
    estimate : point estimate Delta-hat
    se : influence-function-based standard error (only when defined for the estimator; otherwise None)
    influence : per-subject influence-function contributions (only when available)
    extra : alternative readouts such as trim / winsor
    """
    estimate: float
    se: float | None = None
    influence: np.ndarray | None = field(default=None, repr=False)
    extra: dict = field(default_factory=dict, repr=False)

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        """Normal-approximation confidence interval (lo, hi)."""
        if self.se is None:
            raise ValueError("this estimator does not provide a standard error")
        from scipy.stats import norm
        z = norm.ppf(0.5 + level / 2.0)
        return float(self.estimate - z * self.se), float(self.estimate + z * self.se)


# =============================================================================
# 4. Numerical utilities (vectorized)
# =============================================================================
def rmst_area(time_grid: np.ndarray, S: np.ndarray) -> np.ndarray:
    """**Total** area under the survival curve = individual RMST.

        out[i] = integral_0^tau S_i(u) du

    Applies the trapezoid rule over the whole grid to each row of S[n, m] and returns [n].
    This is exactly mu_a(X) = E[min(T_a, tau) | X].

    Equal to column 0 of :func:`tail_area`, but kept separate so that m columns are not built
    when only one value is needed (mu_0 and mu_1 are computed in every replication - a hot path).
    """
    if S.shape[1] < 2:
        return np.zeros(S.shape[0])
    return np.sum((S[:, :-1] + S[:, 1:]) / 2.0 * np.diff(time_grid), axis=1)


def tail_area(time_grid: np.ndarray, S: np.ndarray) -> np.ndarray:
    """**Tail** area under the survival curve - from each grid point to tau.

        out[i, j] = integral_{grid[j]}^{tau} S_i(u) du      (last column is 0)

    Same integral as :func:`rmst_area` with a different starting point
    (``out[:, 0] == rmst_area(...)``). Needed for Q_S, so all starting points are built at once.
    """
    n, m = S.shape
    out = np.zeros((n, m))
    if m < 2:
        return out
    cells = (S[:, :-1] + S[:, 1:]) / 2.0 * np.diff(time_grid)
    out[:, :-1] = np.cumsum(cells[:, ::-1], axis=1)[:, ::-1]
    return out


def floor_survival(S: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Keep survival probability estimates away from 0 for numerical stability."""
    return np.maximum(S, floor)


def interp_rows(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Row-wise linear interpolation. x[n], xp[m] (common, increasing), fp[n, m]. Clamped to the end values outside the range."""
    m = xp.size
    idx = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, m - 2)
    x0, x1 = xp[idx], xp[idx + 1]
    f0 = np.take_along_axis(fp, idx[:, None], axis=1).ravel()
    f1 = np.take_along_axis(fp, (idx + 1)[:, None], axis=1).ravel()
    frac = (x - x0) / np.maximum(x1 - x0, 1e-12)
    out = f0 + frac * (f1 - f0)
    return np.where(x <= xp[0], fp[:, 0], np.where(x >= xp[-1], fp[:, -1], out))


def q_s(time_tau: np.ndarray, time_grid: np.ndarray, S: np.ndarray,
        floor: float = 1e-3) -> np.ndarray:
    """Conditional expectation Q_S - an **imputation value for missing outcomes, not an RMST estimator**.

        Q_S(t_i) = E[min(T, tau) | T > t_i, X_i] = t_i + (integral_{t_i}^{tau} S du) / S(t_i)

    "Expected min(T, tau) of a person still alive at t_i". It is the key quantity for imputing the
    outcome of censored subjects, and the Buckley-James pseudo-outcome is exactly this:
    ``Y_BJ = delta*T_tau + (1-delta)*Q_S(T_tau)``.

    The tail area from :func:`tail_area` is divided by S(t_i) to condition. The partial cell
    between t_i and the next grid point is added exactly.
    """
    m = time_grid.size
    if m < 2:
        return np.asarray(time_tau, float).copy()
    suffix = tail_area(time_grid, S)
    idx = np.clip(np.searchsorted(time_grid, time_tau, side="right") - 1, 0, m - 2)
    g0, g1 = time_grid[idx], time_grid[idx + 1]
    s0 = np.take_along_axis(S, idx[:, None], axis=1).ravel()
    s1 = np.take_along_axis(S, (idx + 1)[:, None], axis=1).ravel()
    frac = (time_tau - g0) / np.maximum(g1 - g0, 1e-12)
    s_at_t = np.maximum(s0 + frac * (s1 - s0), floor)
    partial = (s_at_t + s1) / 2.0 * (g1 - time_tau)
    rest = np.take_along_axis(suffix, (idx + 1)[:, None], axis=1).ravel()
    return time_tau + (partial + rest) / s_at_t


def q_s_grid(time_grid: np.ndarray, S: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Q_S at every grid point:  out[i, j] = E[min(T,tau) | T > grid[j], X_i].

    Full-grid version of :func:`q_s` (no interpolation needed, two lines). It exists because the
    AIPCW augmentation term ``integral Q_S(u)/G(u) dLambda_C(u)`` requires Q_S at every u.
    """
    return time_grid[None, :] + tail_area(time_grid, S) / np.maximum(S, floor)


# =============================================================================
# 5. Run utilities
# =============================================================================
def set_seed(seed: int) -> None:
    """Fix the global random seed of numpy and (if installed) torch."""
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def pin_threads(n: int = 1) -> None:
    """Pin the number of BLAS/OpenMP/torch threads of this process to n.
    Prevents the slowdown from nested parallelism (processes x threads) in parallel workers."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(n)
    try:
        import torch
        torch.set_num_threads(n)
    except ImportError:
        pass


def infer_x_cols(data) -> list[str]:
    """Find the covariate columns X1, X2, ... in a DataFrame, in order."""
    cols = [c for c in data.columns if c.startswith("X") and c[1:].isdigit()]
    cols.sort(key=lambda c: int(c[1:]))
    if not cols:
        raise ValueError("no covariate columns of the form X1..Xp were found")
    return cols
