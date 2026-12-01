r"""
rmst_estimator.py - RMST difference estimation
==============================================
Estimate Delta = E[min(T1,tau)] - E[min(T0,tau)] from observational data [X1..Xp, A, time, delta].

Structure (3 layers)
--------------------
  (1) nuisance models : fit survival S_a(t|X), censoring G(t|A,X) and propensity pi(X)
        - Cox PH        fit_cox        (Breslow baseline hazard, left-limit support)
        - RSF           fit_rsf        (scikit-survival, optional dependency)
        - DeepRMST      fit_deeprmst   (three-branch neural network, joint S/G/pi training, torch)
        - propensity    fit_propensity (logistic / forest / oracle)
  (2) fit_models(data, backend=...) : run (1) once (with cross-fitting) to build an EstimationInput
  (3) estimators : take an EstimationInput and return an RMSTResult. Two-layer grid structure -

        outer (confounding) \ inner (censoring)   IPCW(G)      BJ(S)        AIPCW(S,G)
        ---------------------------------------------------------------------------
        none                                      ipcw         bj           dr
        IPTW  (HT weighting)                      iptw_ipcw    iptw_bj      iptw_aipcw
        AIPTW (augmented)                         aiptw_ipcw   aiptw_bj     aiptw_aipcw *

     + naive (no adjustment) · gformula (standardization plug-in) · iptw (ignores censoring)
     + tmle : target mu with psi, then plug-in (independent of backend)

All backends (cox / rsf / deep) pass through the same EstimationInput -> the same estimator
code, so differences between backends are purely differences in nuisance-fit quality.
The nuisance models are fit once per backend, and the 12 estimators apply only different formulas on top.

One-line usage
--------------
    import data_generator as dg, rmst_estimator as est
    data = dg.generate(2000, seed=1, scenario=5)
    res  = est.estimate_rmst(data, backend="cox")      # dict[str, RMSTResult]
    print(res["aiptw_aipcw"].estimate, res["aiptw_aipcw"].ci())

The default configuration is utils.DEFAULT. To change only some settings, use DEFAULT.with_(g_trunc=0.01).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

from utils import (DEFAULT, N_GRID, TAU, EstimatorConfig, RMSTResult,
                   q_s, q_s_grid, floor_survival,
                   infer_x_cols, interp_rows, set_seed, rmst_area)

__all__ = [
    "BACKENDS", "ESTIMATORS", "EstimationInput", "RSF_DEFAULTS", "RSF_SPEED_NOTES", "DEEP_DEFAULTS", "DEEP_LAMBDAS",
    "fit_cox", "fit_rsf", "fit_propensity", "NullFit",
    "build_deeprmst", "deeprmst_loss", "train_deeprmst", "fit_deeprmst", "PSEUDO_TARGETS",
    "DEEP_ENCODERS",
    "fit_models", "apply_tmle_targeting",
    "ipcw_pseudo", "buckley_james_pseudo", "aipcw_pseudo",
    "rmst_naive", "rmst_gformula", "rmst_ipcw", "rmst_iptw", "rmst_iptw_ipcw",
    "rmst_iptw_bj", "rmst_iptw_aipcw", "rmst_bj", "rmst_dr",
    "rmst_aiptw_ipcw", "rmst_aiptw_bj", "rmst_aiptw_aipcw", "rmst_tmle",
    "estimate_all", "estimate_rmst",
]

#: Nuisance-fitting backends. Every backend fills the same EstimationInput, so the estimators below
#: are identical for all of them and differences between backends are differences in the nuisance fits.
#:   cox   arm-specific Cox PH for S_a, one Cox model with (A, X) for G, logistic regression for pi
#:   rsf   arm-specific random survival forests, one forest with (A, X) for G, random forest classifier for pi
#:   deep  DeepRMST (three-branch network trained jointly with the RMST loss); variants via deep_kwargs
BACKENDS = ("cox", "rsf", "deep")
_BACKEND_ALIAS = {"cox": "cox", "coxph": "cox", "rsf": "rsf", "deep": "deep", "deeprmst": "deep"}

#: RSF hyperparameters - **scikit-survival defaults are used as they are**.
#: The only thing we set is ``n_jobs=1``, which is not for performance but to **prevent nested
#: parallelism** (the outer joblib already parallelizes over replications; see utils.pin_threads).
#: sksurv defaults = n_estimators=100, max_features="sqrt", min_samples_leaf=3, max_depth=None.
#: The RandomForestClassifier for the propensity receives the same dict so that the settings do not drift apart.
#: To change them, pass e.g. ``fit_models(..., rsf_kwargs={"min_samples_leaf": 15})``.
RSF_DEFAULTS = dict(n_jobs=1)

#: Measured notes on RSF speed (fully nonlinear scenario 5, n=1000, 6 seeds, aiptw_aipcw, 2-core environment).
#: One replication fits K-fold x (1 censoring + 2 outcome per arm) = **3K forests** (9 for the default K=3),
#: and **98% of the time is fit** (n=1600 training: fit 28.4 s vs predict 0.5 s).
#: So optimizing predict or interpolation is pointless, and the only knobs are the following::
#:
#:     setting                     bias      sd     s/rep
#:     -----------------------------------------------------
#:     sksurv default (K=5)       -0.132   0.545     27.8
#:     min_samples_leaf=15        -0.693   0.464     14.3    2x faster but bias 5x worse
#:     ExtraSurvivalTrees         -0.407   0.520      7.4    4x faster but bias 3x worse
#:       └ even with 300 / 500 trees -0.436 / -0.450 - **does not converge**
#:     crossfit_folds=3           -0.107   0.419     10.9    * default - 2.6x with no loss
#:     crossfit_folds=2           -0.277   0.779      4.9    too few - variance grows
#:
#: Conclusion: **every knob that touches the model loses** (leaf, ExtraTrees). The only gain, **cross-fitting 5 -> 3**,
#: was adopted as the default of :data:`utils.DEFAULT` - it leaves the RSF model itself unchanged and only reduces the
#: number of fits from 15 to 9. To return to 5 folds use ``config=DEFAULT.with_(crossfit_folds=5)``.
#:
#: Otherwise it is purely a compute-resource issue - use replication-level parallelism (``n_jobs=-1``)
#: and leave out large n. The conclusion of the n sweep does not change with larger n (measured with Cox).
RSF_SPEED_NOTES = "fit is 98% - leaf/ExtraTrees lose, only crossfit_folds=3 is a real gain"

#: DeepRMST hyperparameters of the paper (Supplementary Section S2.2). Override with deep_kwargs.
#:   hidden_dim, n_layers   3 hidden layers of 128 units per branch (linear, layer norm, ELU, dropout)
#:   lr, weight_decay       AdamW, learning rate 1e-3, decoupled weight decay 1e-5
#:   full_batch             True = one gradient step per epoch on the whole training split; False = mini-batches
#:   batch_size             used only when full_batch=False
#:   max_epochs, patience   early stopping after 30 epochs without improvement of the validation loss (max 500);
#:                          the learning rate is halved after max(2, patience // 3) = 10 such epochs
#:   loss                   "huber" (Huber loss, threshold 1 on the sd-standardized scale) | "squared"
#:   es_on                  "full" (early stopping on the full objective) | "likelihood" (L_T + L_C + L_pi only)
#:   s_trunc                lower bound for survival probabilities inside the pseudo-outcome
DEEP_DEFAULTS = dict(hidden_dim=128, n_layers=3, dropout=0.05, encoder="branch",
                     lr=1e-3, weight_decay=1e-5, full_batch=True, batch_size=256,
                     max_epochs=500, patience=30, loss="huber", es_on="full", s_trunc=0.05)

#: Loss weights. rmst is lambda_RMST (2 in the paper; 0 gives three independently trained branches).
#: tr > 0 adds the targeted regularization term of Supplementary Section S4.3 (0 in the paper).
DEEP_LAMBDAS = dict(cox=1.0, cens=1.0, prop=1.0, rmst=2.0, tr=0.0)


# =============================================================================
# (1) nuisance models
# =============================================================================
@dataclass(frozen=True)
class CoxFit:
    """A fitted Cox model: coefficients beta and the Breslow baseline cumulative hazard H0 (for uncentered covariates)."""
    beta: np.ndarray
    x_vars: list[str]
    event_times: np.ndarray
    cumhaz: np.ndarray

    def linear_predictor(self, data):
        return data[self.x_vars].to_numpy() @ self.beta

    def baseline_step(self, t_eval, left_limit=False):
        """Look up the step function H0(t). With left_limit=True it gives H0(t-) (the predictable version IPCW theory requires)."""
        if self.event_times.size == 0:
            return np.zeros_like(np.asarray(t_eval, float))
        idx = np.searchsorted(self.event_times, t_eval, side="left" if left_limit else "right") - 1
        return np.where(idx >= 0, self.cumhaz[np.clip(idx, 0, self.cumhaz.size - 1)], 0.0)

    def baseline_grid(self, time_grid):
        """Linearly interpolate H0 onto the grid ((0,0) anchor, clamped outside the range)."""
        return np.interp(time_grid, np.r_[0.0, self.event_times], np.r_[0.0, self.cumhaz])

    def survival_at(self, data, tau, time_col="time", left_limit=False):
        """S(min(t_i, tau) | X_i)."""
        t_eval = np.minimum(data[time_col].to_numpy(), tau)
        return np.exp(-self.baseline_step(t_eval, left_limit) * np.exp(self.linear_predictor(data)))

    def survival_grid(self, data, time_grid):
        """S(u | X_i) on grid -> [n, len(grid)]."""
        return np.exp(-np.outer(np.exp(self.linear_predictor(data)), self.baseline_grid(time_grid)))

    def cumhaz_grid(self, data, time_grid):
        return np.outer(np.exp(self.linear_predictor(data)), self.baseline_grid(time_grid))


@dataclass(frozen=True)
class NullFit:
    """Degenerate fit when there is no event at all: S(t|X) = 1, H(t|X) = 0.

    The typical case is the censoring model with censoring="none" (cens_event is all 0).
    The hazard is not identified, but "nobody is censored" = G = 1 is exactly the right answer, so
    instead of attempting a fit that fails (Cox is singular, RSF says "all samples are censored")
    a constant survival function is returned. Same interface as CoxFit/RSFFit.
    """
    x_vars: list

    def survival_at(self, data, tau, time_col="time", left_limit=False):
        return np.ones(len(data))

    def survival_grid(self, data, time_grid):
        return np.ones((len(data), len(time_grid)))

    def cumhaz_grid(self, data, time_grid):
        return np.zeros((len(data), len(time_grid)))


def fit_cox(data: pd.DataFrame, x_vars, time_col: str = "time", event_col: str = "delta"):
    """Cox PH fit + Breslow baseline cumulative hazard.  H0(t) = sum_{t_j<=t} d_j / sum_{i: T_i>=t_j} exp(beta'X_i).
    lifelines is used only to obtain beta, and H0 is computed directly with ties grouped.
    With zero events it returns a NullFit (S = 1)."""
    from lifelines import CoxPHFitter
    x_vars = list(x_vars)
    if int(data[event_col].sum()) == 0:
        return NullFit(x_vars)
    from lifelines.exceptions import ConvergenceError
    # A covariate constant in this subset (small arm or fold) has no information: give it beta = 0.
    fit_vars = [c for c in x_vars if data[c].nunique() > 1]
    df = data[[time_col, event_col] + fit_vars]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = CoxPHFitter().fit(df, duration_col=time_col, event_col=event_col)
        except ConvergenceError:
            # near-collinear design or very few events: refit with a small ridge penalty.
            # Never triggered in the simulation study.
            print(f"[fit_cox] unpenalized fit failed (n={len(data)}, events={int(data[event_col].sum())}, "
                  f"p={len(fit_vars)}); refitting with ridge penalizer 0.01", flush=True)
            model = CoxPHFitter(penalizer=0.01).fit(df, duration_col=time_col, event_col=event_col)
    if len(fit_vars) < len(x_vars):
        print(f"[fit_cox] constant in this subset, beta set to 0: {[c for c in x_vars if c not in fit_vars]}", flush=True)
    beta = model.params_.reindex(x_vars).fillna(0.0).to_numpy()
    t = data[time_col].to_numpy(float); e = data[event_col].to_numpy(int)
    risk = np.exp(data[x_vars].to_numpy() @ beta)
    order = np.argsort(t, kind="mergesort")
    t_sorted, at_risk = t[order], np.cumsum(risk[order][::-1])[::-1]
    event_times, counts = np.unique(t[e == 1], return_counts=True)
    cumhaz = (np.cumsum(counts / at_risk[np.searchsorted(t_sorted, event_times, side="left")])
              if event_times.size else np.array([]))
    return CoxFit(beta, x_vars, event_times, cumhaz)


@dataclass(frozen=True)
class RSFFit:
    """A fitted Random Survival Forest. Same interface as CoxFit."""
    model: object
    x_vars: list[str]

    def _curves(self, data):
        surv = self.model.predict_survival_function(data[self.x_vars].to_numpy(), return_array=True)
        return np.r_[0.0, self.model.unique_times_], np.column_stack([np.ones(len(surv)), surv])

    def survival_at(self, data, tau, time_col="time", left_limit=False):
        knots, M = self._curves(data)
        t_eval = np.minimum(data[time_col].to_numpy(), tau)
        if left_limit:   # left limit of a step function = value at the previous knot
            idx = np.clip(np.searchsorted(knots, t_eval, side="left") - 1, 0, knots.size - 1)
            return np.take_along_axis(M, idx[:, None], axis=1).ravel()
        return interp_rows(t_eval, knots, M)

    def survival_grid(self, data, time_grid):
        knots, M = self._curves(data)
        return np.array([np.interp(time_grid, knots, M[i]) for i in range(len(M))])

    def cumhaz_grid(self, data, time_grid):
        return -np.log(np.maximum(self.survival_grid(data, time_grid), 1e-12))


def fit_rsf(data: pd.DataFrame, x_vars, time_col="time", event_col="delta", *,
            random_state: int = 42, **hp):
    """Fit a Random Survival Forest (requires scikit-survival: pip install scikit-survival).

    Hyperparameters are :data:`RSF_DEFAULTS` (= sksurv defaults) and can be **overridden by keyword**::

        fit_rsf(d, x_vars, n_estimators=50)                     # direct call
        fit_models(d, "rsf", rsf_kwargs={"n_estimators": 50})   # passed down from above

    With ``extra_trees=True``, :class:`ExtraSurvivalTrees` is used - split points are drawn at random
    instead of searched, so **fitting is 11x faster** (n=1600 training 28.4 s -> 2.5 s). But it is a
    **different model**, so do not use it for results reported in the paper as "Random Survival
    Forest". It is for exploration and preliminary runs.

    With zero events it returns a NullFit (S = 1) (sksurv raises ValueError in that case).
    """
    try:
        from sksurv.ensemble import ExtraSurvivalTrees, RandomSurvivalForest
    except ImportError as exc:
        raise ImportError("backend='rsf' requires scikit-survival: pip install scikit-survival") from exc
    x_vars = list(x_vars)
    if int(data[event_col].sum()) == 0:
        return NullFit(x_vars)
    hp = dict(hp)
    Forest = ExtraSurvivalTrees if hp.pop("extra_trees", False) else RandomSurvivalForest
    y = np.empty(len(data), dtype=[("event", bool), ("time", float)])
    y["event"] = data[event_col].to_numpy().astype(bool); y["time"] = data[time_col].to_numpy(float)
    forest = Forest(random_state=random_state, **{**RSF_DEFAULTS, **hp})
    forest.fit(data[x_vars].to_numpy(), y)
    return RSFFit(forest, x_vars)


def fit_propensity(data: pd.DataFrame, x_vars, *, model: str = "logistic", trunc: float = 0.05,
                   folds: np.ndarray | None = None, random_state: int = 42,
                   true_ps: np.ndarray | None = None, forest_kwargs: dict | None = None) -> np.ndarray:
    """Estimate the propensity pi(X)=P(A=1|X) and truncate it to [trunc, 1-trunc].

    model : "logistic" (unpenalized linear) | "forest" (random forest) | "oracle" (true_ps as given; for simulation diagnostics)
    folds : cross-fitting fold array. If given, each row is predicted by a model trained on the other folds.
    forest_kwargs : values overriding RSF_DEFAULTS when model="forest". The defaults are shared so
        that the same settings as the outcome model (RSF) are used - changing only one side breaks the symmetry.

    "logistic" **turns the penalty off**. sklearn's default has an L2 penalty on, which shrinks the
    coefficients toward 0, which pushes pi-hat toward 0.5 and weakens confounding adjustment.
    """
    if model == "oracle":
        if true_ps is None:
            raise ValueError("model='oracle' requires true_ps")
        return np.clip(np.asarray(true_ps, float), trunc, 1 - trunc)

    def _fit_predict(Xtr, ytr, Xev, rs):
        if model == "logistic":
            from sklearn.linear_model import LogisticRegression
            try:
                m = LogisticRegression(C=np.inf, max_iter=1000)
            except (TypeError, ValueError):
                m = LogisticRegression(penalty=None, max_iter=1000)
        elif model == "forest":
            fk = {**RSF_DEFAULTS, **(forest_kwargs or {})}
            if fk.pop("extra_trees", False):    # if the outcome model is ExtraSurvivalTrees, the PS is matched to it
                from sklearn.ensemble import ExtraTreesClassifier as RF
            else:
                from sklearn.ensemble import RandomForestClassifier as RF
            m = RF(random_state=rs, **fk)
        else:
            raise ValueError(f"model must be one of logistic/forest/oracle: {model!r}")
        return m.fit(Xtr, ytr).predict_proba(Xev)[:, 1]

    X = data[list(x_vars)].to_numpy(); y = data["A"].to_numpy()
    if folds is None:
        ps = _fit_predict(X, y, X, random_state)
    else:
        ps = np.empty(len(data))
        for k in np.unique(folds):
            tr, ev = folds != k, folds == k
            ps[ev] = _fit_predict(X[tr], y[tr], X[ev], random_state + int(k))
    return np.clip(ps, trunc, 1 - trunc)


# -----------------------------------------------------------------------------
# DeepRMST (torch)  - S_0, S_1, G_0, G_1, pi trained jointly
# -----------------------------------------------------------------------------
def _torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ImportError("backend='deep' requires PyTorch: pip install torch") from exc


#: Network-structure choices of DeepRMST.
#:   "branch"   **three branches S, G, pi** (default). The arm is split inside a branch by a head.
#:   "separate" five branches S0, S1, G0, G1, pi (the arm is split too)
#:   "shared"   one shared MLP + five linear heads (ablation)
DEEP_ENCODERS = ("branch", "separate", "shared")


def build_deeprmst(input_dim, hidden_dim, n_layers, encoder: str = "branch",
                   dropout: float = 0.1):
    r"""DeepRMST network: X -> (log-risk S0, S1, G0, G1, pi) + epsilon.

    ``encoder="branch"`` (**default**) - **three branches**. The three nuisances are different
    targets, so representations are not shared, and since the arm (0/1) is the same mechanism it is
    split only by a head inside a branch::

        X -> [MLP_S ] -+-> log h0(X)          survival
                       +-> log h1(X)
        X -> [MLP_G ] -+-> log h^C0(X)        censoring
                       +-> log h^C1(X)
        X -> [MLP_pi] ---> pi(X)              propensity

    ``"separate"`` - five branches that split even the arm. ``"shared"`` - one shared MLP + five linear heads.

    **Whatever the structure, training is one loop and one loss** (a single optimizer updates everything).
    Unlike RSF, nothing is fit separately and merged: the five outputs are updated **simultaneously**,
    and the targeted regularization term pushes mu and pi toward the target in the same step.

    Why the structure choice matters
    --------------------------------
    The second-order bias of AIPTW is :math:`\mathbb{E}[(1-\pi/\hat\pi)(\hat\mu-\mu)]` -
    the **product of the mu error and the pi error**. If both errors go the same way, this term remains.
    Measured corr(mu-hat error, pi-hat error) in the fully nonlinear scenario 5, n=1000::

        shared    -0.62      separate  -0.52      RSF (heterogeneous models) -0.22

    Separating the structure alone does not break the correlation well - learners of the same kind
    approximate the same f(X) similarly on the same data. Putting pi in a different family
    (``config.propensity_model="forest"``) drops corr to -0.22 and the bias from -1.25 to -0.38.
    """
    if encoder not in DEEP_ENCODERS:
        raise ValueError(f"encoder must be one of {DEEP_ENCODERS}: {encoder!r}")
    torch = _torch(); import torch.nn as nn

    def _trunk():
        layers, d = [], input_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU()]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            d = hidden_dim
        return nn.Sequential(*layers)

    class DeepRMSTNet(nn.Module):
        """(S0, S1, G0, G1, pi) + targeted-regularization coefficient epsilon."""
        kind = encoder

        def __init__(self):
            super().__init__()
            if encoder == "shared":
                self.trunks = nn.ModuleList([_trunk()])
                self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(5)])
                self.route = [0, 0, 0, 0, 0]                 # all five outputs share one trunk
            elif encoder == "branch":
                self.trunks = nn.ModuleList([_trunk() for _ in range(3)])   # S, G, pi
                self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(5)])
                self.route = [0, 0, 1, 1, 2]                 # S0 S1 | G0 G1 | pi
            else:                                            # separate
                self.trunks = nn.ModuleList([_trunk() for _ in range(5)])
                self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(5)])
                self.route = [0, 1, 2, 3, 4]
            self.epsilon = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            h = [trunk(x) for trunk in self.trunks]
            o = [head(h[r]).squeeze(-1) for head, r in zip(self.heads, self.route)]
            return (o[0], o[1], o[2], o[3], torch.sigmoid(o[4]))

    return DeepRMSTNet()


def _t_interp(x, xp, fp):
    torch = _torch()
    idx = torch.searchsorted(xp, x, right=True).clamp(1, xp.numel() - 1)
    x0, x1, y0, y1 = xp[idx - 1], xp[idx], fp[idx - 1], fp[idx]
    y = y0 + (y1 - y0) / (x1 - x0).clamp_min(1e-12) * (x - x0)
    return torch.where(x >= xp[-1], fp[-1], torch.where(x <= xp[0], fp[0], y))


def _t_breslow(t, e, log_risk, time_grid):
    """Interpolate the Breslow baseline cumulative hazard (ties grouped) onto the grid."""
    torch = _torch()
    t = t.float(); r = torch.exp(log_risk.float())
    order = torch.argsort(t); ts, rs, es = t[order], r[order], e[order]
    at_risk = torch.flip(torch.cumsum(torch.flip(rs, [0]), 0), [0])
    ev = ts[es == 1]
    if ev.numel() == 0:
        return torch.zeros(time_grid.numel())
    times, counts = torch.unique(ev, return_counts=True)
    H0 = torch.cumsum(counts.float() / at_risk[torch.searchsorted(ts, times, right=False)], 0)
    return _t_interp(time_grid, torch.cat([torch.zeros(1), times]), torch.cat([torch.zeros(1), H0]))


def _t_surv(log_risk, H0_grid, center):
    torch = _torch()
    return torch.exp(-H0_grid.reshape(1, -1) * torch.exp((log_risk - center).reshape(-1, 1))).clamp(1e-4, 1.0)


def _t_rmst(S, grid):
    return ((S[:, :-1] + S[:, 1:]) / 2 * (grid[1:] - grid[:-1])).sum(1)


def _t_bj(t, e, S, grid, tau, s_trunc):
    """Buckley-James pseudo-outcome (torch, vectorized). S must already be detached."""
    torch = _torch()
    Y = torch.minimum(t, torch.full_like(t, float(tau)))
    cens = (e == 0) & (t < tau)
    if not cens.any():
        return Y
    ci = torch.where(cens)[0]; tc, Sc = t[ci], S[ci]
    cells = torch.cat([(Sc[:, :-1] + Sc[:, 1:]) / 2 * (grid[1:] - grid[:-1]), torch.zeros(len(ci), 1)], 1)
    suffix = torch.flip(torch.cumsum(torch.flip(cells, [1]), 1), [1])
    idx = (torch.searchsorted(grid, tc, right=True) - 1).clamp(0, grid.numel() - 2)
    g0, g1 = grid[idx], grid[idx + 1]
    s0 = Sc.gather(1, idx[:, None]).squeeze(1); s1 = Sc.gather(1, (idx + 1)[:, None]).squeeze(1)
    s_t = (s0 + (tc - g0) / (g1 - g0).clamp_min(1e-12) * (s1 - s0)).clamp_min(s_trunc)
    Y = Y.clone()
    Y[ci] = tc + ((s_t + s1) / 2 * (g1 - tc) + suffix.gather(1, (idx + 1)[:, None]).squeeze(1)) / s_t
    return Y


def _t_aipcw(t, e, S, G, grid, tau, s_trunc, g_trunc=0.05):
    """AIPCW pseudo-outcome psi (torch, vectorized). The torch version of :func:`aipcw_pseudo`.

        psi = delta_tau*T_tau/G(T_tau) + (1-delta_tau)*Q_S(T_tau)/G(T_tau) - integral_0^{T_tau} Q_S(u)/G(u) dLambda_C(u)

    S and G must be detached factual-arm grid values (they are used only as targets, so no gradient is needed).
    """
    torch = _torch()
    Y = torch.minimum(t, torch.full_like(t, float(tau)))
    d_tau = e + (1 - e) * (t >= tau).float()
    n = S.shape[0]
    Ss, Gs = S.clamp_min(s_trunc), G.clamp_min(g_trunc)
    dx = (grid[1:] - grid[:-1]).reshape(1, -1)

    # Q_S(u) = u + integral_u^tau S / S(u)   (conditional RMST)
    cells = (S[:, :-1] + S[:, 1:]) / 2 * dx
    suffix = torch.cat([torch.flip(torch.cumsum(torch.flip(cells, [1]), 1), [1]),
                        torch.zeros(n, 1)], 1)
    Q = grid.reshape(1, -1) + suffix / Ss

    cumhaz = (-torch.log(Gs)).clamp_max(float(-np.log(g_trunc)))
    ratio = Q / Gs
    icells = (ratio[:, :-1] + ratio[:, 1:]) / 2 * (cumhaz[:, 1:] - cumhaz[:, :-1])
    prefix = torch.cat([torch.zeros(n, 1), torch.cumsum(icells, 1)], 1)

    idx = (torch.searchsorted(grid, Y, right=True) - 1).clamp(0, grid.numel() - 2)
    g0, g1 = grid[idx], grid[idx + 1]
    w = ((Y - g0) / (g1 - g0).clamp_min(1e-12)).unsqueeze(1)
    take = lambda M, j: M.gather(1, j.unsqueeze(1)).squeeze(1)
    lin = lambda M: (take(M, idx) + w.squeeze(1) * (take(M, idx + 1) - take(M, idx)))

    integral = take(prefix, idx) + (take(ratio, idx) + lin(ratio)) / 2 * (lin(cumhaz) - take(cumhaz, idx))
    G_t, Q_t = lin(Gs).clamp_min(g_trunc), lin(Q)
    return d_tau * Y / G_t + (1 - d_tau) * Q_t / G_t - integral


def _t_cox_loss(log_risk, t, e):
    torch = _torch()
    if e.sum() == 0:
        return log_risk.sum() * 0.0
    order = torch.argsort(t, descending=True); lr, es = log_risk[order], e[order]
    return (-es * (lr - torch.logcumsumexp(lr, 0))).mean()


def deeprmst_baselines(model, X, t, e, z, grid):
    torch = _torch(); model.eval()
    with torch.no_grad():
        lr0, lr1, lc0, lc1, _ = model(X)
    c = [lr0.mean(), lr1.mean(), lc0.mean(), lc1.mean()]
    m0, m1, ec = z == 0, z == 1, 1 - e
    return (_t_breslow(t[m0], e[m0], lr0[m0] - c[0], grid), _t_breslow(t[m1], e[m1], lr1[m1] - c[1], grid),
            _t_breslow(t[m0], ec[m0], lc0[m0] - c[2], grid), _t_breslow(t[m1], ec[m1], lc1[m1] - c[3], grid),
            *[v.item() for v in c])


PSEUDO_TARGETS = ("aipcw", "bj")


def deeprmst_loss(model, X, t, e, z, B, grid, tau, s_trunc, lam, *, pseudo_target: str = "aipcw",
                  loss: str = "huber", tr_detach_pi: bool = False, ps_trunc_in_tr: float = 0.05):
    r"""DeepRMST objective (Section 2.3.2 of the paper).

        L = lam_cox L_T + lam_cens L_C + lam_prop L_pi + lam_rmst L_RMST [+ lam_tr L_TR]

    L_T, L_C   arm-specific Cox partial likelihoods of the event and censoring branches
    L_pi       binary cross-entropy of the treatment branch
    L_RMST     rho((m(X, A) - psi) / sd(psi)) with m the RMST of the event branch for the observed arm and psi
               the censoring-adjusted (AIPCW) pseudo-outcome computed under no_grad; rho is the Huber loss
               with threshold 1 (loss="huber") or the squared error (loss="squared")
    L_TR       rho((m + eps H - psi) / sd(psi)), H = A / pi - (1 - A) / (1 - pi), only when lam["tr"] > 0
               (Supplementary Section S4.3; tr_detach_pi stops its gradient into the treatment branch)

    Returns (total loss, likelihood part L_T + L_C + L_pi); the second is used when es_on="likelihood".
    """
    torch = _torch(); import torch.nn.functional as F
    if pseudo_target not in PSEUDO_TARGETS:
        raise ValueError(f"pseudo_target must be one of {PSEUDO_TARGETS}: {pseudo_target!r}")
    H0, H1, Hc0, Hc1, c0, c1, cc0, cc1 = B
    lr0, lr1, lc0, lc1, prop_raw = model(X)
    S0, S1 = _t_surv(lr0, H0, c0), _t_surv(lr1, H1, c1)
    m_f = z * _t_rmst(S1, grid) + (1 - z) * _t_rmst(S0, grid)
    zc = z.view(-1, 1)
    with torch.no_grad():
        if pseudo_target == "bj":
            pseudo = (z * _t_bj(t, e, S1.detach(), grid, tau, s_trunc)
                      + (1 - z) * _t_bj(t, e, S0.detach(), grid, tau, s_trunc))
        else:
            S_f = zc * S1.detach() + (1 - zc) * S0.detach()
            G0 = _t_surv(lc0.detach(), Hc0, cc0); G1 = _t_surv(lc1.detach(), Hc1, cc1)
            pseudo = _t_aipcw(t, e, S_f, zc * G1 + (1 - zc) * G0, grid, tau, s_trunc)
    m0, m1, ec = z == 0, z == 1, 1 - e
    l_cox = _t_cox_loss(lr0[m0], t[m0], e[m0]) + _t_cox_loss(lr1[m1], t[m1], e[m1])
    l_cens = _t_cox_loss(lc0[m0], t[m0], ec[m0]) + _t_cox_loss(lc1[m1], t[m1], ec[m1])
    l_prop = F.binary_cross_entropy(prop_raw.clamp(1e-6, 1 - 1e-6), z.float())

    def _rho(pred, target):
        sd = target.detach().std(unbiased=False).clamp_min(1e-6)
        if loss == "huber":
            return F.smooth_l1_loss((pred - target) / sd, torch.zeros_like(target), beta=1.0)
        if loss == "squared":
            return torch.mean(((pred - target) / sd) ** 2)
        raise ValueError("loss must be 'huber' or 'squared'")

    l_rmst = _rho(m_f, pseudo)
    if lam.get("tr", 0.0) == 0.0:
        l_tr = l_rmst * 0.0
    else:
        prop_tr = prop_raw.clamp(float(ps_trunc_in_tr), 1.0 - float(ps_trunc_in_tr))
        if tr_detach_pi:
            prop_tr = prop_tr.detach()
        H = z / prop_tr - (1 - z) / (1 - prop_tr)                    # clever covariate
        l_tr = _rho(m_f + model.epsilon * H, pseudo)
    lik = lam.get("cox", 1.0) * l_cox + lam.get("cens", 1.0) * l_cens + lam.get("prop", 1.0) * l_prop
    return lik + lam.get("rmst", 1.0) * l_rmst + lam.get("tr", 0.0) * l_tr, lik


def train_deeprmst(X, t, e, z, grid, tau, *, generator, lambdas, hidden_dim, n_layers, dropout, encoder,
                   lr, weight_decay, full_batch, batch_size, max_epochs, patience, loss, es_on, s_trunc,
                   pseudo_target: str = "aipcw", tr_detach_pi: bool = False, ps_trunc_in_tr: float = 0.05):
    """Train one network on (X, t, e, z) (Section 2.3.3 of the paper).

    A random 20% of the rows (not stratified by treatment) is held out as internal validation set. The
    network is trained with AdamW (gradient norm clipped at 5), the learning rate is halved when the
    validation loss stalls, and training stops after ``patience`` epochs without improvement; the weights
    with the lowest validation loss are kept. The fitted network carries ``epochs_run_``.
    """
    torch = _torch(); from torch.utils.data import DataLoader, TensorDataset
    model = build_deeprmst(X.shape[1], hidden_dim, n_layers, encoder, dropout)
    decay = [p_ for nm, p_ in model.named_parameters() if nm != "epsilon"]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": [model.epsilon], "weight_decay": 0.0}], lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, patience // 3))
    n = len(X); n_val = max(1, int(0.2 * n))
    perm = torch.randperm(n, generator=generator)
    tr, va = perm[n_val:], perm[:n_val]
    bs = len(tr) if full_batch else batch_size
    loader = DataLoader(TensorDataset(X[tr], t[tr], e[tr], z[tr]), batch_size=bs, shuffle=True, generator=generator)
    kw = dict(pseudo_target=pseudo_target, loss=loss, tr_detach_pi=tr_detach_pi, ps_trunc_in_tr=ps_trunc_in_tr)
    best, best_state, stalled, epochs = float("inf"), None, 0, 0
    for epoch in range(max_epochs):
        Bb = deeprmst_baselines(model, X[tr], t[tr], e[tr], z[tr], grid)
        model.train()
        for xb, tb, eb, zb in loader:
            total, _ = deeprmst_loss(model, xb, tb, eb, zb, Bb, grid, tau, s_trunc, lambdas, **kw)
            opt.zero_grad(); total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        model.eval()
        with torch.no_grad():
            total, lik = deeprmst_loss(model, X[va], t[va], e[va], z[va], Bb, grid, tau, s_trunc, lambdas, **kw)
            val = (lik if es_on == "likelihood" else total).item()
        sched.step(val if np.isfinite(val) else 1e9)
        epochs = epoch + 1
        if np.isfinite(val) and val < best - 1e-5:
            best, stalled = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stalled += 1
            if stalled >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.epochs_run_ = epochs
    return model


def fit_deeprmst(data: pd.DataFrame, x_vars, tau: float, time_grid: np.ndarray, *, K: int | None = 3,
                 seed: int = 42, ps_trunc: float = 0.05, lambdas: dict | None = None,
                 verbose: bool = False, **hp) -> dict:
    """DeepRMST nuisance estimates by K-fold cross-fitting (Section 2.3.4 of the paper).

    For each fold the network is trained on the other folds (including the internal validation split) and
    predicts S_0, S_1, G (observed arm) and pi for the held-out fold. ``K=None`` trains one network on all
    observations and predicts for the same observations (no cross-fitting; used only for the shared-trunk
    comparison of Supplementary Section S4.4).

    Returns dict(S0_grid, S1_grid, G_grid, propensity, mu0, mu1, eps_train, epochs) where eps_train and
    epochs are the fitted targeted-regularization coefficient and the epochs run, one value per fold.
    """
    torch = _torch(); from sklearn.model_selection import KFold
    hp = {**DEEP_DEFAULTS, **hp}
    lambdas = {**DEEP_LAMBDAS, **(lambdas or {})}
    set_seed(seed); gen = torch.Generator().manual_seed(seed)

    X = torch.tensor(data[list(x_vars)].to_numpy(), dtype=torch.float32)
    t = torch.tensor(data["time"].to_numpy(), dtype=torch.float32)
    e = torch.tensor(data["delta"].to_numpy(), dtype=torch.float32)
    z = torch.tensor(data["A"].to_numpy(), dtype=torch.float32)
    grid = torch.tensor(time_grid, dtype=torch.float32)
    n, m = len(X), len(time_grid)
    S0g, S1g, Gg = np.empty((n, m)), np.empty((n, m)), np.empty((n, m)); pi = np.empty(n)
    idx = np.arange(n)
    splits = [(idx, idx)] if K is None else list(KFold(K, shuffle=True, random_state=seed).split(idx))
    eps, epochs = [], []
    for k, (tr, ev) in enumerate(splits, 1):
        tr, ev = torch.as_tensor(tr), torch.as_tensor(ev)
        model = train_deeprmst(X[tr], t[tr], e[tr], z[tr], grid, tau, generator=gen, lambdas=lambdas, **hp)
        with torch.no_grad():
            H0, H1, Hc0, Hc1, c0, c1, cc0, cc1 = deeprmst_baselines(model, X[tr], t[tr], e[tr], z[tr], grid)
            lr0, lr1, lc0, lc1, prop = model(X[ev])
            S0, S1 = _t_surv(lr0, H0, c0), _t_surv(lr1, H1, c1)
            G0, G1 = _t_surv(lc0, Hc0, cc0), _t_surv(lc1, Hc1, cc1)
            zc = z[ev].view(-1, 1)
            S0g[ev], S1g[ev] = S0.numpy(), S1.numpy()
            Gg[ev] = torch.where(zc == 1, G1, G0).numpy()
            pi[ev] = prop.clamp(ps_trunc, 1 - ps_trunc).numpy()
        eps.append(float(model.epsilon.detach().reshape(-1)[0])); epochs.append(model.epochs_run_)
        if verbose:
            print(f"  deep fold {k}/{len(splits)}  epochs={model.epochs_run_}", flush=True)
    return dict(S0_grid=S0g, S1_grid=S1g, G_grid=Gg, propensity=pi,
                mu0=rmst_area(time_grid, S0g), mu1=rmst_area(time_grid, S1g), eps_train=eps, epochs=epochs)


# =============================================================================
# (2) EstimationInput - the boundary where the backends merge into one
# =============================================================================
@dataclass
class EstimationInput:
    """Input holding **everything** the 12 estimators need, in a backend-independent form.

    Why it is not named "collection of fitted models": besides the fitted S, G, pi it also holds
    **pieces of the observed data** and **precomputed derived quantities**, and what the estimator
    layer reads most are the observed pieces (A, time_tau, delta_tau) and the derived quantities
    (mu0, mu1, Q_S). The survival curve S itself is not read directly by the estimators - it has
    already been converted into Q_S and mu.

    Three roles
    -----------
    1. **Boundary** - Cox, RSF and DeepRMST meet here, and below this point the backend cannot be known.
       "Differences between backends are purely differences in S/G/pi fit quality" is enforced by this structure.
    2. **Cache** - Q_S and mu are computed once. Re-integrating in every estimator would do the same work 12 times.
    3. **Contract** - it fixes the fields estimators may read. A new estimator uses only what is here.

    Fields
    ------
    observed   time_grid ([0,tau] grid) · time_tau = min(T_i, tau) · A
               delta_tau = delta_i + (1-delta_i)*1{T_i >= tau}  (censoring after tau is treated as fully observed)
    censoring G   G_hat = G(T_i- | A_i, X_i) (left limit) · G_hat_grid · cumhaz_C_grid
    outcome S     S0_grid / S1_grid (per arm) · S_hat_grid (curve of the actual arm)
    propensity    propensity  (truncation applied)
    derived       Q_S / Q_S_grid = E[min(T,tau) | T > t]  (censoring imputation value, utils.q_s)
                  mu0 / mu1 = integral_0^tau S_a(u|X) du  (outcome regression, utils.rmst_area)
    meta          config · backend · extra
    """
    time_grid: np.ndarray; time_tau: np.ndarray; delta_tau: np.ndarray; A: np.ndarray
    G_hat: np.ndarray; G_hat_grid: np.ndarray; cumhaz_C_grid: np.ndarray
    S_hat_grid: np.ndarray; S0_grid: np.ndarray; S1_grid: np.ndarray
    Q_S: np.ndarray; Q_S_grid: np.ndarray; mu0: np.ndarray; mu1: np.ndarray
    propensity: np.ndarray; config: EstimatorConfig; backend: str = "cox"; extra: dict = None

    @property
    def tau(self) -> float:
        return float(self.time_grid[-1])

    @property
    def n(self) -> int:
        return self.A.size


def _make_folds(n, k, seed):
    rng = np.random.default_rng(seed); folds = np.arange(n) % k; rng.shuffle(folds); return folds


def _fit_block(backend, train, predict, *, x_vars, cens_vars, tau, time_grid, surv_floor,
               random_state, rsf_kwargs=None):
    """Fit the censoring model and per-arm outcome models on train and predict for the predict rows."""
    cf = train.copy(); cf["cens_event"] = 1 - cf["delta"]
    fit = (fit_cox if backend == "cox" else
           (lambda d, x, tc, ec: fit_rsf(d, x, tc, ec, random_state=random_state, **(rsf_kwargs or {}))))
    cfit = fit(cf, cens_vars, "time", "cens_event")
    s0 = fit(train[train["A"] == 0], x_vars, "time", "delta")
    s1 = fit(train[train["A"] == 1], x_vars, "time", "delta")
    G_grid = floor_survival(cfit.survival_grid(predict, time_grid), surv_floor)
    return dict(
        G_hat=floor_survival(cfit.survival_at(predict, tau, "time", left_limit=True), surv_floor),
        G_hat_grid=G_grid,
        cumhaz_C_grid=cfit.cumhaz_grid(predict, time_grid) if backend == "cox" else -np.log(G_grid),
        S0_grid=floor_survival(s0.survival_grid(predict, time_grid), surv_floor),
        S1_grid=floor_survival(s1.survival_grid(predict, time_grid), surv_floor),
    )


def fit_models(data: pd.DataFrame, backend: str = "cox", *, tau: float = TAU,
               n_grid: int = N_GRID, config: EstimatorConfig = DEFAULT, seed: int = 0,
               x_vars: list[str] | None = None, true_ps: np.ndarray | None = None,
               rsf_kwargs: dict | None = None,
               deep_kwargs: dict | None = None) -> EstimationInput:
    """Fit S, G, pi and build an EstimationInput (the only input of the estimator computations).

    Parameters
    ----------
    backend : "cox" | "rsf" | "deep"
    config : EstimatorConfig. Default DEFAULT (3-fold cross-fitting, backend-matched PS).
    seed : random seed for the cross-fitting fold split / forest / neural network
    x_vars : covariate columns. If None, X1..Xp are detected automatically
    true_ps : true propensity when config.propensity_model="oracle"
    rsf_kwargs : RSF hyperparameters (overrides RSF_DEFAULTS). Applied **both** to the outcome-model RSF and
        to the propensity RandomForestClassifier, so the two settings do not drift apart.
    deep_kwargs : DeepRMST settings overriding DEEP_DEFAULTS, plus ``lambdas`` (overrides DEEP_LAMBDAS) and
        ``K`` (number of cross-fitting folds, default config.crossfit_folds; None = no cross-fitting)
    """
    backend = _BACKEND_ALIAS.get(backend)
    if backend is None:
        raise ValueError(f"backend must be one of {BACKENDS}: {backend!r}")
    x_vars = list(x_vars or infer_x_cols(data)); cens_vars = ["A"] + x_vars
    time_grid = np.linspace(0.0, tau, n_grid)
    time = data["time"].to_numpy(float); delta = data["delta"].to_numpy(int); A = data["A"].to_numpy(int)
    time_tau = np.minimum(time, tau); delta_tau = delta + (1 - delta) * (time >= tau).astype(int)
    n = len(data); extra = {}

    if backend == "deep":
        dk = dict(deep_kwargs or {})
        K = dk.pop("K") if "K" in dk else config.crossfit_folds
        d = fit_deeprmst(data, x_vars, tau, time_grid, K=K, seed=seed, ps_trunc=config.ps_trunc, **dk)
        extra.update(eps_train=d["eps_train"], epochs=d["epochs"])
        G_grid = floor_survival(d["G_grid"], config.surv_floor)
        blocks = dict(G_hat=interp_rows(time_tau, time_grid, G_grid), G_hat_grid=G_grid,
                      cumhaz_C_grid=-np.log(G_grid),
                      S0_grid=floor_survival(d["S0_grid"], config.surv_floor),
                      S1_grid=floor_survival(d["S1_grid"], config.surv_floor))
        mu0, mu1 = d["mu0"], d["mu1"]
        folds = None
        # By default pi uses the network's own propensity head.
        # If config.propensity_model is given explicitly (e.g. "forest"), it is swapped for a
        # **model of a different family** - a device to break the correlation between the mu error and
        # the pi error (AIPTW second-order bias = product of the two errors).
        if config.propensity_model == "auto":
            propensity = d["propensity"]
        else:
            propensity = fit_propensity(data, x_vars, model=config.propensity_model,
                                        trunc=config.ps_trunc,
                                        folds=_make_folds(n, config.crossfit_folds, seed + 1)
                                        if config.crossfit_folds else None,
                                        random_state=42 + seed, true_ps=true_ps,
                                        forest_kwargs=rsf_kwargs)
    else:
        kw = dict(x_vars=x_vars, cens_vars=cens_vars, tau=tau, time_grid=time_grid,
                  surv_floor=config.surv_floor, rsf_kwargs=rsf_kwargs)
        if config.crossfit_folds is None:
            blocks = _fit_block(backend, data, data, random_state=42 + seed, **kw); folds = None
        else:
            folds = _make_folds(n, config.crossfit_folds, seed)
            blocks = {k: np.empty((n, n_grid) if k.endswith("grid") else n)
                      for k in ("G_hat", "G_hat_grid", "cumhaz_C_grid", "S0_grid", "S1_grid")}
            for k in np.unique(folds):
                tr, ev = folds != k, folds == k
                part = _fit_block(backend, data.loc[tr].reset_index(drop=True),
                                  data.loc[ev].reset_index(drop=True), random_state=42 + seed + int(k), **kw)
                for key, v in part.items():
                    blocks[key][ev] = v
        propensity = fit_propensity(data, x_vars, model=config.resolved_propensity_model(backend),
                                    trunc=config.ps_trunc, folds=folds, random_state=42 + seed,
                                    true_ps=true_ps, forest_kwargs=rsf_kwargs)
        mu0, mu1 = rmst_area(time_grid, blocks["S0_grid"]), rmst_area(time_grid, blocks["S1_grid"])

    S_hat_grid = np.where((A == 1)[:, None], blocks["S1_grid"], blocks["S0_grid"])
    return EstimationInput(
        time_grid=time_grid, time_tau=time_tau, delta_tau=delta_tau, A=A,
        G_hat=blocks["G_hat"], G_hat_grid=blocks["G_hat_grid"], cumhaz_C_grid=blocks["cumhaz_C_grid"],
        S_hat_grid=S_hat_grid, S0_grid=blocks["S0_grid"], S1_grid=blocks["S1_grid"],
        Q_S=q_s(time_tau, time_grid, S_hat_grid, config.surv_floor),
        Q_S_grid=q_s_grid(time_grid, S_hat_grid, config.surv_floor),
        mu0=mu0, mu1=mu1, propensity=propensity, config=config, backend=backend, extra=extra)


# =============================================================================
# (3) pseudo-outcomes and estimators
# =============================================================================
def ipcw_pseudo(est_input: EstimationInput, g_trunc: float | None = None) -> np.ndarray:
    """IPCW pseudo-outcome  Y^IPCW = delta_tau*T_tau / G(T_tau-).  Uses G only.
    For E[Y^IPCW | X, A=a] = mu_a(X) to hold, G must be correct (no robustness to S)."""
    g_trunc = est_input.config.g_trunc if g_trunc is None else g_trunc
    return est_input.delta_tau * est_input.time_tau / np.maximum(est_input.G_hat, g_trunc)


def buckley_james_pseudo(est_input: EstimationInput) -> np.ndarray:
    """Buckley-James imputed outcome  Y^BJ_i = delta_tau_i*T_tau_i + (1-delta_tau_i)*Q_S(T_tau_i).  Uses S only."""
    return est_input.delta_tau * est_input.time_tau + (1 - est_input.delta_tau) * est_input.Q_S


def aipcw_pseudo(est_input: EstimationInput, g_trunc: float | None = None) -> np.ndarray:
    """AIPCW pseudo-value (efficient influence function for censoring):
        psi_i = delta_tau*T_tau/G(T_tau-) + (1-delta_tau)*Q_S(T_tau)/G(T_tau-) - integral_0^{T_tau} Q_S(u)/G(u) dLambda_C(u)
    If either S or G is right, E[psi|X] = E[min(T,tau)|X] (double robustness).

    psi is not a probability but an **influence-function contribution**, so values above tau are
    legitimate - clipping to [0, tau] would break the unbiasedness above, so it is not truncated.
    """
    cfg = est_input.config; g_trunc = cfg.g_trunc if g_trunc is None else g_trunc
    G = np.maximum(est_input.G_hat, g_trunc); G_grid = np.maximum(est_input.G_hat_grid, g_trunc)
    cumhaz = np.minimum(est_input.cumhaz_C_grid, -np.log(g_trunc))
    grid = est_input.time_grid; ratio = est_input.Q_S_grid / G_grid
    cells = (ratio[:, :-1] + ratio[:, 1:]) / 2.0 * np.diff(cumhaz, axis=1)     # Riemann-Stieltjes dLambda_C
    prefix = np.zeros_like(ratio); prefix[:, 1:] = np.cumsum(cells, axis=1)
    last = np.clip(np.searchsorted(grid, est_input.time_tau, side="right") - 1, 0, grid.size - 1)
    integral = np.take_along_axis(prefix, last[:, None], axis=1).ravel()
    # Partial cell between the last grid point and T_tau (one grid step is tau/N_GRID = 0.25, which cannot be ignored)
    r_t, h_t = interp_rows(est_input.time_tau, grid, ratio), interp_rows(est_input.time_tau, grid, cumhaz)
    r_l = np.take_along_axis(ratio, last[:, None], axis=1).ravel()
    h_l = np.take_along_axis(cumhaz, last[:, None], axis=1).ravel()
    integral = integral + (r_l + r_t) / 2.0 * (h_t - h_l)
    return (est_input.delta_tau / G) * est_input.time_tau + ((1 - est_input.delta_tau) / G) * est_input.Q_S - integral


def apply_tmle_targeting(est_input: EstimationInput, pseudo: np.ndarray | None = None) -> EstimationInput:
    r"""TMLE fluctuation: return a new EstimationInput in which mu_a is updated by epsilon along the clever-covariate direction.

        H   = A/pi - (1-A)/(1-pi)                    (clever covariate)
        eps = argmin sum (Y - mu_factual - eps*H)^2  (closed-form least squares)
        mu*_1 = mu_1 + eps/pi ,   mu*_0 = mu_0 - eps/(1-pi)

    ``pseudo`` defaults to **psi (AIPCW)**. Then the plug-in ``mean(mu*_1 - mu*_0)`` of the updated mu*
    solves the estimating equation of AIPTW+AIPCW and becomes the TMLE form of the main estimator.
    (Putting in Y_BJ would target AIPTW+BJ and lose the robustness to censoring.)

    Independent of backend - applied the same way to Cox, RSF and DeepRMST.
    After the update, ``est_input.extra["epsilon"]`` holds epsilon and ``mu0_raw``/``mu1_raw`` hold the values before the update.
    """
    from dataclasses import replace as _replace

    psi = aipcw_pseudo(est_input) if pseudo is None else np.asarray(pseudo, float)
    A, pi = est_input.A, est_input.propensity
    H = A / pi - (1 - A) / (1 - pi)
    resid = psi - (A * est_input.mu1 + (1 - A) * est_input.mu0)
    denom = float(np.sum(H ** 2))
    eps = float(np.sum(H * resid) / denom) if denom > 0 else 0.0

    extra = dict(est_input.extra or {})
    extra.update(epsilon=eps, mu0_raw=est_input.mu0, mu1_raw=est_input.mu1)
    return _replace(est_input, mu1=est_input.mu1 + eps / pi, mu0=est_input.mu0 - eps / (1 - pi), extra=extra)


def rmst_tmle(est_input: EstimationInput) -> RMSTResult:
    """TMLE: target mu with psi, then plug-in.  Delta-hat = mean(mu*_1 - mu*_0).

    Targeting solves the estimating equation, so the augmentation term is not added again (adding it would double-correct).
    If epsilon is solved exactly, it is asymptotically equivalent to rmst_aiptw_aipcw (on the input before targeting).
    The SE is computed from the influence function at the targeted mu*.
    """
    t = apply_tmle_targeting(est_input)
    est = float((t.mu1 - t.mu0).mean())
    # After targeting the augmentation term is ~0, but the SE is computed from the full EIF.
    psi = aipcw_pseudo(t)
    phi1 = t.mu1 + (t.A / t.propensity) * (psi - t.mu1)
    phi0 = t.mu0 + ((1 - t.A) / (1 - t.propensity)) * (psi - t.mu0)
    eif = phi1 - phi0
    return RMSTResult(est, float(np.std(eif, ddof=1) / np.sqrt(eif.size)), eif,
                      {"epsilon": (t.extra or {}).get("epsilon", 0.0)})


def _winsor(x, prob=0.95):
    lo, hi = np.quantile(x, [min(prob, 1 - prob), max(prob, 1 - prob)]); return np.clip(x, lo, hi)


def _result(inf: np.ndarray, extra: dict | None = None) -> RMSTResult:
    """Influence function -> RMSTResult.  Delta-hat = mean(inf),  SE = sd(inf)/sqrt(n)."""
    inf = np.asarray(inf, float)
    return RMSTResult(float(inf.mean()), float(inf.std(ddof=1) / np.sqrt(inf.size)),
                      inf, extra or {})


def _two_sample(v, A):
    """Influence function of the simple difference of arm means.  Delta-hat = mean(v|A=1) - mean(v|A=0)."""
    p = float(A.mean()); m1 = float(v[A == 1].mean()); m0 = float(v[A == 0].mean())
    return (A / p) * (v - m1) - ((1 - A) / (1 - p)) * (v - m0) + (m1 - m0)


def _hajek(v, A, w1, w0):
    """Difference of weighted means (Hajek) and its linearized influence function.

    w1 and w0 are the per-subject weights used in each arm (delta/G, 1/pi, ...). The linearization
    reflects that the denominators fluctuate from sample to sample - the standard delta-method form of the Hajek estimator.
    """
    a1 = A * w1; a0 = (1 - A) * w0
    m1 = float((a1 * v).sum() / a1.sum()); m0 = float((a0 * v).sum() / a0.sum())
    return (a1 * (v - m1) / a1.mean() - a0 * (v - m0) / a0.mean()) + (m1 - m0)


def _arm_contrast(v, A):
    t, c = v[A == 1], v[A == 0]
    return {"plain": float(t.mean() - c.mean()),
            "trim": float(trim_mean(t, 0.05) - trim_mean(c, 0.05)),
            "winsor": float(_winsor(t).mean() - _winsor(c).mean())}


def _aipw(est_input, pseudo):
    """phi_a = mu_a + 1{A=a}/pi_a*(Y - mu_a);  Delta-hat = mean(phi_1 - phi_0),  SE = sd(phi_1-phi_0)/sqrt(n)."""
    A, pi = est_input.A, est_input.propensity
    phi1 = est_input.mu1 + (A / pi) * (pseudo - est_input.mu1)
    phi0 = est_input.mu0 + ((1 - A) / (1 - pi)) * (pseudo - est_input.mu0)
    inf = phi1 - phi0
    return RMSTResult(float(inf.mean()), float(inf.std(ddof=1) / np.sqrt(inf.size)), inf,
                      {"trim": float(trim_mean(phi1[A == 1], .05) - trim_mean(phi0[A == 0], .05)),
                       "winsor": float(_winsor(phi1[A == 1]).mean() - _winsor(phi0[A == 0]).mean())})


def rmst_naive(data: pd.DataFrame, tau: float = TAU) -> RMSTResult:
    """Simple comparison of observed RMST. No adjustment for confounding or censoring (upper-bound bias baseline). No EstimationInput needed."""
    t = np.minimum(data["time"].to_numpy(), tau); A = data["A"].to_numpy()
    return _result(_two_sample(t, A))


def rmst_gformula(est_input: EstimationInput) -> RMSTResult:
    """g-formula (plug-in) Delta-hat = mean(mu-hat_1) - mean(mu-hat_0). Uses S only; consistent when S is right.
    [SE note] This is a conditional SE that ignores the uncertainty of the mu-hat estimate (underestimates)."""
    return _result(est_input.mu1 - est_input.mu0)


def rmst_ipcw(est_input: EstimationInput) -> RMSTResult:
    """IPCW (Hajek). Consistent when G is right and there is no confounding.  [SE note] Does not reflect the estimation contribution of G-hat."""
    w = est_input.delta_tau / np.maximum(est_input.G_hat, est_input.config.g_trunc)
    return _result(_hajek(est_input.time_tau, est_input.A, w, w))


def rmst_iptw(est_input: EstimationInput) -> RMSTResult:
    """IPTW (Hajek). Ignores censoring, so it is biased under informative censoring - for diagnostics.
    [SE note] Does not reflect the estimation contribution of pi-hat."""
    t, A, pi = est_input.time_tau, est_input.A, est_input.propensity
    return _result(_hajek(t, A, 1 / pi, 1 / (1 - pi)))


def rmst_iptw_ipcw(est_input: EstimationInput) -> RMSTResult:
    """IPTW x IPCW (Hajek). Consistent only if both G and pi are right.  [SE note] Does not reflect the estimation contribution of G-hat and pi-hat."""
    w = est_input.delta_tau / np.maximum(est_input.G_hat, est_input.config.g_trunc)
    t, A, pi = est_input.time_tau, est_input.A, est_input.propensity
    return _result(_hajek(t, A, w / pi, w / (1 - pi)))


def rmst_iptw_bj(est_input: EstimationInput) -> RMSTResult:
    """IPTW (Horvitz-Thompson) x Buckley-James imputed outcome. Consistent when pi is right.
    [SE note] Does not reflect the estimation contribution of pi-hat and Q_S."""
    A, pi = est_input.A, est_input.propensity
    return _result((A / pi - (1 - A) / (1 - pi)) * buckley_james_pseudo(est_input))


def rmst_bj(est_input: EstimationInput) -> RMSTResult:
    """Unweighted Buckley-James contrast (no adjustment for confounding).  [SE note] Does not reflect the estimation contribution of Q_S."""
    y = buckley_james_pseudo(est_input)
    return _result(_two_sample(y, est_input.A), _arm_contrast(y, est_input.A))


def rmst_dr(est_input: EstimationInput) -> RMSTResult:
    """Unweighted AIPCW contrast: doubly robust in (S, G) but not robust to pi."""
    y = aipcw_pseudo(est_input)
    return _result(_two_sample(y, est_input.A), _arm_contrast(y, est_input.A))


def rmst_iptw_aipcw(est_input: EstimationInput) -> RMSTResult:
    """IPTW (Horvitz-Thompson) x AIPCW pseudo-value.  Consistency condition: pi right AND (S or G right).
    Corresponds to the union of iptw_ipcw (needs pi and G) and iptw_bj (needs pi and S) of the same outer layer."""
    A, pi = est_input.A, est_input.propensity
    return _result((A / pi - (1 - A) / (1 - pi)) * aipcw_pseudo(est_input))


def rmst_aiptw_ipcw(est_input: EstimationInput) -> RMSTResult:
    """AIPTW outer layer x IPCW pseudo-value.  Consistency condition: G right AND (S or pi right).
    Censoring depends only on G (no inner-layer robustness), but it is doubly robust for confounding.
    [Note] The SE does not reflect the estimation contribution of G-hat and is approximate - for rigorous
    interval estimation use rmst_aiptw_aipcw, which uses the efficient influence function."""
    return _aipw(est_input, ipcw_pseudo(est_input))


def rmst_aiptw_bj(est_input: EstimationInput) -> RMSTResult:
    """AIPTW + Buckley-James: doubly robust in (S, pi). [Note] The SE omits the estimation contribution of Q_S and is 20-30% too small -
    use rmst_aiptw_aipcw for confidence intervals. [review M2]"""
    return _aipw(est_input, buckley_james_pseudo(est_input))


def rmst_aiptw_aipcw(est_input: EstimationInput) -> RMSTResult:
    """Main estimator. AIPTW outer layer o AIPCW inner layer (uses all of S, G and pi).
    Exact consistency condition: S right (G and pi irrelevant)  or  S wrong but both G and pi right.
    The SE is influence-function based -> result.ci() can be used."""
    return _aipw(est_input, aipcw_pseudo(est_input))


#: Registered in two-layer grid order.  Outer (confounding) x inner (censoring)
ESTIMATORS = {
    # no outer layer - no adjustment for confounding (always biased in observational studies, reference lines)
    "ipcw": rmst_ipcw, "bj": rmst_bj, "dr": rmst_dr,
    # standardization / single weighting
    "gformula": rmst_gformula, "iptw": rmst_iptw,
    # outer IPTW (Horvitz-Thompson)
    "iptw_ipcw": rmst_iptw_ipcw, "iptw_bj": rmst_iptw_bj, "iptw_aipcw": rmst_iptw_aipcw,
    # outer AIPTW (augmented)
    "aiptw_ipcw": rmst_aiptw_ipcw, "aiptw_bj": rmst_aiptw_bj, "aiptw_aipcw": rmst_aiptw_aipcw,
    # TMLE - target mu with psi, then plug-in (applicable independent of backend)
    "tmle": rmst_tmle,
}


def estimate_all(est_input: EstimationInput, which=None) -> dict[str, RMSTResult]:
    """Compute all registered estimators (ESTIMATORS) from one EstimationInput."""
    return {k: ESTIMATORS[k](est_input) for k in (which or ESTIMATORS)}


def estimate_rmst(data: pd.DataFrame, backend: str = "cox", *, tau: float = TAU,
                  config: EstimatorConfig = DEFAULT, seed: int = 0, which=None,
                  rsf_kwargs: dict | None = None, deep_kwargs: dict | None = None,
                  true_ps=None, return_est_input: bool = False):
    """Data -> nuisance fit -> all estimators, in one call.  (Common entry point for Cox / RSF / DeepRMST)

    The nuisance models are fit **once** per backend, and the 13 estimators apply only different
    formulas to that result (including tmle - targeting is closed-form, so no extra training).

    Returns
    -------
    dict[str, RMSTResult]  - "naive" + the 13 ESTIMATORS.
    With return_est_input=True, (dict, EstimationInput).
    """
    est_input = fit_models(data, backend, tau=tau, config=config, seed=seed,
                             rsf_kwargs=rsf_kwargs, deep_kwargs=deep_kwargs, true_ps=true_ps)
    out = {"naive": rmst_naive(data, tau), **estimate_all(est_input, which)}
    return (out, est_input) if return_est_input else out