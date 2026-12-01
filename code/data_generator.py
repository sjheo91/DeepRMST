"""
data_generator.py - simulated data for the DeepRMST simulation study
=====================================================================
Generates the data of Section 3.1 and Supplementary Section S3 of the paper.

Structure
---------
  X = ( L : linear block x_1..x_4 | Z : nonlinear block z_1..z_8 | W : noise ) ~ N(0, I)

  Six standardized nonlinear terms are built on Z. Three of them are shared by one pair of
  mechanisms (s_TC, s_Tpi, s_Cpi) and three are private to one mechanism (u_T, u_C, u_pi)::

      f_T  = SIG_F * ( sqrt(rho_TC)  s_TC  + sqrt(rho_Tpi) s_Tpi + sqrt(1 - rho_TC - rho_Tpi) u_T  )
      f_C  = SIG_F * ( sqrt(rho_TC)  s_TC  + sqrt(rho_Cpi) s_Cpi + sqrt(1 - rho_TC - rho_Cpi) u_C  )
      f_pi = SIG_F * ( sqrt(rho_Tpi) s_Tpi + sqrt(rho_Cpi) s_Cpi + sqrt(1 - rho_Tpi - rho_Cpi) u_pi )

  so that corr(f_j, f_k) = rho_jk = (0.30, 0.30, 0.25) for (T, C), (T, pi), (C, pi).
  The term s_Tpi shared by the event-time and treatment mechanisms creates the aligned confounding.

  Linear predictor of mechanism j in {T, C, pi}:
      nonlinear mechanism  eta_j = L'b_j + a_j * zeta_j(Z),   zeta_j = 0.5 * (linear index of Z) + sqrt(0.75) * f_j
      linear mechanism     eta_j = L'b_j + Z'd_j              (same variance)

  T(a) ~ Exp(lambda_0 * exp(eta_T + a * beta)),  A ~ Bern(expit(eta_pi)),  C ~ Exp(lambda_C * exp(eta_C)),
  time = min(T(A), C), delta = 1{T(A) <= C}, tau = 25. lambda_C is calibrated to 30% censoring.

Scenarios (numbering of the paper, Table 1)
-------------------------------------------
  scenario   event T     censoring C   treatment pi   note
  1          linear      (none)        randomized     A ~ Bern(0.5), no censoring (validation)
  2          linear      linear        linear
  3          linear      nonlinear     linear
  4          nonlinear   linear        nonlinear      aligned confounding
  5          nonlinear   nonlinear     nonlinear      aligned confounding, terms on the covariate axes
  6          nonlinear   nonlinear     nonlinear      aligned confounding, terms on a fixed rotation of Z
  7          nonlinear   linear        linear
  8          linear      linear        nonlinear
  9          nonlinear   nonlinear     linear

Variants of the data-generating mechanism (Supplementary Section S3.8)
---------------------------------------------------------------------
  kappa             alignment sweep. s_Tpi in f_pi is replaced by kappa * s_Tpi + sqrt(1 - kappa^2) * q6,
                    where q6 is a seventh term uncorrelated with the others. kappa = 1 (or None) is the main design.
  event_model       "exponential" (main) | "lognormal_aft" (sigma = 1) | "weibull_shape"
                    (covariate-dependent shape exp{0.5 v(X)}). The non-PH models are calibrated to the same
                    mean RMST under control and the same true difference as the main design.
  target_censoring  censoring proportion (default 0.30; 0.50 and 0.60 in the heavier-censoring setting).
  target_prev       proportion treated; the intercept of eta_pi is shifted (0.10 in the rare-treatment setting).
  pi_strength       strength gamma_pi of the treatment mechanism (default 0.6; 1.0 in the stronger settings).
  p_noise           number of noise covariates W (enter no mechanism; the truth is unchanged).

Random numbers are consumed in a fixed order (X -> A -> U0 -> U1 -> U_C -> noise covariates), so
the same seed gives the same data in every setting that shares a mechanism, and settings that differ
only in the number of noise covariates share all other columns.

Main entry points
-----------------
  generate(n, seed, scenario=..., **variant)            DataFrame [X1..Xp, A, T0, T1, C, time, delta]
  generate(..., return_truth=True)                      (DataFrame, dict(mu0, mu1, pi, Ttau)) for diagnostics
  true_value(scenario=..., **variant)                   true theta(25)
  design_summary(scenario=..., **variant)               truth, confounding bias, lambda_C, propensity range
"""
from __future__ import annotations

import json
import os
import warnings
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, gamma as _gamma, gammainc, ndtri
from scipy.stats import norm

from utils import A_C, A_PS, A_T, LAMBDA_0, LOG_HR, RESULTS_DIR, TARGET_CENSORING, TAU

__all__ = [
    "ALL_SCENARIOS", "NONLINEARITY", "CENSORING_TYPES", "EVENT_MODELS", "SIGNALS", "DGP_VERSION",
    "generate", "resolve_design", "resolve_signal", "is_main_mechanism", "variant_params",
    "true_rmst_diff", "true_value", "calibrate_lambda_C", "censoring_rate",
    "check_alignment", "crude_confounding_bias", "design_summary", "design_table", "scenario_info",
    "raw_signals", "unit_signals", "signals", "loadings", "pair_corr", "norm_rho", "target_corr",
    "SHARED_COLS", "PRIVATE_COLS", "FIXED_CORR", "CORR_PAIRS", "SIG_F", "HADAMARD", "NL_SHARE", "NL_INDEX_BLEND",
    "lin_triple", "lin_norms",
]

#: Scenarios 1-9 in the numbering of the paper (Table 1).
ALL_SCENARIOS = tuple(range(1, 10))
CENSORING_TYPES = ("dependent", "random", "none")

#: Per scenario, whether the (event T, censoring C, treatment pi) mechanisms are nonlinear.
#: Scenario 1 uses the linear model of scenario 2 with randomized treatment and no censoring
#: (enforced in generate()). Scenarios 5 and 6 have the same functional forms; scenario 6 computes
#: the nonlinear terms on a fixed orthogonal rotation of Z.
NONLINEARITY: dict[int, tuple[bool, bool, bool]] = {
    1: (False, False, False),
    2: (False, False, False),
    3: (False, True, False),
    4: (True, False, True),
    5: (True, True, True),
    6: (True, True, True),
    7: (True, False, False),
    8: (False, False, True),
    9: (True, True, False),
}

#: Coordinate system per scenario (every other scenario uses "axis").
_SCENARIO_SIGNAL = {6: "dense"}


def resolve_signal(scenario: int, signal: str | None = None) -> str:
    """Resolve the coordinate system: an explicit ``signal`` wins, otherwise the scenario default
    (scenario 6 -> "dense", all others -> "axis")."""
    return _SCENARIO_SIGNAL.get(int(scenario), "axis") if signal is None else str(signal)


#: Forced settings of scenario 1 - if passed explicitly, those take precedence.
_SCENARIO1_DEFAULTS = dict(rct=True, censoring="none")

#: DGP version stamp. It is part of the keys of the calibration cache (results/calibration.json);
#: raise it whenever a formula or coefficient changes, so that stale calibrations are not reused.
DGP_VERSION = "2026-12-01-paper"


# =============================================================================
# 1. Nonlinear signals - six terms (3 pair-shared + 3 mechanism-private)
# =============================================================================
#: Coordinate system in which the signals are placed.
#:   "axis"  computed on the original variables z_1..z_q - nonlinearity confined to **one or two variables** (favors trees)
#:   "dense" computed on a fixed orthogonal rotation QZ - nonlinearity on **weighted sums of variables** (favors neural networks)
#: Q is orthogonal and Z ~ N(0, I), so QZ ~ N(0, I) - distribution, variance, correlation and truth are
#: **all identical** and only the direction of the nonlinearity changes. This removes
#: coordinate-system alignment; it is not a difficulty manipulation.
SIGNALS = ("axis", "dense")

#: Pairwise correlation column names used for storage and summaries.
CORR_PAIRS = ("rho_TC", "rho_Tpi", "rho_Cpi")

#: Common sd of the three nonlinear signals.
SIG_F = 1.152

#: Normalizing constant kappa. The sd of a raw term is proportional to sqrt(q), so with
#: g~ = g / (kappa * sqrt(q)) **Var(g~) = 1 holds independent of q** (measured on reference samples
#: for q=8, 16, 32, 64, deviation 0.2%).
_KAPPA = np.array([0.37264, 0.70723, 0.26013, 0.87363, 0.70811, 0.62415])

#: **Role assignment** of the six terms. Column indices of the :func:`raw_signals` output.
#:   shared terms - a **different** term for each pair: s_TC = g1, s_Tpi = g2, s_Cpi = g3
#:   private terms - one per mechanism:                  u_T  = g0, u_C  = g4, u_pi  = g5
#: The quadratic term g4 (skewness 1.01), the only skewed one, is placed in **C's private term**.
#: If it were shared, the skewness would leak into eta_pi and make pi asymmetric (median 0.486,
#: 1/99% 0.178-0.885). Kept private to C, f_pi has skewness 0.00 and pi is symmetric at 0.133-0.866 -
#: the skewness remains only in the censoring hazard, which the lambda_C calibration absorbs.
#: This is the only difference from the old one-factor structure (all three pairs share one h0), and
#: it (i) allows correlations to be specified **directly** per pair, and (ii) turns the nonlinear
#: part of each eta from a sum of 2 terms into a sum of **3 terms**. (ii) is what creates the advantage
#: of neural networks over trees (n=2000, fully nonlinear scenario, measured mu error: rsf 30.7% -> 38.4%, deep 28.5% -> 32.1%).
SHARED_COLS = (1, 2, 3)
PRIVATE_COLS = (0, 4, 5)

#: Pair indices of the two shared terms that mechanism j uses (pair order = CORR_PAIRS = TC, Tpi, Cpi).
_USES = ((0, 1), (0, 2), (1, 2))          # T: TC, Tpi;  C: TC, Cpi;  pi: Tpi, Cpi

#: Default pairwise correlations (rho_TC, rho_Tpi, rho_Cpi). In this structure the **input value is the correlation**.
FIXED_CORR = (0.30, 0.30, 0.25)


def _pair(q: int, off: int) -> list:
    """Cyclic pairing (off, off+1), (off+2, off+3), ..."""
    return [((off + 2 * i) % q, (off + 2 * i + 1) % q) for i in range(q // 2)]


def _pair_skip(q: int, off: int) -> list:
    """Gap-3 pairing - a combination that does not overlap with :func:`_pair`."""
    return [((off + i) % q, (off + i + 3) % q) for i in range(0, q, 2)]


@lru_cache(maxsize=None)
def _rotation(q: int) -> np.ndarray:
    """Fixed q x q orthogonal matrix (for ``signal="dense"``). Sign-fixed -> fully reproducible."""
    A = np.random.default_rng(20240303).standard_normal((q, q))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def raw_signals(Z):
    r"""**Six nonlinear terms** (before normalization) - the material of the three signals f_T, f_C, f_pi.

    Each term uses a different function family on a different pairing. All traverse the pairs
    cyclically, so **every variable enters every term equally** and no variable sits idle as q grows.

    ===  =====  ================================================  =====================
    col  symbol formula                                            character
    ===  =====  ================================================  =====================
    0    u_T    sum_{P0} tanh(z_a z_b)                            interaction (T-private)
    1    s_TC   sum_i sin(pi z_i)                                 periodic (T-C shared)
    2    s_Tpi  sum_{P1} (sigma(3z_a) - 1/2) * z_b                smooth threshold (T-pi shared)
    3    s_Cpi  2 sum_{Q0} tanh(1.5 z_a z_b)                      steep interaction (C-pi shared)
    4    u_C    1/2 sum_i (z_i^2 - 1)                             quadratic (C-private; the only skewed one)
    5    u_pi   2 sum_{Q1} sin(1.5 z_a) * tanh(z_b)               periodic x saturating (pi-private)
    ===  =====  ================================================  =====================

    P0=(0,1)(2,3)..., P1=(1,2)(3,4)..., Q0=(i,i+3), Q1=(i+1,i+4) - four different pairings.

    **By design they are already nearly orthogonal** (max pairwise |corr| 0.006) - no whitening is
    needed. They are also **nearly uncorrelated with linear functions**: the logistic is centered by
    1/2 (E[sigma(3z_a) - 1/2] = 0), and the other terms are chosen with even/odd symmetry so that
    E[z * g(z)] = 0. Without this, a linear model would pick up a linear piece inside the "nonlinear
    signal" and the misspecification would be blunted.
    """
    q = Z.shape[1]
    z = lambda i: Z[:, i % q]
    g0 = sum(np.tanh(z(a) * z(b)) for a, b in _pair(q, 0))
    g1 = sum(np.sin(np.pi * z(i)) for i in range(q))
    g2 = sum((expit(3.0 * z(a)) - 0.5) * z(b) for a, b in _pair(q, 1))
    g3 = 2.0 * sum(np.tanh(1.5 * z(a) * z(b)) for a, b in _pair_skip(q, 0))
    g4 = sum(z(i) ** 2 - 1.0 for i in range(q)) / 2.0
    g5 = 2.0 * sum(np.sin(1.5 * z(a)) * np.tanh(z(b)) for a, b in _pair_skip(q, 1))
    return np.column_stack([g0, g1, g2, g3, g4, g5])


def unit_signals(Z, signal: str = "axis"):
    """The six terms normalized to unit variance (n x 6). Var = 1 regardless of q and coordinate system."""
    Zc = Z @ _rotation(Z.shape[1]) if signal == "dense" else Z
    return raw_signals(Zc) / (_KAPPA * np.sqrt(Z.shape[1]))


def norm_rho(rho):
    """Canonical **hashable** form of the rho input: None | float | 3-tuple.

    A list would crash lru_cache or a cache key, so every path that goes through a cache must pass
    through this first (a list rho actually raised TypeError in the lambda_C cache).
    """
    if rho is None:
        return None
    if np.isscalar(rho):
        return float(rho)
    return tuple(float(x) for x in rho)


def pair_corr(rho=None) -> np.ndarray:
    """rho input -> pairwise correlations (rho_TC, rho_Tpi, rho_Cpi). None = default, scalar = equicorrelation, 3-tuple = individual."""
    if rho is None:
        return np.asarray(FIXED_CORR, float)
    if np.isscalar(rho):
        return np.full(3, float(rho))
    return np.asarray([float(x) for x in rho], float)


def loadings(rho=None) -> np.ndarray:
    r"""Pairwise-correlation target -> **3x6 loading matrix W**.  f_j = SIG_F * (G~ . W_j).

    Mechanism j uses only three terms: the **shared terms of the two pairs it belongs to + its own private term**::

        f_T = s( sqrt(rho_TC) * s_TC + sqrt(rho_Tpi) * s_Tpi + sqrt(1 - rho_TC - rho_Tpi) * u_T )
        f_C = s( sqrt(rho_TC) * s_TC + sqrt(rho_Cpi) * s_Cpi + sqrt(1 - rho_TC - rho_Cpi) * u_C )
        f_pi = s( sqrt(rho_Tpi) * s_Tpi + sqrt(rho_Cpi) * s_Cpi + sqrt(1 - rho_Tpi - rho_Cpi) * u_pi )

    The squared coefficients of each row sum to 1, so :math:`\Var(f_j) = \mathtt{SIG\_F}^2`, and
    exactly **one** term is shared by two signals, so :math:`\operatorname{corr}(f_j,f_k)=\rho_{jk}` -
    the **input value as given**, not a product.

    **Representable range**: each rho in [0, 1] and the two correlations used by one mechanism sum
    to at most 1 (the variance of the private term must not be negative). Unlike the one-factor
    structure, **switching on a single pair** such as (0.4, 0, 0) is possible.
    """
    r = pair_corr(rho)
    if r.min() < -1e-12 or r.max() > 1 + 1e-9:
        raise ValueError(f"pairwise correlations must lie in [0, 1]: {rho} -> {r.round(3)}")
    r = np.clip(r, 0.0, 1.0)
    W = np.zeros((3, 6))
    for j, (p, q_) in enumerate(_USES):
        rest = 1.0 - r[p] - r[q_]
        if rest < -1e-9:
            raise ValueError(
                f"the two correlations used by {('T','C','pi')[j]} sum to more than 1: "
                f"{CORR_PAIRS[p]}+{CORR_PAIRS[q_]} = {r[p] + r[q_]:.3f} > 1 ({rho}). "
                "The variance of the private term would be negative, so this cannot be represented.")
        W[j, SHARED_COLS[p]] = np.sqrt(r[p])
        W[j, SHARED_COLS[q_]] = np.sqrt(r[q_])
        W[j, PRIVATE_COLS[j]] = np.sqrt(max(rest, 0.0))
    return W


def signals(Z, signal: str = "axis", rho=None):
    r"""(f_T, f_C, f_pi) - the three nonlinear signals. **One-line formula**::

        f_j = SIG_F * ( G~ . W_j )     W = loadings(rho)

    The six terms of G~ have unit variance and are nearly orthogonal, so :math:`\Var(f_j)=\mathtt{SIG\_F}^2`
    and :math:`\operatorname{corr}(f_j,f_k)=\rho_{jk}` (correlation and strength are independent).
    """
    G = unit_signals(Z, signal)
    W = loadings(rho)
    return tuple(SIG_F * (G @ W[j]) for j in range(3))


def corr_matrix(rho=None) -> np.ndarray:
    """The 3x3 correlation matrix of this setting (order T, C, pi).

    Computed as W W', so it is **always positive semidefinite** - the linear layer uses R^{1/2},
    which must be guaranteed. The diagonal is 1 and the off-diagonals are (rho_TC, rho_Tpi, rho_Cpi) as given.
    """
    W = loadings(rho)
    return W @ W.T


def _corr_sqrt(R: np.ndarray) -> np.ndarray:
    """Symmetric square root of a correlation matrix (used to give angles to the linear coefficient triple)."""
    w, V = np.linalg.eigh(R)
    if w.min() < -1e-8:
        raise ValueError(f"the correlation matrix is not positive semidefinite (minimum eigenvalue {w.min():.4f})")
    return V @ np.diag(np.sqrt(np.clip(w, 0.0, None))) @ V.T


def target_corr(rho=None) -> np.ndarray:
    """Target correlation matrix applied **identically** to the linear and nonlinear layers.
    If both layers have the same correlation, corr(eta_j, eta_k) equals the target and is independent of lin_weight and p."""
    return corr_matrix(rho)


# =============================================================================
# 1c. Linear main effects
# =============================================================================
#: Coefficient pattern - the **3 nontrivial rows** of the 4x4 Hadamard matrix. Mutually orthogonal
#: (inner product 0), and orthogonality is preserved when tiled to length p (the inner product is 0 per period).
#: Being orthogonal, no Gram-Schmidt is needed and R^{1/2} gives the target angles directly.
#: The values are only +-1, so **no covariate is special** - since X is i.i.d., that is the right symmetry.
HADAMARD = np.array([[1., -1., -1.,  1.],      # b_T pattern
                     [1., -1.,  1., -1.],      # b_C pattern
                     [1.,  1., -1., -1.]])     # b_pi pattern

#: **Share of the nonlinear component in Var(eta_j)** (common to the three mechanisms).
#: The linear norm is derived from it::
#:     |b_j| = a_j * SIG_F * sqrt((1 - w) / w)
#: Fixing one ratio instead of hard-coding three numbers (i) makes the explanation one sentence and
#: (ii) automatically equalizes the linear/nonlinear balance of the three mechanisms
#: (previously only pi was off, at 67.6%).
NL_SHARE = 0.85

#: Nonlinear Z-layer signals include this fraction as a shared linear-index component.
#: alpha=0.50 is a compromise: it reduces the old mixed-layer confounding collapse while
#: preserving a strong nonlinear residual layer.  Eta-level correlations are diagnostic;
#: primary design balance is assessed by crude confounding bias in the main ladder.
NL_INDEX_BLEND = 0.50


def lin_norms(amp, nl_share: float | None = None, lin_weight: float = 1.0) -> tuple:
    """Target norm |b_j| of the linear coefficients from the nonlinear share w.

    ``nl_share=None`` makes the function read the current module-level ``NL_SHARE``
    at call time.  This avoids Python's default-argument capture when sensitivity
    analyses temporarily change ``NL_SHARE``.
    """
    if nl_share is None:
        nl_share = NL_SHARE
    k = float(lin_weight) * np.sqrt((1.0 - nl_share) / nl_share)
    return tuple(float(a) * SIG_F * k for a in amp)


def lin_triple(p: int, amp, R, nl_share: float | None = None,
               lin_weight: float = 1.0) -> list:
    r"""The three linear coefficients (b_T, b_C, b_pi) - built to satisfy **two properties only**.

    Since X ~ N(0, I),

    ==========================================  ================================
    :math:`\Var(X^\top b_j) = \|b_j\|^2`        the norm sets the **strength**
    :math:`\operatorname{corr} = b_j^\top b_k / (\|b_j\|\|b_k\|)`   the angle sets the **alignment**
    ==========================================  ================================

    The construction has only two steps.

    1. Tile the Hadamard pattern to length p and normalize to norm 1 (already mutually orthogonal).
    2. Multiply by :math:`R^{1/2}` to give the target angles, then scale to the target norm.
       The row norms of :math:`R^{1/2}` are 1, so the **strength is unchanged** and only the angles change.

    The resulting coefficients are dense and of similar size (max/min ~ 1.8). Sparse structures favor
    axis-split trees, so they were deliberately avoided.
    """
    G = []
    for h in HADAMARD:
        v = np.resize(h, p)
        G.append(v / np.linalg.norm(v))
    M = _corr_sqrt(R)
    nu = lin_norms(amp, nl_share, lin_weight)
    return [nu[j] * sum(M[j, l] * G[l] for l in range(3)) for j in range(3)]


# =============================================================================
# 1d. Linear predictors
# =============================================================================
@lru_cache(maxsize=None)
def _signal_scale(p_lin, p_nl, nl_S, nl_G, nl_PS, pi_strength, signal, rho,
                  lin_weight) -> tuple:
    """Variance-preserving scale (c_T, c_C, c_pi). Reference point is (p_lin=4, p_nl=8, axis, rho=None, lin_weight=1).

    Changing p, rho or lin_weight moves Var(eta), and the true Delta and the overlap move with it.
    The sd(eta) is measured directly on a fixed reference sample and brought back to the reference level.
    """
    ref = (4, 8, "axis", None, 1.0)
    cur = (p_lin, p_nl, signal, rho, lin_weight)
    if cur == ref:
        return (1.0, 1.0, 1.0)
    out = []
    for pl, pn, sg, rh, lw in (ref, cur):
        rng = np.random.default_rng(20240101)
        X = rng.standard_normal((200_000, pl + pn))
        out.append(tuple(e.std() for e in
                         _raw_eta(X, pl, nl_S, nl_G, nl_PS, pi_strength, sg, rh, lw)))
    return tuple(float(a / b) if b > 0 else 1.0 for a, b in zip(*out))


def _raw_eta(X, p_lin, nl_S, nl_G, nl_PS, pi_strength, signal, rho, lin_weight):
    """(eta_T, eta_C, eta_pi) before scaling.

    Nonlinear scenario :  eta_j = L'b_j  +  a_j * f_j
    Linear scenario    :  eta_j = L'b_j  +  Z'c_j        - uses **all variables** linearly

    lin_weight enters only through the **norm** of b_j (:func:`lin_norms`).
    """
    L, Z = X[:, :p_lin], X[:, p_lin:]
    f_raw = signals(Z, signal, rho)
    p_nl_ = X.shape[1] - p_lin
    R = target_corr(rho)
    amp = (A_T, A_C, pi_strength)
    # Linear main effects on the L block - shared by both scenario types.
    # With p_lin=0 this is a purely Z-layer DGP without linear main effects.
    bL = lin_triple(p_lin, amp, R, lin_weight=lin_weight) if p_lin else [np.zeros(0)] * 3
    # Linear index that the linear scenario puts on the Z block.  |c_j| = a_j*SIG_F, so the
    # variance equals that of a_j*f_raw_j.
    bZ = lin_triple(p_nl_, amp, R, nl_share=0.5)
    # In a mixed scenario where one mechanism used the raw interaction layer and another
    # the linear Z layer, the two layers were nearly orthogonal and the eta correlation and the
    # crude confounding collapsed.  To mitigate this, the nonlinear Z signal also mixes in the same
    # correlated linear-index component with weight alpha=0.50.  A z_index with sd=SIG_F at unit amp
    # is built and combined orthogonally with the raw nonlinear residual.
    bZ_unit = lin_triple(p_nl_, (1.0, 1.0, 1.0), R, nl_share=0.5)
    z_index = [Z @ b for b in bZ_unit]
    alpha = float(NL_INDEX_BLEND)
    beta = float(np.sqrt(max(0.0, 1.0 - alpha * alpha)))
    f_blend = tuple(alpha * z_index[j] + beta * f_raw[j] for j in range(3))

    out = []
    for j, (nlf, a, f) in enumerate(((nl_S, A_T, f_blend[0]), (nl_G, A_C, f_blend[1]),
                                     (nl_PS, pi_strength, f_blend[2]))):
        # lin_weight is already in the target norm of bL (lin_norms).
        # Multiplying again here would inflate the sd of the linear term by lin_weight^2.
        lin_part = (L @ bL[j]) if p_lin else 0.0
        out.append(lin_part + a * f if nlf else lin_part + (Z @ bZ[j]))
    return tuple(out)


def _linear_predictors(rng, n, *, scenario=5, p_lin=4, p_nl=8, pi_strength=A_PS,
                       signal=None, rho=None, lin_weight=1.0):
    """(X_signal, eta_T, eta_C, eta_pi). Random numbers are consumed **only up to the signal covariates**."""
    if p_lin != 0 and p_lin < 4:
        raise ValueError(f"p_lin must be 0 or at least 4: {p_lin}")
    if p_nl < 8 or p_nl % 2:
        # Must be even so that P0/P1 cover the block exactly, and at least 8 so that the four pairings do not overlap.
        # Measured max|corr| (six base terms, 200k):  q=4 -> 0.93,  q=6 -> 0.88,  q>=8 -> 0.006 or less.
        #   q=4: Q0={(0,3),(2,1)} equals the pairs of P1={(1,2),(3,0)} -> s_Cpi and s_Tpi correlate at 0.93
        #   q=6: Q0={(0,3),(2,5),(4,1)} equals the pairs of Q1          -> s_Cpi and u_pi  correlate at 0.88
        raise ValueError(f"p_nl must be an even number of at least 8 (pairings would overlap): {p_nl}")
    signal = resolve_signal(scenario, signal)
    if signal not in SIGNALS:
        raise ValueError(f"signal must be one of {SIGNALS}: {signal!r}")
    if scenario not in ALL_SCENARIOS:
        raise ValueError(f"scenario must be 1-9: {scenario}")
    nl = NONLINEARITY[scenario]
    rho = norm_rho(rho)
    X = rng.standard_normal((n, p_lin + p_nl))
    c = _signal_scale(p_lin, p_nl, *nl, float(pi_strength), signal, rho, float(lin_weight))
    eta = _raw_eta(X, p_lin, *nl, pi_strength, signal, rho, float(lin_weight))
    return X, *(e * s for e, s in zip(eta, c))


# =============================================================================
# 3. Variants of the data-generating mechanism (Supplementary Section S3.8)
# =============================================================================
#: Event-time models. "exponential" is the main design; the other two violate proportional hazards.
EVENT_MODELS = ("exponential", "lognormal_aft", "weibull_shape")
#: Default non-PH strength: sigma of the log-normal AFT, coefficient of the Weibull shape index.
_NPH_DEFAULT = {"exponential": 0.0, "lognormal_aft": 1.0, "weibull_shape": 0.5}
_P_LIN, _P_NL = 4, 8
_REF_Q6: dict = {}


def is_main_mechanism(kappa=None, event_model: str = "exponential", target_prev=None) -> bool:
    """True if the variant arguments describe the main mechanism (data then come from the main path)."""
    return (kappa is None or float(kappa) == 1.0) and event_model == "exponential" and target_prev is None


def _q6_raw(Z):
    """Seventh nonlinear term for the alignment sweep, q6 = sum_{(a,b)} tanh(z_a) tanh(z_b) over the pairs
    (i, i+2) with i mod 4 in {0, 1}, i.e. (1,3), (2,4), (5,7), (6,8) in 1-based indexing. The pairs differ from
    those of the six main terms and every factor is odd, so q6 is uncorrelated with them and with linear
    functions of Z."""
    q = Z.shape[1]
    if q % 4:
        raise ValueError("kappa requires p_nl to be a multiple of 4")
    pairs = [(i, i + 2) for i in range(q) if i % 4 in (0, 1)]
    return sum(np.tanh(Z[:, a]) * np.tanh(Z[:, b]) for a, b in pairs)


def _q6_unit(Z, signal):
    Zc = Z @ _rotation(Z.shape[1]) if signal == "dense" else Z
    q = Z.shape[1]
    if q not in _REF_Q6:
        ref = np.random.default_rng(20240505).standard_normal((1_000_000, q))
        _REF_Q6[q] = float(_q6_raw(ref).std())
    return _q6_raw(Zc) / _REF_Q6[q]


def _raw_eta_kappa(X, nl, pi_strength, signal, kappa):
    """As :func:`_raw_eta`, but s_Tpi in f_pi is replaced by kappa * s_Tpi + sqrt(1 - kappa^2) * q6.
    The weights of the terms are kept, so Var(f_pi) is kept and corr(f_T, f_pi) becomes rho_Tpi * kappa.
    The linear parts (L block and linear index of Z) are unchanged."""
    L, Z = X[:, :_P_LIN], X[:, _P_LIN:]
    G = unit_signals(Z, signal)
    W = loadings(None)
    f_T, f_C, f_pi = (SIG_F * (G @ W[j]) for j in range(3))
    col = SHARED_COLS[1]                                   # s_Tpi
    w = W[2, col]
    c = float(kappa)
    f_pi = f_pi - SIG_F * w * G[:, col] + SIG_F * w * (c * G[:, col] + np.sqrt(1 - c * c) * _q6_unit(Z, signal))
    f_raw = (f_T, f_C, f_pi)
    R = target_corr(None)
    amp = (A_T, A_C, pi_strength)
    bL = lin_triple(_P_LIN, amp, R)
    bZ = lin_triple(_P_NL, amp, R, nl_share=0.5)
    bZ_unit = lin_triple(_P_NL, (1.0, 1.0, 1.0), R, nl_share=0.5)
    z_index = [Z @ b for b in bZ_unit]
    a_ = float(NL_INDEX_BLEND); b_ = float(np.sqrt(1 - a_ * a_))
    f_blend = [a_ * z_index[j] + b_ * f_raw[j] for j in range(3)]
    return tuple(L @ bL[j] + (amp[j] * f_blend[j] if nl[j] else Z @ bZ[j]) for j in range(3))


def _variant_etas(X, scenario, pi_strength, signal, kappa):
    nl = NONLINEARITY[scenario]
    sc = _signal_scale(_P_LIN, _P_NL, *nl, float(pi_strength), signal, None, 1.0)
    if kappa is None:
        raw = _raw_eta(X, _P_LIN, *nl, pi_strength, signal, None, 1.0)
    else:
        raw = _raw_eta_kappa(X, nl, pi_strength, signal, kappa)
    return tuple(e * s for e, s in zip(raw, sc))


def _weibull_index(X):
    """v(X) ~ N(0, 1): fixed standardized linear combination (L1 - L2 - L3 + L4) / 2 of the L block."""
    return X[:, :_P_LIN] @ (HADAMARD[0] / 2.0)


# --- conditional RMST mu_a(X) in closed form -------------------------------------------------------
def _mu_exp(eta, a, p, tau=TAU):
    lam = LAMBDA_0 * np.exp(eta + LOG_HR * a)
    return (1.0 - np.exp(-lam * tau)) / lam


def _mu_aft(eta, a, p, tau=TAU):
    s = p["sigma"]; m = p["m0"] - eta + p["beta_aft"] * a
    lt = np.log(tau)
    return np.exp(np.minimum(m + s * s / 2, 50)) * norm.cdf((lt - m - s * s) / s) + tau * norm.sf((lt - m) / s)


def _mu_weib(eta, a, p, tau=TAU, X=None):
    k = np.exp(p["shape_coef"] * _weibull_index(X))
    lam = p["lam_w"]; c = np.exp(eta + p["beta_w"] * a)
    U_k = c * (lam * tau) ** k
    return (1.0 / lam) * c ** (-1.0 / k) * (1.0 / k) * _gamma(1.0 / k) * gammainc(1.0 / k, U_k)


def _mu(event_model, eta_T, a, p, X):
    if event_model == "exponential":
        return _mu_exp(eta_T, a, p)
    if event_model == "lognormal_aft":
        return _mu_aft(eta_T, a, p)
    if event_model == "weibull_shape":
        return _mu_weib(eta_T, a, p, X=X)
    raise ValueError(f"event_model must be one of {EVENT_MODELS}: {event_model!r}")


def _event_times(event_model, eta_T, a, U, p, X):
    U = np.clip(U, 1e-12, 1 - 1e-12)
    if event_model == "exponential":
        return -np.log(U) / (LAMBDA_0 * np.exp(eta_T + LOG_HR * a))
    if event_model == "lognormal_aft":
        return np.exp(p["m0"] - eta_T + p["beta_aft"] * a + p["sigma"] * ndtri(U))
    if event_model == "weibull_shape":
        k = np.exp(p["shape_coef"] * _weibull_index(X))
        return (-np.log(U) / np.exp(eta_T + p["beta_w"] * a)) ** (1.0 / k) / p["lam_w"]
    raise ValueError(f"event_model must be one of {EVENT_MODELS}: {event_model!r}")


def _variant_core(rng, n, scenario, signal, pi_strength, kappa, event_model, p, lam_C):
    """Random numbers in the same order as the main path: X -> A -> U0 -> U1 -> U_C."""
    X = rng.standard_normal((n, _P_LIN + _P_NL))
    eT, eC, eP = _variant_etas(X, scenario, pi_strength, signal, kappa)
    eP = eP + p.get("alpha0", 0.0)
    pi = expit(eP)
    A = rng.binomial(1, pi)
    U0, U1, uC = rng.random(n), rng.random(n), rng.random(n)
    T0 = _event_times(event_model, eT, 0, U0, p, X)
    T1 = _event_times(event_model, eT, 1, U1, p, X)
    C = -np.log(uC) / (lam_C * np.exp(eC)) if lam_C is not None else np.full(n, np.inf)
    return dict(X=X, eT=eT, eC=eC, pi=pi, A=A, T0=T0, T1=T1, C=C)


def _variant_key(scenario, signal, pi_strength, kappa, event_model, nph, target_censoring, target_prev):
    return (f"v{DGP_VERSION}|variant|s{scenario}|{signal}|ps{float(pi_strength):.3f}|kappa{kappa}|"
            f"{event_model}{float(nph):.3f}|cens{float(target_censoring):.4f}|prev{target_prev}")


def variant_params(scenario: int, *, signal: str | None = None, pi_strength: float = A_PS,
                   kappa=None, event_model: str = "exponential", nph: float | None = None,
                   target_censoring: float = TARGET_CENSORING, target_prev=None,
                   verbose: bool = False) -> dict:
    """Calibrated parameters of a variant mechanism, computed once and cached on disk.

    alpha0       intercept added to eta_pi so that the proportion treated equals target_prev
    m0, beta_aft log-normal AFT: log T(a) = m0 - eta_T + beta_aft a + sigma eps
    lam_w, beta_w Weibull with shape exp{shape_coef v(X)}: S(t | a, X) = exp[-exp(eta_T + beta_w a) (lam_w t)^k(X)]
                 (both calibrated to the mean RMST under control and the true difference of the main design)
    lam_C        censoring rate parameter calibrated to target_censoring
    truth        true theta(tau), mean of the closed-form mu_1(X) - mu_0(X) over 10^6 covariate draws
    """
    from scipy.optimize import brentq
    if scenario == 1:
        raise ValueError("scenario 1 (randomized, uncensored) has no variants")
    signal = resolve_signal(scenario, signal)
    nph = _NPH_DEFAULT[event_model] if nph is None else float(nph)
    key = _variant_key(scenario, signal, pi_strength, kappa, event_model, nph, target_censoring, target_prev)
    cached = _disk_cache_read().get(key)
    if cached is not None:
        return cached
    ref = true_rmst_diff(scenario=scenario, signal=signal, n_mc=1_000_000, seed=999)
    p: dict = {}
    Xc = np.random.default_rng(4242).standard_normal((200_000, _P_LIN + _P_NL))
    eT, eC, eP = _variant_etas(Xc, scenario, pi_strength, signal, kappa)
    if target_prev is not None:                                  # (a) proportion treated
        p["alpha0"] = float(brentq(lambda a: expit(eP + a).mean() - target_prev, -10, 10))
    if event_model == "lognormal_aft":                            # (b) non-PH parameters
        p.update(sigma=nph, beta_aft=0.3)
        p["m0"] = float(brentq(lambda m: _mu_aft(eT, 0, {**p, "m0": m}).mean() - ref["rmst0"], -5, 15))
        f = lambda g: (_mu_aft(eT, 1, {**p, "beta_aft": g}) - _mu_aft(eT, 0, {**p, "beta_aft": g})).mean() - ref["diff"]
        p["beta_aft"] = float(brentq(f, 0.0, 3.0))
    elif event_model == "weibull_shape":
        p.update(shape_coef=nph, beta_w=LOG_HR, lam_w=LAMBDA_0)
        for _ in range(3):                                        # alternate lam_w and beta_w (converges in 2-3 rounds)
            p["lam_w"] = float(brentq(lambda l: _mu_weib(eT, 0, {**p, "lam_w": l}, X=Xc).mean() - ref["rmst0"], 1e-4, 1.0))
            f = lambda b: (_mu_weib(eT, 1, {**p, "beta_w": b}, X=Xc) - _mu_weib(eT, 0, {**p, "beta_w": b}, X=Xc)).mean() - ref["diff"]
            p["beta_w"] = float(brentq(f, -3.0, 0.0))

    def rate(lam):                                                # (c) censoring proportion
        d = _variant_core(np.random.default_rng(1), 200_000, scenario, signal, pi_strength, kappa, event_model, p, lam)
        Tobs = np.where(d["A"] == 1, d["T1"], d["T0"])
        return float((d["C"] < Tobs).mean()) - target_censoring
    lam_C = float(brentq(rate, 1e-4, 2.0, xtol=1e-5))

    Xt = np.random.default_rng(999).standard_normal((1_000_000, _P_LIN + _P_NL))   # (d) truth
    eTt = _variant_etas(Xt, scenario, pi_strength, signal, kappa)[0]
    truth = float((_mu(event_model, eTt, 1, p, Xt) - _mu(event_model, eTt, 0, p, Xt)).mean())
    out = dict(p, lam_C=lam_C, truth=truth)
    _disk_cache_write(key, out)
    if verbose:
        print(f"  calibrated scenario {scenario} kappa={kappa} {event_model} prev={target_prev} "
              f"cens={target_censoring}: truth={truth:.3f}", flush=True)
    return out


# =============================================================================
# 4. Main generator
# =============================================================================
def resolve_design(scenario: int, rct: bool | None = None,
                   censoring: str | None = None) -> tuple[bool, str]:
    """Resolve the None values of (rct, censoring): scenario 1 is (True, "none"), all others (False, "dependent")."""
    if scenario == 1:
        rct = _SCENARIO1_DEFAULTS["rct"] if rct is None else rct
        censoring = _SCENARIO1_DEFAULTS["censoring"] if censoring is None else censoring
    return (False if rct is None else bool(rct),
            "dependent" if censoring is None else censoring)


def generate(n: int = 2000, seed: int = 1, *,
             scenario: int = 5, p_noise: int = 0, pi_strength: float = A_PS,
             kappa: float | None = None, event_model: str = "exponential", nph: float | None = None,
             target_censoring: float | None = None, target_prev: float | None = None,
             signal: str | None = None, p_lin: int = 4, p_nl: int = 8,
             rho_nonlin=None, lin_weight: float = 1.0,
             rct: bool | None = None, censoring: str | None = None, lam_C: float | None = None,
             return_truth: bool = False):
    """Generate one simulated data set.

    Parameters
    ----------
    n, seed : sample size and random seed. Seeds 1..B are used for the B replications of every setting.
    scenario : 1-9 as in Table 1 of the paper. Scenario 1 is randomized and uncensored.
    p_noise : number of noise covariates W appended after X1..X12 (drawn last, so other columns are unchanged).
    pi_strength : strength gamma_pi of the treatment mechanism (default 0.6).
    kappa, event_model, nph, target_prev : variants of Supplementary Section S3.8 (see the module docstring).
    target_censoring : censoring proportion (default 0.30); lambda_C is calibrated to it and cached.
    return_truth : also return dict(mu0, mu1, pi, Ttau) with the true conditional RMSTs mu_a(X_i), the true
        propensity pi(X_i) and the true restricted event time min(T_i, tau), for the error decomposition.
    signal, p_lin, p_nl, rho_nonlin, lin_weight, rct, censoring, lam_C : design options of the main mechanism
        (defaults reproduce the paper; the variants require the defaults).

    Returns
    -------
    DataFrame [X1..Xp, A, T0, T1, C, time, delta]  (T0, T1, C are latent and never read by the estimators),
    or (DataFrame, truth dict) with return_truth=True.
    """
    rct, censoring = resolve_design(scenario, rct, censoring)
    signal = resolve_signal(scenario, signal)
    if censoring not in CENSORING_TYPES:
        raise ValueError(f"censoring must be one of {CENSORING_TYPES}: {censoring!r}")
    if p_noise < 0:
        raise ValueError(f"p_noise must be 0 or more: {p_noise}")
    if event_model not in EVENT_MODELS:
        raise ValueError(f"event_model must be one of {EVENT_MODELS}: {event_model!r}")
    tc = TARGET_CENSORING if target_censoring is None else float(target_censoring)
    rng = np.random.default_rng(seed)

    if is_main_mechanism(kappa, event_model, target_prev):
        # ---- main mechanism ------------------------------------------------------------------------
        X, eta_T, eta_C, eta_PS = _linear_predictors(
            rng, n, scenario=scenario, p_lin=p_lin, p_nl=p_nl, pi_strength=pi_strength,
            signal=signal, rho=rho_nonlin, lin_weight=lin_weight)
        p = p_lin + p_nl
        A = rng.binomial(1, 0.5, n) if rct else rng.binomial(1, expit(eta_PS))
        risk = LAMBDA_0 * np.exp(eta_T)
        T0 = -np.log(rng.random(n)) / risk
        T1 = -np.log(rng.random(n)) / (risk * np.exp(LOG_HR))
        u_C = rng.random(n)                # consumed even without censoring (keeps the data identical across settings)
        if censoring == "none":
            C = np.full(n, np.inf)
        else:
            lam = float(lam_C) if lam_C is not None else calibrate_lambda_C(
                tc, scenario=scenario, p_lin=p_lin, p_nl=p_nl, pi_strength=pi_strength,
                censoring=censoring, signal=signal, rho_nonlin=rho_nonlin, lin_weight=lin_weight)
            C = -np.log(u_C) / lam if censoring == "random" else -np.log(u_C) / (lam * np.exp(eta_C))
        pi_true = np.full(n, 0.5) if rct else expit(eta_PS)
        mu0, mu1 = _mu_exp(eta_T, 0, None), _mu_exp(eta_T, 1, None)
    else:
        # ---- variant mechanism (Supplementary Section S3.8) -----------------------------------------
        if (p_lin, p_nl, rho_nonlin, lin_weight, rct, lam_C) != (4, 8, None, 1.0, False, None) or censoring != "dependent":
            raise ValueError("the variants (kappa, event_model, target_prev) use the main design options")
        prm = variant_params(scenario, signal=signal, pi_strength=pi_strength, kappa=kappa,
                             event_model=event_model, nph=nph, target_censoring=tc, target_prev=target_prev)
        d = _variant_core(rng, n, scenario, signal, pi_strength, kappa, event_model, prm, prm["lam_C"])
        X, A, T0, T1, C, p = d["X"], d["A"], d["T0"], d["T1"], d["C"], _P_LIN + _P_NL
        pi_true = d["pi"]
        mu0, mu1 = (_mu(event_model, d["eT"], a, prm, X) for a in (0, 1))

    T_obs = np.where(A == 1, T1, T0)
    df = pd.DataFrame(X, columns=[f"X{i + 1}" for i in range(p)])
    if p_noise:                            # noise goes last - the preceding random stream is unchanged
        W = rng.standard_normal((n, p_noise))
        df = pd.concat([df, pd.DataFrame(W, columns=[f"X{p + j + 1}" for j in range(p_noise)])], axis=1)
    df = pd.concat([df, pd.DataFrame({"A": A, "T0": T0, "T1": T1, "C": C,
                                      "time": np.minimum(T_obs, C),
                                      "delta": (T_obs <= C).astype(int)})], axis=1).copy()
    if not return_truth:
        return df
    return df, dict(mu0=np.asarray(mu0), mu1=np.asarray(mu1), pi=np.asarray(pi_true),
                    Ttau=np.minimum(T_obs, TAU))


# =============================================================================
# 5. Truth, calibration and design summaries
# =============================================================================
def true_rmst_diff(*, scenario: int = 5, p_lin: int = 4, p_nl: int = 8,
                   rho_nonlin=None, lin_weight: float = 1.0,
                   signal: str | None = None, tau: float = TAU,
                   n_mc: int = 1_000_000, seed: int = 999,
                   return_se: bool = False) -> dict:
    r"""True Delta = E[min(T1,tau)] - E[min(T0,tau)].

    Since T_a | X ~ Exp(lambda_a(X)), the **conditional expectation has a closed form**:

        mu_a(X) = E[min(T_a, tau) | X] = (1 - e^{-lambda_a(X)*tau}) / lambda_a(X),
        lambda_0(X) = lambda_0 * e^{eta_T(X)},   lambda_1(X) = lambda_0(X) * e^{beta}

    So no survival times are drawn - Monte Carlo integration is over **X only** (Rao-Blackwellization).
    Integrating out the survival-time randomness reduces the variance, and for the same n_mc the MC
    standard error is about 14 times smaller (0.011 -> 0.0008). The error of the truth adds directly
    to the simulation MCSE, so this precision sets the lower bound for judging "is the bias zero".

    It depends only on the marginal distribution of (T0, T1), so it is independent of pi_strength,
    the censoring settings, n and rct. p_noise is also irrelevant (noise does not enter eta) -> left out of the cache key.
    """
    rng = np.random.default_rng(seed)
    _, eta_T, _, _ = _linear_predictors(rng, n_mc, scenario=scenario, p_lin=p_lin, p_nl=p_nl,
                                        signal=signal, rho=rho_nonlin,
                                        lin_weight=lin_weight)
    lam0 = LAMBDA_0 * np.exp(eta_T)
    lam1 = lam0 * np.exp(LOG_HR)
    m = lambda lam: (1.0 - np.exp(-lam * tau)) / lam
    m0, m1 = m(lam0), m(lam1)
    d = m1 - m0
    out = {"diff": float(d.mean()), "rmst1": float(m1.mean()), "rmst0": float(m0.mean())}
    if return_se:
        out["se"] = float(d.std(ddof=1) / np.sqrt(n_mc))
    return out


def true_value(*, scenario: int = 5, pi_strength: float = A_PS, kappa=None,
               event_model: str = "exponential", nph=None, target_censoring=None, target_prev=None) -> float:
    """True theta(tau) of a setting (main mechanism or variant)."""
    if is_main_mechanism(kappa, event_model, target_prev):
        return true_rmst_diff(scenario=scenario)["diff"]
    return variant_params(scenario, pi_strength=pi_strength, kappa=kappa, event_model=event_model, nph=nph,
                          target_censoring=TARGET_CENSORING if target_censoring is None else target_censoring,
                          target_prev=target_prev)["truth"]


def censoring_rate(lam_C: float | None = None, *, n: int = 200_000, seed: int = 1, **kw) -> float:
    """Censoring proportion (0-1) at a given lambda_C of the main mechanism. lam_C=None uses the calibrated value."""
    return float((generate(n, seed, lam_C=lam_C, **kw)["delta"] == 0).mean())


# --- calibration cache (lambda_C of the main mechanism and the variant parameters) -------------------------------
_LAM_CACHE_PATH = Path(os.environ.get("RMST_CALIBRATION_CACHE", RESULTS_DIR / "calibration.json"))


def _disk_cache_read() -> dict:
    try:
        return json.loads(_LAM_CACHE_PATH.read_text())
    except (OSError, ValueError):
        return {}


def _disk_cache_write(key: str, value: float) -> None:
    """Atomic update - the file does not break even when parallel workers write at the same time."""
    try:
        _LAM_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        d = _disk_cache_read(); d[key] = value
        fd, tmp = tempfile.mkstemp(dir=str(_LAM_CACHE_PATH.parent), suffix=".tmp")
        with os.fdopen(fd, "w") as fh:
            json.dump(d, fh, indent=1, sort_keys=True)
        os.replace(tmp, _LAM_CACHE_PATH)
    except OSError:
        pass                                # the cache is only an optimization - the computation proceeds if it fails


def _rho_tag(rho) -> str:
    """rho string used in the lambda_C disk-cache key.

    **Do not put lru_cache on it** - a list rho would die as unhashable.
    It is a free function, so there is no reason to cache it anyway.
    """
    rho = norm_rho(rho)
    if rho is None:
        return "na"
    if np.isscalar(rho):
        return format(float(rho), ".3f")
    return "-".join(format(float(x), ".3f") for x in rho)


def calibrate_lambda_C(target: float = TARGET_CENSORING, *,
                       scenario: int = 5, p_lin: int = 4, p_nl: int = 8,
                       pi_strength: float = A_PS, censoring: str = "dependent",
                       signal: str | None = None, rho_nonlin=None,
                       lin_weight: float = 1.0) -> float:
    """Find by bisection the lambda_C at which the censoring rate equals target.

    The required lambda_C differs by scenario, p and censoring type (scenario 1 ~ 0.0169, scenario 2 ~ 0.0135, ...).
    Using one lambda_C without calibration makes the censoring rate wobble between 28% and 32% across
    conditions, mixing up a "difference in censoring rate" with "model misspecification".

    It is expensive (200,000 subjects x bisection iterations), so it is cached both in memory and on disk.
    The disk cache path can be changed with the environment variable RMST_CALIBRATION_CACHE.
    """
    if censoring == "none":
        raise ValueError('censoring="none" has no censoring, so lambda_C cannot be calibrated')
    signal = resolve_signal(scenario, signal)
    # Every argument that changes eta_C must be in the key.
    key = (f"v{DGP_VERSION}|s{scenario}|pl{p_lin}|pn{p_nl}|a{float(pi_strength):.3f}|{censoring}"
           f"|t{float(target):.4f}|{signal}|rho{_rho_tag(rho_nonlin)}"
           f"|lw{float(lin_weight):.3f}")
    cached = _disk_cache_read().get(key)
    if cached is not None:
        return float(cached)

    from scipy.optimize import brentq
    f = lambda lam: censoring_rate(lam, scenario=scenario, p_lin=p_lin, p_nl=p_nl,
                                   pi_strength=pi_strength, censoring=censoring,
                                   signal=signal, rho_nonlin=rho_nonlin,
                                   lin_weight=lin_weight) - target
    val = float(brentq(f, 1e-4, 1.0, xtol=1e-5))
    _disk_cache_write(key, val)
    return val


def check_alignment(*, scenario: int = 5, p_lin: int = 4, p_nl: int = 8,
                    pi_strength: float = A_PS, signal: str | None = None, rho_nonlin=None,
                    lin_weight: float = 1.0,
                    n: int = 200_000, seed: int = 1) -> dict:
    """Pairwise correlations and sd of the **linear predictors** eta - check that the design took effect as intended.

        dg.check_alignment()                       # fixed formula
        dg.check_alignment(rho_nonlin=0.6)         # rho given
    """
    rng = np.random.default_rng(seed)
    _, eT, eC, eP = _linear_predictors(rng, n, scenario=scenario, p_lin=p_lin, p_nl=p_nl,
                                       pi_strength=pi_strength, signal=signal,
                                       rho=rho_nonlin, lin_weight=lin_weight)
    c = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    pi = expit(eP)
    return dict(T_C=c(eT, eC), T_pi=c(eT, eP), C_pi=c(eC, eP),
                sd_T=float(eT.std()), sd_C=float(eC.std()), sd_pi=float(eP.std()),
                pi_p1=float(np.percentile(pi, 1)), pi_p99=float(np.percentile(pi, 99)))


@lru_cache(maxsize=512)
def _crude_confounding_bias_cached(scenario: int, p_lin: int, p_nl: int,
                                   pi_strength: float, signal: str, rho_tag: str,
                                   lin_weight: float, tau: float, n: int,
                                   seed: int) -> float:
    rho = None if rho_tag == "na" else tuple(float(x) for x in rho_tag.split("-"))
    d = generate(n, seed, scenario=scenario, p_lin=p_lin, p_nl=p_nl,
                 pi_strength=pi_strength, signal=signal, rho_nonlin=rho,
                 lin_weight=lin_weight, rct=None, censoring="none")
    truth = true_rmst_diff(scenario=scenario, p_lin=p_lin, p_nl=p_nl,
                           rho_nonlin=rho, lin_weight=lin_weight,
                           signal=signal, tau=tau, n_mc=n, seed=seed + 99)["diff"]
    y1 = np.minimum(d["T1"].to_numpy(), tau)
    y0 = np.minimum(d["T0"].to_numpy(), tau)
    A = d["A"].to_numpy().astype(bool)
    crude = float(y1[A].mean() - y0[~A].mean())
    return crude - float(truth)


def crude_confounding_bias(*, scenario: int = 5, p_lin: int = 4, p_nl: int = 8,
                           pi_strength: float = A_PS, signal: str | None = None,
                           rho_nonlin=None, lin_weight: float = 1.0,
                           tau: float = TAU, n: int = 200_000,
                           seed: int = 7) -> float:
    """Observed-arm crude RMST contrast minus true causal RMST contrast.

    With seed=777 this is the confounding bias of Table 1 of the paper.  It measures the actual causal
    confounding difficulty induced by treatment assignment, rather than requiring
    eta-level correlations to be identical in every mixed linear/nonlinear cell.
    """
    signal = resolve_signal(scenario, signal)
    return _crude_confounding_bias_cached(int(scenario), int(p_lin), int(p_nl),
                                          round(float(pi_strength), 6), str(signal),
                                          _rho_tag(rho_nonlin), round(float(lin_weight), 6),
                                          float(tau), int(n), int(seed))


def design_summary(*, scenario: int = 5, pi_strength: float = A_PS, kappa=None,
                   event_model: str = "exponential", nph=None, target_censoring=None, target_prev=None,
                   n: int = 200_000, seed: int | None = None) -> dict:
    """Truth, confounding bias (difference in mean restricted event time between treated and untreated without
    censoring, minus the truth), proportion treated and 1st/99th percentiles of the true propensity score.

    The confounding bias is a Monte Carlo estimate. For the main mechanism it is computed as in Table 1 of the
    paper (seed 777, truth estimated on a second sample, so scenario 1 shows a small nonzero value); for the
    variants as in Supplementary Section S3.8 (seed 7, exact truth)."""
    kw = dict(scenario=scenario, pi_strength=pi_strength, kappa=kappa, event_model=event_model, nph=nph,
              target_prev=target_prev)
    truth = true_value(target_censoring=target_censoring, **kw)
    if is_main_mechanism(kappa, event_model, target_prev):
        seed = 777 if seed is None else seed
        cb = crude_confounding_bias(scenario=scenario, pi_strength=pi_strength, n=n, seed=seed)
        d, tr = generate(n, seed, censoring="none", scenario=scenario, pi_strength=pi_strength, return_truth=True)
    else:
        prm = variant_params(scenario, pi_strength=pi_strength, kappa=kappa, event_model=event_model, nph=nph,
                             target_censoring=TARGET_CENSORING if target_censoring is None else target_censoring,
                             target_prev=target_prev)
        seed = 7 if seed is None else seed
        dd = _variant_core(np.random.default_rng(seed), n, scenario, resolve_signal(scenario), pi_strength, kappa,
                           event_model, prm, None)
        y1, y0, Ab = np.minimum(dd["T1"], TAU), np.minimum(dd["T0"], TAU), dd["A"].astype(bool)
        cb = float(y1[Ab].mean() - y0[~Ab].mean() - truth)
        tr = dict(pi=dd["pi"])
    pi = tr["pi"]
    return dict(truth=float(truth), confounding_bias=float(cb), prev=float(pi.mean()),
                pi_p1=float(np.percentile(pi, 1)), pi_p99=float(np.percentile(pi, 99)))


def scenario_info(scenario: int) -> str:
    """One-line description of a scenario (1-9)."""
    if scenario == 1:
        return "scenario 1: randomized treatment, no censoring (validation)"
    tag = lambda b: "nonlinear" if b else "linear"
    nl_T, nl_C, nl_PS = NONLINEARITY[scenario]
    s = f"scenario {scenario}: event {tag(nl_T)}, censoring {tag(nl_C)}, treatment {tag(nl_PS)}"
    if nl_T and nl_PS:
        s += "  [aligned confounding]"
    if resolve_signal(scenario) == "dense":
        s += "  [terms on a rotation of Z]"
    return s


def design_table(n: int = 200_000) -> pd.DataFrame:
    """Table 1 of the paper with the truth, confounding bias, censoring proportion and propensity range."""
    rows = []
    for sc in ALL_SCENARIOS:
        d = design_summary(scenario=sc, n=n)
        cens = 0.0 if sc == 1 else censoring_rate(scenario=sc, n=n)
        rows.append(dict(scenario=sc, description=scenario_info(sc).split(": ", 1)[1], **d, censoring=cens))
    return pd.DataFrame(rows).set_index("scenario")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(design_table().round(3).to_string())
