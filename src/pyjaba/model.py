"""
Native Pythonic & MADL PyTorch `nn.Module` API for pyjaba.

Composes `torch.distributions`, `torch.func.functional_call`, automatic Hessian
sparsity probing (`probe_hessian_sparsity`), Distance-2 colored RCM Cholesky
Laplace, Adaptive Gauss-Hermite Quadrature (AGHQ), and Vehtari PSIS.

Example:
    m = pj.Model(n_units=N)
    m.hyper("sigma", pj.HalfNormal(1.0))
    m.param("b", pj.Normal(0.0, 1.5), shape=(J,))
    m.latent("theta", pj.Normal(0.0, 1.0))
    m.add_module("net", torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, J)), prior_sd=1.0)

    @m.log_likelihood
    def log_lik(params, latent, modules):
        eta = modules["net"](latent["theta"].unsqueeze(-1)) - params["b"]
        return pj.bernoulli_logit_loglik(y_t.unsqueeze(1), eta).sum(dim=-1)

    res = m.fit(method="cvb")
"""

from __future__ import annotations

import copy
import inspect
import math
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributions as D
import torch.nn.functional as F
from scipy import linalg, optimize, sparse, special
from scipy.sparse.csgraph import reverse_cuthill_mckee

from .dsl import render_dag_svg
from .engine import FitResult
from .ops import (
    _LOG_2PI,
    bernoulli_logit_loglik,
    biject_block,
    flatten_fortran_np,
    gh_grid_nd,
    log_prior_block,
    normal_loglik,
    psis_smooth_log_weights,
    resolve_device,
)
from .sparse_hess import (
    eval_colored_hessian,
    greedy_distance2_coloring,
    probe_hessian_sparsity,
    rcm_cholesky,
    sample_from_rcm_cholesky,
)

torch.set_default_dtype(torch.float64)

ParamArg = Union[float, int, np.ndarray, torch.Tensor, str]


def _resolve_arg(
    val: ParamArg,
    env: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    if isinstance(val, str):
        if env is None or val not in env:
            raise KeyError(f"Prior parameter references unknown symbol '{val}'.")
        return env[val]
    if isinstance(val, torch.Tensor):
        return val.to(dtype=torch.float64, device=device)
    return torch.as_tensor(val, dtype=torch.float64, device=device)


# ---------------------------------------------------------------------------
# MADL Prior Dataclasses (backed by torch.distributions in float64)
# ---------------------------------------------------------------------------

class Prior:
    """Base prior specification with default bijector and float64 `torch.distributions` log_prob."""

    dist_name: str = "normal"
    bijector: str = "identity"

    def arg_refs(self) -> List[str]:
        return []

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return []

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        raise NotImplementedError

    def unc_dim(self, shape: Tuple[int, ...]) -> int:
        return int(math.prod(shape)) if shape else 1

    def label(self) -> str:
        return self.dist_name


@dataclass(frozen=True)
class Normal(Prior):
    loc: ParamArg = 0.0
    scale: ParamArg = 1.0
    dist_name: str = "normal"
    bijector: str = "identity"

    def arg_refs(self) -> List[str]:
        return [v for v in (self.loc, self.scale) if isinstance(v, str)]

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.loc, env, device), _resolve_arg(self.scale, env, device)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        loc_t, sd_t = self.p_args(env, x.device)
        return D.Normal(loc_t, torch.clamp(sd_t, min=1e-12), validate_args=False).log_prob(x).sum()

    def label(self) -> str:
        return f"Normal({self.loc}, {self.scale})"


@dataclass(frozen=True)
class LogNormal(Prior):
    loc: ParamArg = 0.0
    scale: ParamArg = 1.0
    dist_name: str = "lognormal"
    bijector: str = "log"

    def arg_refs(self) -> List[str]:
        return [v for v in (self.loc, self.scale) if isinstance(v, str)]

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.loc, env, device), _resolve_arg(self.scale, env, device)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        loc_t, sd_t = self.p_args(env, x.device)
        return D.LogNormal(loc_t, torch.clamp(sd_t, min=1e-12), validate_args=False).log_prob(x).sum()

    def label(self) -> str:
        return f"LogNormal({self.loc}, {self.scale})"


@dataclass(frozen=True)
class HalfNormal(Prior):
    scale: ParamArg = 1.0
    dist_name: str = "half_normal"
    bijector: str = "log"

    def arg_refs(self) -> List[str]:
        return [self.scale] if isinstance(self.scale, str) else []

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.scale, env, device)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        (sd_t,) = self.p_args(env, x.device)
        return D.HalfNormal(torch.clamp(sd_t, min=1e-12), validate_args=False).log_prob(x).sum()

    def label(self) -> str:
        return f"HalfNormal({self.scale})"


@dataclass(frozen=True)
class HalfT(Prior):
    df: ParamArg = 3.0
    scale: ParamArg = 1.0
    dist_name: str = "half_t"
    bijector: str = "log"

    def arg_refs(self) -> List[str]:
        return [v for v in (self.df, self.scale) if isinstance(v, str)]

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.df, env, device), _resolve_arg(self.scale, env, device)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        df_t, sd_t = self.p_args(env, x.device)
        zero = torch.tensor(0.0, dtype=torch.float64, device=x.device)
        return (D.StudentT(df_t, zero, torch.clamp(sd_t, min=1e-12), validate_args=False).log_prob(x) + math.log(2.0)).sum()

    def label(self) -> str:
        return f"HalfT({self.df}, {self.scale})"


@dataclass(frozen=True)
class StudentT(Prior):
    df: ParamArg = 3.0
    loc: ParamArg = 0.0
    scale: ParamArg = 1.0
    dist_name: str = "student_t"
    bijector: str = "identity"

    def arg_refs(self) -> List[str]:
        return [v for v in (self.df, self.loc, self.scale) if isinstance(v, str)]

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [
            _resolve_arg(self.df, env, device),
            _resolve_arg(self.loc, env, device),
            _resolve_arg(self.scale, env, device),
        ]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        df_t, loc_t, sd_t = self.p_args(env, x.device)
        return D.StudentT(df_t, loc_t, torch.clamp(sd_t, min=1e-12), validate_args=False).log_prob(x).sum()

    def label(self) -> str:
        return f"StudentT({self.df}, {self.loc}, {self.scale})"


@dataclass(frozen=True)
class Gamma(Prior):
    concentration: ParamArg = 2.0
    rate: ParamArg = 2.0
    dist_name: str = "gamma"
    bijector: str = "log"

    def arg_refs(self) -> List[str]:
        return [v for v in (self.concentration, self.rate) if isinstance(v, str)]

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.concentration, env, device), _resolve_arg(self.rate, env, device)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        a_t, b_t = self.p_args(env, x.device)
        return D.Gamma(torch.clamp(a_t, min=1e-12), torch.clamp(b_t, min=1e-12), validate_args=False).log_prob(x).sum()

    def label(self) -> str:
        return f"Gamma({self.concentration}, {self.rate})"


@dataclass(frozen=True)
class Exponential(Prior):
    rate: ParamArg = 1.0
    dist_name: str = "exponential"
    bijector: str = "log"

    def arg_refs(self) -> List[str]:
        return [self.rate] if isinstance(self.rate, str) else []

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.rate, env, device)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        (r_t,) = self.p_args(env, x.device)
        return D.Exponential(torch.clamp(r_t, min=1e-12), validate_args=False).log_prob(x).sum()

    def label(self) -> str:
        return f"Exponential({self.rate})"


@dataclass(frozen=True)
class Beta(Prior):
    concentration1: ParamArg = 2.0
    concentration0: ParamArg = 2.0
    dist_name: str = "beta"
    bijector: str = "logit"

    def arg_refs(self) -> List[str]:
        return [v for v in (self.concentration1, self.concentration0) if isinstance(v, str)]

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.concentration1, env, device), _resolve_arg(self.concentration0, env, device)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        a_t, b_t = self.p_args(env, x.device)
        x_s = torch.clamp(x, 1e-12, 1.0 - 1e-12)
        return D.Beta(torch.clamp(a_t, min=1e-12), torch.clamp(b_t, min=1e-12), validate_args=False).log_prob(x_s).sum()

    def label(self) -> str:
        return f"Beta({self.concentration1}, {self.concentration0})"


@dataclass(frozen=True)
class Uniform(Prior):
    low: ParamArg = 0.0
    high: ParamArg = 1.0
    dist_name: str = "uniform"
    bijector: str = "interval"

    def arg_refs(self) -> List[str]:
        return [v for v in (self.low, self.high) if isinstance(v, str)]

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.low, env, device), _resolve_arg(self.high, env, device)]

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        lo_t, hi_t = self.p_args(env, x.device)
        return (-torch.log(torch.clamp(hi_t - lo_t, min=1e-15)) * x.numel())

    def label(self) -> str:
        return f"Uniform({self.low}, {self.high})"


@dataclass(frozen=True)
class Dirichlet(Prior):
    concentration: ParamArg = 1.0
    dist_name: str = "dirichlet"
    bijector: str = "simplex"

    def arg_refs(self) -> List[str]:
        return [self.concentration] if isinstance(self.concentration, str) else []

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.concentration, env, device)]

    def unc_dim(self, shape: Tuple[int, ...]) -> int:
        return max(1, int(math.prod(shape)) - 1)

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        (alpha_t,) = self.p_args(env, x.device)
        if alpha_t.ndim == 0:
            alpha_t = alpha_t.expand_as(x)
        return D.Dirichlet(torch.clamp(alpha_t, min=1e-12), validate_args=False).log_prob(torch.clamp(x, 1e-15, 1.0)).sum()

    def label(self) -> str:
        return "Dirichlet(...)"


@dataclass(frozen=True)
class LKJCorr(Prior):
    eta: ParamArg = 1.0
    dist_name: str = "lkj_corr"
    bijector: str = "corr"

    def arg_refs(self) -> List[str]:
        return [self.eta] if isinstance(self.eta, str) else []

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.eta, env, device)]

    def unc_dim(self, shape: Tuple[int, ...]) -> int:
        d = shape[0] if shape else 1
        return d * (d - 1) // 2

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        (eta_t,) = self.p_args(env, x.device)
        L = aux_chol if aux_chol is not None else torch.linalg.cholesky(x)
        return D.LKJCholesky(L.shape[0], eta_t).log_prob(L)

    def label(self) -> str:
        return f"LKJCorr({self.eta})"


@dataclass(frozen=True)
class InvWishart(Prior):
    df: ParamArg = 3.0
    scale: ParamArg = 1.0
    dist_name: str = "inv_wishart"
    bijector: str = "cov"

    def arg_refs(self) -> List[str]:
        return [v for v in (self.df, self.scale) if isinstance(v, str)]

    def p_args(self, env: Optional[Dict[str, torch.Tensor]], device: torch.device) -> List[torch.Tensor]:
        return [_resolve_arg(self.df, env, device), _resolve_arg(self.scale, env, device)]

    def unc_dim(self, shape: Tuple[int, ...]) -> int:
        d = shape[0] if shape else 1
        return d * (d + 1) // 2

    def log_prob(self, x: torch.Tensor, env: Optional[Dict[str, torch.Tensor]] = None, aux_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
        df_t, psi_t = self.p_args(env, x.device)
        if psi_t.ndim == 0:
            psi_t = psi_t * torch.eye(x.shape[0], dtype=torch.float64, device=x.device)
        return log_prior_block(x, torch.tensor(0.0, dtype=torch.float64, device=x.device), "inv_wishart", [df_t, psi_t], aux_chol=aux_chol)

    def label(self) -> str:
        return f"InvWishart({self.df})"


# ---------------------------------------------------------------------------
# Internal Spec Containers for Model
# ---------------------------------------------------------------------------

@dataclass
class _BlockSpec:
    name: str
    layer: str  # "layer3_h" or "layer2_u"
    prior: Prior
    shape: Tuple[int, ...]
    ordered: bool = False
    ordered_axis: int = 1
    unc_dim: int = 1
    nat_dim: int = 1


@dataclass
class _LatentSpec:
    name: str
    prior: Prior
    shape: Tuple[int, ...]
    n_cols: int


@dataclass
class _DiscreteLatentSpec:
    name: str
    states: torch.Tensor  # float64 [C] or [C, K]
    n_states: int
    n_cols: int
    is_1d: bool
    log_prior_fn: Optional[Callable[..., torch.Tensor]] = None
    log_prior_nargs: int = 1


@dataclass
class _ModuleSpec:
    name: str
    module: torch.nn.Module
    prior_sd: ParamArg
    param_specs: List[Tuple[str, Tuple[int, ...], int]]  # (param_name, shape, numel)
    total_params: int


# ---------------------------------------------------------------------------
# GGN-Laplace & Linearized Predictive Helpers
# ---------------------------------------------------------------------------

def _jacobian(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """
    Compute exact float64 Jacobian d(fn(x))/dx of shape `(*out_shape, x.numel())`.

    Uses pure reverse-mode AD throughout (avoiding PyTorch `jacfwd` JIT-script JVP
    decompositions): `torch.func.jacrev` when `out_numel <= in_numel`, and the exact
    double-VJP trick (one forward+backward pass + `q` linear backward passes) when
    `out_numel > in_numel`.
    """
    x_det = x.detach().reshape(-1)
    in_numel = int(x_det.numel())
    with torch.no_grad():
        y0 = fn(x_det)
    out_numel = int(y0.numel())
    if in_numel == 0:
        return torch.zeros((*y0.shape, 0), dtype=torch.float64, device=x_det.device)
    if out_numel <= in_numel:
        return torch.func.jacrev(fn)(x_det).detach()

    # Exact reverse-mode JVP via double-VJP: g = J^T w => d(g_k)/dw = J[:, k]
    x_v = x_det.clone().requires_grad_(True)
    y = fn(x_v)
    w = torch.zeros_like(y, requires_grad=True)
    g_tuple = torch.autograd.grad(y, x_v, grad_outputs=w, create_graph=True, allow_unused=True)
    g = g_tuple[0]
    if g is None:
        return torch.zeros((*y.shape, in_numel), dtype=torch.float64, device=x_det.device)
    cols: List[torch.Tensor] = []
    for k in range(in_numel):
        ck = torch.autograd.grad(g[k], w, retain_graph=(k + 1 < in_numel), allow_unused=True)[0]
        cols.append(torch.zeros_like(y) if ck is None else ck.detach())
    return torch.stack(cols, dim=-1).detach()


def _cov_from_rcm_cholesky(L_perm: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Recover dense inverse precision Sigma = H^{-1} from RCM Cholesky factor."""
    q = L_perm.shape[0]
    if q == 0:
        return np.zeros((0, 0), dtype=np.float64)
    Linv = linalg.solve_triangular(L_perm, np.eye(q, dtype=np.float64), lower=True)
    V_perm = Linv.T @ Linv
    V = np.empty_like(V_perm)
    V[np.ix_(perm, perm)] = V_perm
    return 0.5 * (V + V.T)


def _unit_chunks(n_units: int, chunk_size: int) -> List[Tuple[int, int]]:
    """Partition `0..n_units` into half-open slices `[i0, i1)` of size at most `chunk_size`."""
    b = max(1, int(chunk_size))
    return [(i0, min(i0 + b, n_units)) for i0 in range(0, n_units, b)]


def _build_sym_adj(q: int, rows: np.ndarray, cols: np.ndarray) -> List[set[int]]:
    """Build symmetric adjacency sets (always including self-loops) on `0..q-1`."""
    adj: List[set[int]] = [{i} for i in range(q)]
    for r, c in zip(rows, cols):
        ri, ci = int(r), int(c)
        if 0 <= ri < q and 0 <= ci < q:
            adj[ri].add(ci)
            adj[ci].add(ri)
    return adj


def _rcm_cholesky_dense_factor(
    H: np.ndarray,
    min_eig: float = 1e-6,
) -> Tuple[Dict[str, Any], float, float, float]:
    """Dense RCM Cholesky returning `(factor_dict, logdet, damping_added, min_eig_raw)`."""
    q = H.shape[0]
    if q == 0:
        return {"kind": "dense", "L_perm": np.zeros((0, 0), dtype=np.float64), "perm": np.zeros(0, dtype=np.int64)}, 0.0, 0.0, 0.0
    H_sym = 0.5 * (H + H.T)
    min_eig_raw = float(np.linalg.eigvalsh(H_sym)[0])
    L_perm, perm, logdet, damping = rcm_cholesky(H_sym, min_eig=min_eig, return_info=True)
    return {"kind": "dense", "L_perm": L_perm, "perm": perm}, float(logdet), float(damping), min_eig_raw


def _rcm_cholesky_sparse(
    H_sp: sparse.spmatrix,
    min_eig: float = 1e-6,
) -> Tuple[Dict[str, Any], float, float, float]:
    """
    Sparse RCM banded Cholesky on a symmetric `scipy.sparse` matrix (zero dense `eigh`
    and zero dense `q x q` allocation when banded Cholesky succeeds).

    Returns `(factor_dict, logdet, damping_added, min_eig_est)`.
    """
    q = int(H_sp.shape[0])
    if q == 0:
        return {"kind": "banded", "L_banded": np.zeros((1, 0), dtype=np.float64), "bw": 0, "perm": np.zeros(0, dtype=np.int64)}, 0.0, 0.0, 0.0

    H_sym = (0.5 * (H_sp + H_sp.T)).tocsc()
    H_sym.eliminate_zeros()
    perm = reverse_cuthill_mckee(H_sym, symmetric_mode=True).astype(np.int64)
    Hp_lo = sparse.tril(H_sym[perm, :][:, perm].tocsc(), format="coo")
    bw = int(np.max(Hp_lo.row - Hp_lo.col)) if Hp_lo.nnz > 0 else 0
    ab = np.zeros((bw + 1, q), dtype=np.float64)
    if Hp_lo.nnz > 0:
        ab[Hp_lo.row - Hp_lo.col, Hp_lo.col] = Hp_lo.data

    jitter = 0.0
    cb: Optional[np.ndarray] = None
    for _ in range(8):
        try:
            ab_try = ab if jitter == 0.0 else ab.copy()
            if jitter > 0.0:
                ab_try[0, :] += jitter
            cb = linalg.cholesky_banded(ab_try, lower=True)
            break
        except linalg.LinAlgError:
            jitter = min_eig if jitter == 0.0 else jitter * 10.0

    if cb is not None:
        logdet = 2.0 * float(np.sum(np.log(cb[0])))
        if jitter == 0.0:
            # Fast matrix-free inverse power iteration for lambda_min(H) using banded Cholesky
            v = np.random.default_rng(0).standard_normal(q)
            v /= max(float(np.linalg.norm(v)), 1e-30)
            lam_inv = 1.0
            for _ in range(20):
                w = linalg.cho_solve_banded((cb, True), v)
                nw = float(np.linalg.norm(w))
                if nw <= 1e-30 or not math.isfinite(nw):
                    break
                lam_inv = float(np.dot(v, w))
                v = w / nw
            min_eig_est = float(1.0 / max(lam_inv, 1e-30))
        else:
            min_eig_est = -float(jitter)
        factor = {"kind": "banded", "L_banded": cb, "bw": int(bw), "perm": perm}
        return factor, logdet, float(jitter), min_eig_est

    # Last-resort safety fallback for severely indefinite matrices
    return _rcm_cholesky_dense_factor(H_sym.toarray(), min_eig=min_eig)


def _sample_from_rcm_factor(
    factor: Dict[str, Any],
    mean: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw `[n_draws, q]` from N(mean, H^{-1}) via dense or banded RCM Cholesky solve."""
    q = len(mean)
    if q == 0:
        return np.zeros((n_draws, 0), dtype=np.float64)
    if factor["kind"] == "dense":
        return sample_from_rcm_cholesky(factor["L_perm"], factor["perm"], mean, n_draws, rng)
    cb = factor["L_banded"]
    bw = int(factor["bw"])
    perm = factor["perm"]
    ab_u = np.zeros((bw + 1, q), dtype=np.float64)
    for k in range(bw + 1):
        ab_u[bw - k, k:] = cb[k, : q - k]
    eps = rng.standard_normal((q, n_draws))
    delta_perm = linalg.solve_banded((0, bw), ab_u, eps)
    delta = np.empty_like(delta_perm)
    delta[perm, :] = delta_perm
    return mean[None, :] + delta.T


def _cov_from_rcm_factor(factor: Dict[str, Any]) -> np.ndarray:
    """Recover dense inverse precision Sigma = H^{-1} from a dense or banded RCM factor."""
    perm = factor["perm"]
    q = len(perm)
    if q == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if factor["kind"] == "dense":
        return _cov_from_rcm_cholesky(factor["L_perm"], perm)
    cb = factor["L_banded"]
    bw = int(factor["bw"])
    Linv = linalg.solve_banded((bw, 0), cb, np.eye(q, dtype=np.float64))
    V_perm = Linv.T @ Linv
    V = np.empty_like(V_perm)
    V[np.ix_(perm, perm)] = V_perm
    return 0.5 * (V + V.T)


def _quad_form_from_rcm_factor(factor: Dict[str, Any], J_2d: np.ndarray) -> np.ndarray:
    """Compute `diag(J_2d @ H^{-1} @ J_2d.T)` directly via lower-triangular RCM solve."""
    k_out, q = J_2d.shape
    if k_out == 0 or q == 0:
        return np.zeros(k_out, dtype=np.float64)
    perm = factor["perm"]
    rhs = np.ascontiguousarray(J_2d[:, perm].T, dtype=np.float64)  # [q, k_out]
    if factor["kind"] == "dense":
        sol = linalg.solve_triangular(factor["L_perm"], rhs, lower=True)
    else:
        sol = linalg.solve_banded((int(factor["bw"]), 0), factor["L_banded"], rhs)
    return np.sum(sol * sol, axis=0)


def ggn_bernoulli_logit(
    eta_fn: Callable[[torch.Tensor], torch.Tensor],
    u_hat: Union[np.ndarray, torch.Tensor],
    weights: Optional[Union[np.ndarray, torch.Tensor]] = None,
    prior_hess: Optional[Union[np.ndarray, torch.Tensor]] = None,
) -> np.ndarray:
    """
    Exact guaranteed-PSD Generalized Gauss-Newton matrix for Bernoulli-logit predictors:
        H_GGN = sum_m w_m * p_m * (1 - p_m) * J_m^T J_m + H_prior
    where p = sigmoid(eta(u_hat)) and J = d(eta)/du at u_hat.
    """
    u_t = torch.as_tensor(u_hat, dtype=torch.float64).detach().reshape(-1)
    q = int(u_t.numel())
    if q == 0:
        return np.zeros((0, 0), dtype=np.float64)
    with torch.no_grad():
        eta = eta_fn(u_t)
        p = torch.sigmoid(eta)
        w = p * (1.0 - p)
        if weights is not None:
            w_ext = torch.as_tensor(weights, dtype=torch.float64, device=u_t.device)
            while w_ext.ndim < w.ndim:
                w_ext = w_ext.unsqueeze(-1)
            w = w * w_ext
    J = _jacobian(eta_fn, u_t).reshape(-1, q)
    w_1d = w.reshape(-1)
    H = (J.T * w_1d.unsqueeze(0)) @ J
    H_np = H.detach().cpu().numpy()
    if prior_hess is not None:
        H_np = H_np + np.asarray(prior_hess, dtype=np.float64)
    return 0.5 * (H_np + H_np.T)


def ggn_marginal_score(
    unit_ll_fn: Callable[[torch.Tensor], torch.Tensor],
    u_hat: Union[np.ndarray, torch.Tensor],
    prior_hess: Optional[Union[np.ndarray, torch.Tensor]] = None,
) -> np.ndarray:
    """
    Guaranteed-PSD Marginal Score GGN / Empirical Fisher matrix:
        H_GGN = G^T G + H_prior,   G_{i,.} = grad_u l_i(u_hat)
    where `unit_ll_fn(u)` returns the per-unit marginalized log-likelihood vector [N].
    """
    u_t = torch.as_tensor(u_hat, dtype=torch.float64).detach().reshape(-1)
    q = int(u_t.numel())
    if q == 0:
        return np.zeros((0, 0), dtype=np.float64)
    G = _jacobian(unit_ll_fn, u_t)
    if G.ndim == 1:
        raise ValueError("ggn_marginal_score requires `unit_ll_fn` to return a 1D per-unit tensor of shape [N], got scalar.")
    G_2d = G.reshape(-1, q)
    H = G_2d.T @ G_2d
    H_np = H.detach().cpu().numpy()
    if prior_hess is not None:
        H_np = H_np + np.asarray(prior_hess, dtype=np.float64)
    return 0.5 * (H_np + H_np.T)


def linearized_probit_prob(
    eta_hat: Union[np.ndarray, torch.Tensor],
    J: Union[np.ndarray, torch.Tensor],
    Sigma: Union[np.ndarray, torch.Tensor],
) -> np.ndarray:
    """
    MacKay (1992) / Bishop (2006) linearized Laplace predictive probability for Bernoulli-logit:
        p_lin = sigmoid(eta_hat / sqrt(1 + (pi / 8) * diag(J Sigma J^T)))
    Exact sigmoid(eta_hat) when Sigma = 0; shrinks extreme logits under parameter uncertainty.
    """
    eta_np = eta_hat.detach().cpu().numpy() if isinstance(eta_hat, torch.Tensor) else np.asarray(eta_hat, dtype=np.float64)
    J_np = J.detach().cpu().numpy() if isinstance(J, torch.Tensor) else np.asarray(J, dtype=np.float64)
    S_np = Sigma.detach().cpu().numpy() if isinstance(Sigma, torch.Tensor) else np.asarray(Sigma, dtype=np.float64)
    var_eta = np.einsum("...a,ab,...b->...", J_np, S_np, J_np)
    var_eta = np.maximum(var_eta, 0.0)
    denom = np.sqrt(1.0 + (math.pi / 8.0) * var_eta)
    return special.expit(eta_np / denom)


# ---------------------------------------------------------------------------
# Native Pythonic + PyTorch nn.Module 3-Layer Model
# ---------------------------------------------------------------------------

class Model:
    """
    Native Pythonic + PyTorch `nn.Module` 3-layer Bayesian / GLLVAM model.

    Combines Layer 3 hyperparameters (`.hyper`), Layer 2 parameters (`.param`) and
    arbitrary `torch.nn.Module` networks (`.add_module` evaluated via `torch.func.functional_call`),
    and Layer 1 per-unit latents (`.latent`) with a user-supplied `@model.log_likelihood` function.
    """

    def __init__(self, n_units: int = 0, name: str = "pyjaba_model"):
        self.n_units = int(n_units)
        self.name = str(name)
        self._h_blocks: List[_BlockSpec] = []
        self._u_blocks: List[_BlockSpec] = []
        self._latents: List[_LatentSpec] = []
        self._disc_latent: Optional[_DiscreteLatentSpec] = None
        self._modules: List[_ModuleSpec] = []
        self._ll_fn: Optional[Callable[..., torch.Tensor]] = None
        self._ll_nargs: int = 3
        self._pred_fn: Optional[Callable[..., torch.Tensor]] = None
        self._pred_nargs: int = 3
        self._pred_family: Optional[str] = None
        self._pred_y: Optional[torch.Tensor] = None
        self._pred_mask: Optional[torch.Tensor] = None
        self._pred_sigma: Optional[ParamArg] = None
        self._extra_prior_fn: Optional[Callable[..., torch.Tensor]] = None
        self._extra_prior_nargs: int = 1
        self._ll_synth: bool = False
        self._names: set[str] = set()

    def _register_name(self, nm: str) -> None:
        if nm in self._names:
            raise ValueError(f"Duplicate symbol '{nm}' in Model '{self.name}'.")
        self._names.add(nm)

    def _norm_shape(self, shape: Union[int, Tuple[int, ...], List[int]]) -> Tuple[int, ...]:
        if isinstance(shape, int):
            return (int(shape),)
        return tuple(int(s) for s in shape)

    def hyper(self, name: str, prior: Prior, shape: Union[int, Tuple[int, ...]] = ()) -> "Model":
        """Register a Layer 3 hyperparameter integrated via outer AGHQ / Vehtari PSIS."""
        self._register_name(name)
        shp = self._norm_shape(shape)
        if isinstance(prior, (LKJCorr, InvWishart)) and len(shp) == 1:
            shp = (shp[0], shp[0])
        nat_dim = int(math.prod(shp)) if shp else 1
        unc_dim = prior.unc_dim(shp)
        self._h_blocks.append(_BlockSpec(name, "layer3_h", prior, shp, False, 1, unc_dim, nat_dim))
        return self

    def param(
        self,
        name: str,
        prior: Prior,
        shape: Union[int, Tuple[int, ...]] = (),
        ordered: bool = False,
        ordered_axis: int = 1,
    ) -> "Model":
        """Register a Layer 2 parameter block (Laplace-approximated via automatic colored sparse Hessian)."""
        self._register_name(name)
        shp = self._norm_shape(shape)
        if isinstance(prior, (LKJCorr, InvWishart)) and len(shp) == 1:
            shp = (shp[0], shp[0])
        nat_dim = int(math.prod(shp)) if shp else 1
        unc_dim = prior.unc_dim(shp) if not ordered else nat_dim
        self._u_blocks.append(_BlockSpec(name, "layer2_u", prior, shp, bool(ordered), int(ordered_axis), unc_dim, nat_dim))
        return self

    def latent(
        self,
        name: str,
        prior: Prior = Normal(0.0, 1.0),
        shape: Union[int, Tuple[int, ...]] = (),
    ) -> "Model":
        """Register a Layer 1 per-unit continuous latent variable marginalized via AGHQ / VI."""
        if not isinstance(prior, Normal):
            raise ValueError(
                f"Model.latent() currently supports only Normal priors (got {type(prior).__name__}); "
                "reparameterize your latent from Normal(0, 1) inside the log-likelihood callable."
            )
        if self._disc_latent is not None:
            raise ValueError("Cannot mix continuous .latent() and .discrete_latent() in the same pyjaba.Model.")
        self._register_name(name)
        if self.n_units <= 0:
            raise ValueError("Model.latent() requires n_units > 0 in Model(n_units=...).")
        shp = self._norm_shape(shape)
        n_cols = int(math.prod(shp)) if shp else 1
        self._latents.append(_LatentSpec(name, prior, shp, n_cols))
        return self

    def discrete_latent(
        self,
        name: str,
        states: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        log_prior_fn: Optional[Callable[..., torch.Tensor]] = None,
    ) -> "Model":
        """
        Register a Layer 1 per-unit discrete latent variable marginalized by exact enumeration.

        `states` is a 2D array/Tensor of shape `[C, K]` (e.g., all 2^K binary attribute profiles
        in {0, 1}^K) or a 1D array/Tensor `[C]` of class indices `0..C-1`.
        `log_prior_fn(params)` optionally returns log class weights of shape `[C]` (or `[N, C]`);
        defaults to uniform `-log(C)`.
        """
        if self._disc_latent is not None:
            raise ValueError("Only one discrete_latent() is supported per Model; pass the joint state table [C, K].")
        if len(self._latents) > 0:
            raise ValueError("Cannot mix .discrete_latent() and continuous .latent() in the same pyjaba.Model.")
        if self.n_units <= 0:
            raise ValueError("Model.discrete_latent() requires n_units > 0 in Model(n_units=...).")
        st_t = torch.as_tensor(states, dtype=torch.float64).detach().clone()
        if st_t.ndim not in (1, 2):
            raise ValueError(f"discrete_latent() `states` must be 1D [C] or 2D [C, K], got shape {tuple(st_t.shape)}.")
        if st_t.shape[0] < 2:
            raise ValueError(f"discrete_latent() requires at least 2 states, got {st_t.shape[0]}.")
        self._register_name(name)
        lp_nargs = 1
        if log_prior_fn is not None:
            sig = inspect.signature(log_prior_fn)
            lp_nargs = sum(
                1 for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
        is_1d = (st_t.ndim == 1)
        n_states = int(st_t.shape[0])
        n_cols = 1 if is_1d else int(st_t.shape[1])
        self._disc_latent = _DiscreteLatentSpec(
            name=name,
            states=st_t,
            n_states=n_states,
            n_cols=n_cols,
            is_1d=is_1d,
            log_prior_fn=log_prior_fn,
            log_prior_nargs=lp_nargs,
        )
        return self

    def add_module(
        self,
        name: str,
        nn_module: torch.nn.Module,
        prior_sd: ParamArg = 1.0,
    ) -> "Model":
        """
        Register any `torch.nn.Module` as Layer 2 parameters with an isotropic Gaussian weight prior
        `Normal(0, prior_sd)`, evaluated functionally via `torch.func.functional_call` in float64.
        """
        self._register_name(name)
        if not isinstance(nn_module, torch.nn.Module):
            raise TypeError(f"add_module() expects a torch.nn.Module, got {type(nn_module).__name__}.")
        mod_f64 = copy.deepcopy(nn_module).to(dtype=torch.float64)
        p_specs: List[Tuple[str, Tuple[int, ...], int]] = []
        tot = 0
        for p_name, p_tensor in mod_f64.named_parameters():
            shp = tuple(int(s) for s in p_tensor.shape)
            ne = int(p_tensor.numel())
            p_specs.append((p_name, shp, ne))
            tot += ne
        if tot == 0:
            raise ValueError(f"Module '{name}' has zero trainable parameters.")
        self._modules.append(_ModuleSpec(name, mod_f64, prior_sd, p_specs, tot))
        return self

    def log_likelihood(self, fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """Decorator registering `fn(params, latent, modules)` -> per-unit `[N, Q]` or scalar log-likelihood."""
        sig = inspect.signature(fn)
        n_pos = sum(
            1 for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        self._ll_fn = fn
        self._ll_nargs = n_pos
        return fn

    def predictor(
        self,
        fn: Optional[Callable[..., torch.Tensor]] = None,
        *,
        family: str = "bernoulli_logit",
        y: Optional[Union[np.ndarray, torch.Tensor]] = None,
        sigma: Optional[ParamArg] = None,
    ) -> Callable[..., Any]:
        """
        Decorator registering a predictor `eta = fn(params, latent, modules)` for exact
        Predictor-Space GGN-Laplace (`family="bernoulli_logit"` or `"normal"`).

        If `y` is supplied and no `@model.log_likelihood` is registered yet, the exact
        matching log-likelihood is automatically synthesized from `(family, y, sigma)`.
        """
        fam = str(family).lower()
        if fam not in ("bernoulli_logit", "normal"):
            raise ValueError(f"predictor() supports family='bernoulli_logit' or 'normal', got '{family}'.")

        def _register(pred_fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
            sig = inspect.signature(pred_fn)
            n_pos = sum(
                1 for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
            self._pred_fn = pred_fn
            self._pred_nargs = n_pos
            self._pred_family = fam
            self._pred_sigma = sigma
            if y is not None:
                y_t = torch.as_tensor(y, dtype=torch.float64).detach().clone()
                valid = ~torch.isnan(y_t)
                self._pred_y = torch.where(valid, y_t, torch.zeros_like(y_t))
                self._pred_mask = valid.to(dtype=torch.float64)
                if self._ll_fn is None:
                    def _synth_ll(params, latent, modules):
                        eta = self._call_pred(params, latent, modules)
                        dev = eta.device
                        y_c = self._pred_y.to(device=dev, dtype=torch.float64)
                        m_c = self._pred_mask.to(device=dev, dtype=torch.float64)
                        if (self.d_theta > 0 or self.n_states > 0) and eta.ndim == y_c.ndim + 1:
                            y_b = y_c.unsqueeze(1)
                            m_b = m_c.unsqueeze(1)
                        else:
                            y_b = y_c
                            m_b = m_c
                        if fam == "bernoulli_logit":
                            ll = bernoulli_logit_loglik(y_b, eta) * m_b
                        else:
                            sd_t = _resolve_arg(sigma if sigma is not None else 1.0, params, dev)
                            ll = normal_loglik(y_b, eta, sd_t) * m_b
                        if self.d_theta > 0 or self.n_states > 0:
                            while ll.ndim > 2:
                                ll = ll.sum(dim=-1)
                            return ll
                        if self.n_units > 0:
                            while ll.ndim > 1:
                                ll = ll.sum(dim=-1)
                            return ll
                        return ll
                    self._ll_fn = _synth_ll
                    self._ll_nargs = 3
                    self._ll_synth = True
            return pred_fn

        if fn is not None:
            return _register(fn)
        return _register

    def log_prior(self, fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """Optional decorator adding a custom joint log-prior term `fn(params)` or `fn(params, modules)`."""
        sig = inspect.signature(fn)
        n_pos = sum(
            1 for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        self._extra_prior_fn = fn
        self._extra_prior_nargs = n_pos
        return fn

    # --- Dimensions & Parameter Names ---

    @property
    def dim_h(self) -> int:
        return sum(b.unc_dim for b in self._h_blocks)

    @property
    def q_u(self) -> int:
        return sum(b.unc_dim for b in self._u_blocks) + sum(m.total_params for m in self._modules)

    @property
    def d_theta(self) -> int:
        return sum(l.n_cols for l in self._latents)

    @property
    def n_states(self) -> int:
        return self._disc_latent.n_states if self._disc_latent is not None else 0

    def _build_par_names(self) -> List[str]:
        names: List[str] = []
        for blk in self._h_blocks + self._u_blocks:
            if blk.nat_dim == 1 and len(blk.shape) <= 1:
                names.append(blk.name)
            elif len(blk.shape) == 1:
                names.extend(f"{blk.name}[{i}]" for i in range(1, blk.nat_dim + 1))
            else:
                for flat_idx in range(blk.nat_dim):
                    coords = np.unravel_index(flat_idx, blk.shape, order="F")
                    names.append(f"{blk.name}[{','.join(str(c + 1) for c in coords)}]")
        for ms in self._modules:
            for p_name, _, ne in ms.param_specs:
                if ne == 1:
                    names.append(f"{ms.name}.{p_name}")
                else:
                    names.extend(f"{ms.name}.{p_name}[{i}]" for i in range(1, ne + 1))
        return names

    # --- Internal Unpacking & Evaluation ---

    def _unpack_env(
        self,
        u_t: torch.Tensor,
        h_t: torch.Tensor,
        device: torch.device,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Callable[..., torch.Tensor]], torch.Tensor, torch.Tensor]:
        params: Dict[str, torch.Tensor] = {}
        lp_h = torch.tensor(0.0, dtype=torch.float64, device=device)
        lp_u = torch.tensor(0.0, dtype=torch.float64, device=device)

        off = 0
        for blk in self._h_blocks:
            unc = h_t[off : off + blk.unc_dim]
            off += blk.unc_dim
            p_args = blk.prior.p_args(params, device)
            blk_dict = {"bijector": blk.prior.bijector, "ordered_axis": None, "fix_vals": None}
            nat, lj, aux_chol, _ = biject_block(unc, blk_dict, blk.shape, p_args)
            params[blk.name] = nat
            lp_h = lp_h + blk.prior.log_prob(nat, env=params, aux_chol=aux_chol) + lj

        off = 0
        for blk in self._u_blocks:
            unc = u_t[off : off + blk.unc_dim]
            off += blk.unc_dim
            p_args = blk.prior.p_args(params, device) if blk.prior.bijector == "interval" else []
            blk_dict = {
                "bijector": blk.prior.bijector,
                "ordered_axis": blk.ordered_axis if blk.ordered else None,
                "fix_vals": None,
            }
            nat, lj, aux_chol, _ = biject_block(unc, blk_dict, blk.shape, p_args)
            params[blk.name] = nat
            lp_u = lp_u + blk.prior.log_prob(nat, env=params, aux_chol=aux_chol) + lj

        modules: Dict[str, Callable[..., torch.Tensor]] = {}
        for ms in self._modules:
            w_flat = u_t[off : off + ms.total_params]
            off += ms.total_params
            sd_t = torch.clamp(_resolve_arg(ms.prior_sd, params, device), min=1e-12)
            lp_u = lp_u + D.Normal(
                torch.tensor(0.0, dtype=torch.float64, device=device), sd_t, validate_args=False
            ).log_prob(w_flat).sum()

            p_dict: Dict[str, torch.Tensor] = {}
            p_off = 0
            for p_name, p_shp, ne in ms.param_specs:
                p_dict[p_name] = w_flat[p_off : p_off + ne].reshape(p_shp)
                p_off += ne

            first_p = next(ms.module.parameters(), None)
            if first_p is not None and (first_p.device != device or first_p.dtype != torch.float64):
                ms.module.to(device=device, dtype=torch.float64)
            mod_ref = ms.module

            def _make_fn(m_obj: torch.nn.Module, pd: Dict[str, torch.Tensor]):
                def _call(*args: Any, **kwargs: Any) -> torch.Tensor:
                    f64_args = tuple(
                        a.to(dtype=torch.float64, device=device) if isinstance(a, torch.Tensor) else a
                        for a in args
                    )
                    f64_kw = {
                        k: (v.to(dtype=torch.float64, device=device) if isinstance(v, torch.Tensor) else v)
                        for k, v in kwargs.items()
                    }
                    return torch.func.functional_call(m_obj, pd, f64_args, f64_kw)
                return _call

            modules[ms.name] = _make_fn(mod_ref, p_dict)

        if self._extra_prior_fn is not None:
            if self._extra_prior_nargs <= 1:
                lp_u = lp_u + self._extra_prior_fn(params)
            else:
                lp_u = lp_u + self._extra_prior_fn(params, modules)

        return params, modules, lp_u, lp_h

    def _call_ll(
        self,
        params: Dict[str, torch.Tensor],
        latent_dict: Dict[str, torch.Tensor],
        modules: Dict[str, Callable[..., torch.Tensor]],
    ) -> torch.Tensor:
        if self._ll_fn is None:
            raise RuntimeError("No log-likelihood registered. Decorate a function with `@model.log_likelihood` or `@model.predictor(y=...)`.")
        if self._ll_nargs <= 1:
            return self._ll_fn(params)
        if self._ll_nargs == 2:
            return self._ll_fn(params, latent_dict)
        return self._ll_fn(params, latent_dict, modules)

    def _call_pred(
        self,
        params: Dict[str, torch.Tensor],
        latent_dict: Dict[str, torch.Tensor],
        modules: Dict[str, Callable[..., torch.Tensor]],
    ) -> torch.Tensor:
        if self._pred_fn is None:
            raise RuntimeError("No predictor registered. Decorate a function with `@model.predictor`.")
        if self._pred_nargs <= 1:
            return self._pred_fn(params)
        if self._pred_nargs == 2:
            return self._pred_fn(params, latent_dict)
        return self._pred_fn(params, latent_dict, modules)

    def _build_disc_latents(self, device: torch.device) -> Dict[str, torch.Tensor]:
        assert self._disc_latent is not None
        st = self._disc_latent.states.to(device=device, dtype=torch.float64)
        if self._disc_latent.is_1d:
            val = st.unsqueeze(0).expand(self.n_units, -1)
        else:
            val = st.unsqueeze(0).expand(self.n_units, -1, -1)
        return {self._disc_latent.name: val}

    def _eval_disc_log_prior(
        self,
        params: Dict[str, torch.Tensor],
        modules: Dict[str, Callable[..., torch.Tensor]],
        device: torch.device,
    ) -> torch.Tensor:
        assert self._disc_latent is not None
        C = self._disc_latent.n_states
        if self._disc_latent.log_prior_fn is None:
            return torch.full((C,), -math.log(float(C)), dtype=torch.float64, device=device)
        if self._disc_latent.log_prior_nargs <= 1:
            raw = self._disc_latent.log_prior_fn(params)
        else:
            raw = self._disc_latent.log_prior_fn(params, modules)
        raw = raw.to(device=device, dtype=torch.float64)
        return F.log_softmax(raw, dim=-1)

    def _eval_prior_hess_u(
        self,
        u_t: torch.Tensor,
        h_t: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        if self.q_u == 0:
            return torch.zeros((0, 0), dtype=torch.float64, device=device)
        h_det = h_t.detach()

        def neg_lp_u(u_v: torch.Tensor) -> torch.Tensor:
            _, _, lp_u, _ = self._unpack_env(u_v, h_det, device)
            return -lp_u

        try:
            H_p = torch.func.jacrev(torch.func.jacrev(neg_lp_u))(u_t.detach()).detach()
        except (NotImplementedError, RuntimeError):
            H_p = torch.autograd.functional.hessian(neg_lp_u, u_t.detach()).detach()
        return 0.5 * (H_p + H_p.T)

    def _eval_ggn_u(
        self,
        u_vec: np.ndarray,
        h_vec: np.ndarray,
        Z_t: Optional[torch.Tensor],
        lw_adj_t: Optional[torch.Tensor],
        z_ref: Optional[torch.Tensor],
        device: torch.device,
        frozen: Optional[Dict[str, Any]] = None,
        unit_chunk_size: int = 256,
    ) -> Tuple[np.ndarray, str]:
        """
        Evaluate guaranteed-PSD GGN curvature matrix for Layer 2 parameters `u`:
          - Mode 1 (Predictor-Space GGN): when `@model.predictor` is registered
          - Mode 2 (Marginal Score GGN / Empirical Fisher): G^T G + H_prior for any `@model.log_likelihood`
        Returns `(H_ggn_np, curvature_detail)`.
        """
        if self.q_u == 0:
            return np.zeros((0, 0), dtype=np.float64), "empty"

        u_t = torch.as_tensor(u_vec, dtype=torch.float64, device=device).detach()
        h_t = torch.as_tensor(h_vec, dtype=torch.float64, device=device).detach()
        H_prior = self._eval_prior_hess_u(u_t, h_t, device)

        if self._pred_fn is not None:
            fr = frozen if frozen is not None else self._frozen_layer1(u_t, h_t, Z_t, lw_adj_t, z_ref, device)
            H_data = self._predictor_ggn_data(u_t, h_t, fr, device, unit_chunk_size=unit_chunk_size)
            H_tot = H_data + H_prior
            H_np = H_tot.detach().cpu().numpy()
            return 0.5 * (H_np + H_np.T), "predictor_ggn"

        return self._marginal_score_ggn_u(
            u_t, h_t, H_prior, Z_t, lw_adj_t, z_ref, device, unit_chunk_size=unit_chunk_size
        )

    def _frozen_layer1(
        self,
        u_t: torch.Tensor,
        h_t: torch.Tensor,
        Z_t: Optional[torch.Tensor],
        lw_adj_t: Optional[torch.Tensor],
        z_ref: Optional[torch.Tensor],
        device: torch.device,
        newton_steps: int = 4,
    ) -> Dict[str, Any]:
        """
        Freeze the Layer 1 quadrature / enumeration at `u_t` and return a dict with:
          - `lj_of_u(u) -> [N, Q]`: complete-data log joint log p(y_i, z_q | u) per unit and node,
            including the log quadrature weights (AGHQ) or the log class prior (discrete Layer 1),
            evaluated on the frozen nodes so that `logsumexp(lj_of_u(u), 1)` is the per-unit
            marginal log-likelihood used by `cvb()`;
          - `latents_of(params) -> latent dict` on the frozen nodes (for the predictor);
          - `r_w [N, Q]`: posterior node weights r_iq at `u_t` (None if there is no Layer 1).
        """
        params_det, modules_det, _, _ = self._unpack_env(u_t, h_t, device)
        if self.d_theta > 0:
            if Z_t is None or lw_adj_t is None:
                raise RuntimeError(f"GGN-Laplace quadrature requires d_theta <= 3 (got {self.d_theta}).")
            z_hat, S_z = self._solve_unit_modes(params_det, modules_det, device, z_init=z_ref, newton_steps=newton_steps)
            with torch.no_grad():
                log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
                z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, Z_t)
                lw_const = lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)

            def lj_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_v, m_v, _, _ = self._unpack_env(u_v, h_t, device)
                return self._unit_log_joint(z_grid, p_v, m_v, device) + lw_const

            def latents_of(p_v: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
                return self._build_latents(z_grid, p_v, device)

        elif self.n_states > 0:
            lat_disc = self._build_disc_latents(device)

            def lj_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_v, m_v, _, _ = self._unpack_env(u_v, h_t, device)
                ll_ic = self._call_ll(p_v, lat_disc, m_v)
                while ll_ic.ndim > 2:
                    ll_ic = ll_ic.sum(dim=-1)
                log_pi = self._eval_disc_log_prior(p_v, m_v, device)
                if log_pi.ndim == 1:
                    log_pi = log_pi.unsqueeze(0)
                return ll_ic + log_pi

            def latents_of(p_v: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
                return lat_disc

        else:
            def lj_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_v, m_v, _, _ = self._unpack_env(u_v, h_t, device)
                ll_raw = self._call_ll(p_v, {}, m_v)
                if ll_raw.ndim == 0:
                    raise ValueError(
                        "This curvature requires @model.log_likelihood to return a per-unit 1D tensor of shape [N]."
                    )
                if ll_raw.ndim > 1:
                    ll_raw = ll_raw.reshape(ll_raw.shape[0], -1).sum(dim=-1)
                return ll_raw.unsqueeze(1)

            def latents_of(p_v: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
                return {}

        r_w: Optional[torch.Tensor] = None
        if self.d_theta > 0 or self.n_states > 0:
            with torch.no_grad():
                r_w = torch.softmax(lj_of_u(u_t.detach()), dim=1)
        return {
            "lj_of_u": lj_of_u,
            "latents_of": latents_of,
            "r_w": r_w,
            "Z_t": Z_t,
            "lw_adj_t": lw_adj_t,
            "device": device,
        }

    def _predictor_ggn_weights(
        self,
        eta_val: torch.Tensor,
        params_det: Dict[str, torch.Tensor],
        r_w: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[torch.Tensor, bool]:
        """
        Compute complete-data GGN weight tensor `W` matching `eta_val.shape`, plus
        `is_shared_eta` (True when `eta_val` broadcasts across all N units as `[1, Q, ...]` or `[Q, ...]`).
        """
        with torch.no_grad():
            if self._pred_family == "bernoulli_logit":
                p_val = torch.sigmoid(eta_val)
                W = p_val * (1.0 - p_val)
            else:
                sd_t = torch.clamp(
                    _resolve_arg(self._pred_sigma if self._pred_sigma is not None else 1.0, params_det, device),
                    min=1e-12,
                )
                W = torch.ones_like(eta_val) / (sd_t ** 2)

            mask_b = None
            if self._pred_mask is not None:
                mask_b = self._pred_mask.to(device=device, dtype=torch.float64)
                if (self.d_theta > 0 or self.n_states > 0) and eta_val.ndim == mask_b.ndim + 1:
                    mask_b = mask_b.unsqueeze(1)

            is_shared_eta = False
            if r_w is not None:
                if eta_val.shape[0] == self.n_units and eta_val.ndim >= 2 and eta_val.shape[1] == r_w.shape[1]:
                    if mask_b is not None:
                        W = W * mask_b
                    rw_b = r_w
                    while rw_b.ndim < eta_val.ndim:
                        rw_b = rw_b.unsqueeze(-1)
                    W = W * rw_b
                elif eta_val.shape[0] == 1 and eta_val.ndim >= 2 and eta_val.shape[1] == r_w.shape[1]:
                    is_shared_eta = True
                    if self._pred_mask is not None:
                        m_raw = self._pred_mask.to(device=device, dtype=torch.float64)
                        rw_m = r_w
                        while rw_m.ndim < m_raw.ndim + 1:
                            rw_m = rw_m.unsqueeze(-1)
                        R_sum = (rw_m * m_raw.unsqueeze(1)).sum(dim=0, keepdim=True)
                    else:
                        R_sum = r_w.sum(dim=0, keepdim=True)
                        while R_sum.ndim < eta_val.ndim:
                            R_sum = R_sum.unsqueeze(-1)
                    W = W * R_sum
                elif eta_val.shape[0] == r_w.shape[1]:
                    is_shared_eta = True
                    if self._pred_mask is not None:
                        m_raw = self._pred_mask.to(device=device, dtype=torch.float64)
                        rw_m = r_w
                        while rw_m.ndim < m_raw.ndim + 1:
                            rw_m = rw_m.unsqueeze(-1)
                        R_sum = (rw_m * m_raw.unsqueeze(1)).sum(dim=0)
                    else:
                        R_sum = r_w.sum(dim=0)
                        while R_sum.ndim < eta_val.ndim:
                            R_sum = R_sum.unsqueeze(-1)
                    W = W * R_sum
            elif mask_b is not None:
                W = W * mask_b
        return W, is_shared_eta

    def _predictor_ggn_data(
        self,
        u_t: torch.Tensor,
        h_t: torch.Tensor,
        fr: Dict[str, Any],
        device: torch.device,
        unit_chunk_size: int = 256,
    ) -> torch.Tensor:
        """
        Complete-data Predictor-Space GGN (likelihood part, no prior):
            H_comp = sum_i sum_q r_iq J_iq^T W_iq J_iq  (+ categorical class-prior Fisher term)
        on the frozen Layer 1 nodes `fr` (see `_frozen_layer1`).

        Uses the fast shared-eta path when `eta` broadcasts across all N units (`[1, Q, J]`
        or `[Q, J]`), and chunked unit accumulation (`unit_chunk_size`) otherwise so peak
        memory stays O(B * Q * J * q_u + q_u^2).
        """
        params_det, _, _, _ = self._unpack_env(u_t, h_t, device)
        r_w: Optional[torch.Tensor] = fr["r_w"]
        latents_of = fr["latents_of"]

        def eta_of_u(u_v: torch.Tensor) -> torch.Tensor:
            p_v, m_v, _, _ = self._unpack_env(u_v, h_t, device)
            return self._call_pred(p_v, latents_of(p_v), m_v)

        with torch.no_grad():
            eta_val = eta_of_u(u_t)
        W, is_shared_eta = self._predictor_ggn_weights(eta_val, params_det, r_w, device)

        n_axis0 = int(eta_val.shape[0]) if eta_val.ndim >= 1 else 0
        use_chunking = (
            (not is_shared_eta)
            and self.n_units > 0
            and n_axis0 == self.n_units
            and self.n_units > max(1, int(unit_chunk_size))
        )
        if use_chunking:
            H_data = torch.zeros((self.q_u, self.q_u), dtype=torch.float64, device=device)
            for i0, i1 in _unit_chunks(self.n_units, unit_chunk_size):
                J_c = _jacobian(lambda uv, _i0=i0, _i1=i1: eta_of_u(uv)[_i0:_i1], u_t).reshape(-1, self.q_u)
                w_c = W[i0:i1].reshape(-1)
                H_data = H_data + (J_c.T * w_c.unsqueeze(0)) @ J_c
        else:
            J = _jacobian(eta_of_u, u_t).reshape(-1, self.q_u)
            w_1d = W.reshape(-1)
            H_data = (J.T * w_1d.unsqueeze(0)) @ J

        # If discrete class prior depends on u, add exact categorical Fisher information
        if self.n_states > 0 and self._disc_latent is not None and self._disc_latent.log_prior_fn is not None:
            def log_pi_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_v, m_v, _, _ = self._unpack_env(u_v, h_t, device)
                return self._eval_disc_log_prior(p_v, m_v, device)

            with torch.no_grad():
                lp_val = log_pi_of_u(u_t)
                pi_val = torch.exp(lp_val)
                w_pi = pi_val * float(self.n_units) if lp_val.ndim == 1 else pi_val
            J_pi = _jacobian(log_pi_of_u, u_t).reshape(-1, self.q_u)
            H_data = H_data + (J_pi.T * w_pi.reshape(-1).unsqueeze(0)) @ J_pi

        return 0.5 * (H_data + H_data.T)

    def _louis_parts(
        self,
        u_vec: np.ndarray,
        h_vec: np.ndarray,
        Z_t: Optional[torch.Tensor],
        lw_adj_t: Optional[torch.Tensor],
        z_ref: Optional[torch.Tensor],
        device: torch.device,
        newton_steps: int = 4,
        unit_chunk_size: int = 256,
    ) -> Dict[str, Any]:
        """
        Louis (1982) decomposition of the marginal-likelihood curvature on frozen Layer 1 nodes:
          - H_comp = complete-data predictor GGN  sum_i sum_q r_iq J_iq^T W_iq J_iq (+ class-prior Fisher)
          - I_miss = sum_i [ sum_q r_iq s_iq s_iq^T - g_i g_i^T ]  (missing information, PSD)
          - scores = g_i = sum_q r_iq s_iq  ([N, q_u], marginal per-unit scores)
        Accumulates across unit chunks of size `unit_chunk_size` so peak memory stays O(B * Q * q_u + q_u^2).
        """
        if self._pred_fn is None:
            raise ValueError("curvature='louis_ggn' requires a registered @model.predictor (for the complete-data GGN).")
        u_t = torch.as_tensor(u_vec, dtype=torch.float64, device=device).detach()
        h_t = torch.as_tensor(h_vec, dtype=torch.float64, device=device).detach()
        H_prior = self._eval_prior_hess_u(u_t, h_t, device)
        fr = self._frozen_layer1(u_t, h_t, Z_t, lw_adj_t, z_ref, device, newton_steps=newton_steps)
        H_comp = self._predictor_ggn_data(u_t, h_t, fr, device, unit_chunk_size=unit_chunk_size)
        q = self.q_u
        r_w = fr["r_w"]
        lj_fn = fr["lj_of_u"]
        if r_w is None:
            I_miss = torch.zeros((q, q), dtype=torch.float64, device=device)
            with torch.no_grad():
                n_u = int(lj_fn(u_t).shape[0])
            chunks = _unit_chunks(n_u, unit_chunk_size)
            if len(chunks) <= 1:
                G = _jacobian(lambda uv: lj_fn(uv).squeeze(1), u_t).reshape(-1, q)
            else:
                g_list = [
                    _jacobian(lambda uv, _i0=i0, _i1=i1: lj_fn(uv)[_i0:_i1, 0], u_t).reshape(-1, q)
                    for i0, i1 in chunks
                ]
                G = torch.cat(g_list, dim=0)
        else:
            n_u, n_q = int(r_w.shape[0]), int(r_w.shape[1])
            I_miss = torch.zeros((q, q), dtype=torch.float64, device=device)
            chunks = _unit_chunks(n_u, unit_chunk_size)
            g_list: List[torch.Tensor] = []
            for i0, i1 in chunks:
                b = i1 - i0
                if len(chunks) == 1:
                    S_c = _jacobian(lj_fn, u_t).reshape(b, n_q, q)
                else:
                    S_c = _jacobian(lambda uv, _i0=i0, _i1=i1: lj_fn(uv)[_i0:_i1], u_t).reshape(b, n_q, q)
                r_c = r_w[i0:i1]
                G_c = torch.einsum("nq,nqa->na", r_c, S_c)
                S_cent = S_c - G_c.unsqueeze(1)
                I_miss = I_miss + torch.einsum("nq,nqa,nqb->ab", r_c, S_cent, S_cent)
                g_list.append(G_c)
            I_miss = 0.5 * (I_miss + I_miss.T)
            G = torch.cat(g_list, dim=0) if len(g_list) > 1 else (g_list[0] if g_list else torch.zeros((0, q), dtype=torch.float64, device=device))
        return {
            "H_comp": H_comp.detach().cpu().numpy(),
            "I_miss": I_miss.detach().cpu().numpy(),
            "scores": G.detach().cpu().numpy(),
            "H_prior": H_prior.detach().cpu().numpy(),
            "frozen": fr,
        }

    @staticmethod
    def _louis_auto_gamma(H_comp: np.ndarray, I_miss: np.ndarray, H_prior: np.ndarray) -> Tuple[float, float, str]:
        """
        gamma* = min(1, (1 - 1e-6) / lambda_max(A^{-1/2} I_miss A^{-1/2})) with A = H_comp, or
        A = H_comp + H_prior when H_comp is (near) singular. Returns (gamma, lambda_max, whitening).
        """
        A = 0.5 * (H_comp + H_comp.T)
        whiten = "H_comp"
        ev = np.linalg.eigvalsh(A)
        if ev.size == 0:
            return 1.0, 0.0, whiten
        if ev[0] <= 1e-8 * max(float(ev[-1]), 1e-300):
            A = 0.5 * ((H_comp + H_prior) + (H_comp + H_prior).T)
            whiten = "H_comp+H_prior"
        evA, VA = np.linalg.eigh(A)
        evA = np.maximum(evA, 1e-12 * max(float(evA[-1]), 1e-300))
        Wh = VA / np.sqrt(evA)[None, :]
        M = Wh.T @ I_miss @ Wh
        lam = float(np.linalg.eigvalsh(0.5 * (M + M.T))[-1])
        gamma = 1.0 if lam <= 0.0 else float(min(1.0, (1.0 - 1e-6) / lam))
        return gamma, lam, whiten

    def _simulate_pred_y(
        self,
        params: Dict[str, torch.Tensor],
        modules: Dict[str, Callable[..., torch.Tensor]],
        gen: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        """Draw one replicate dataset y* ~ p(y | u) (simulate Layer 1 latents, then outcomes)."""
        y_ref = self._pred_y.to(device=device, dtype=torch.float64)
        with torch.no_grad():
            if self.d_theta > 0:
                z = torch.randn((self.n_units, 1, self.d_theta), generator=gen, dtype=torch.float64).to(device)
                lat = self._build_latents(z, params, device)
            elif self.n_states > 0:
                dl = self._disc_latent
                log_pi = self._eval_disc_log_prior(params, modules, device)
                probs = torch.exp(log_pi)
                if probs.ndim == 1:
                    probs = probs.unsqueeze(0).expand(self.n_units, -1)
                cls = torch.multinomial(probs.cpu(), 1, replacement=True, generator=gen).squeeze(1).to(device)
                st = dl.states.to(device=device, dtype=torch.float64)[cls]
                lat = {dl.name: st.unsqueeze(1)}
            else:
                lat = {}
            eta = self._call_pred(params, lat, modules)
            if (self.d_theta > 0 or self.n_states > 0) and eta.ndim == y_ref.ndim + 1:
                eta = eta.squeeze(1)
            eta = eta.expand_as(y_ref)
            if self._pred_family == "bernoulli_logit":
                u_rand = torch.rand(eta.shape, generator=gen, dtype=torch.float64).to(device)
                y_new = (u_rand < torch.sigmoid(eta)).to(torch.float64)
            else:
                sd_t = torch.clamp(
                    _resolve_arg(self._pred_sigma if self._pred_sigma is not None else 1.0, params, device), min=1e-12
                )
                y_new = eta + sd_t * torch.randn(eta.shape, generator=gen, dtype=torch.float64).to(device)
            if self._pred_mask is not None:
                y_new = y_new * self._pred_mask.to(device=device, dtype=torch.float64)
        return y_new

    def _fisher_mc(
        self,
        u_vec: np.ndarray,
        h_vec: np.ndarray,
        Z_t: Optional[torch.Tensor],
        lw_adj_t: Optional[torch.Tensor],
        device: torch.device,
        n_draws: int = 32,
        seed: int = 1,
        unit_chunk_size: int = 256,
    ) -> np.ndarray:
        """
        Monte Carlo expected marginal Fisher information (likelihood part, PSD):
            I_mc = (1 / M) sum_m sum_i g_i(y*_m) g_i(y*_m)^T,   y*_m ~ p(y | u_hat)
        Accumulates across unit chunks of size `unit_chunk_size` (common random numbers via `seed`).
        """
        if self._pred_fn is None or self._pred_y is None or not self._ll_synth:
            raise ValueError(
                "curvature='fisher_mc' requires @model.predictor(family=..., y=...) with the synthesized "
                "log-likelihood (no custom @model.log_likelihood), so that replicate data can be simulated."
            )
        q = self.q_u
        u_t = torch.as_tensor(u_vec, dtype=torch.float64, device=device).detach()
        h_t = torch.as_tensor(h_vec, dtype=torch.float64, device=device).detach()
        params, modules, _, _ = self._unpack_env(u_t, h_t, device)
        gen = torch.Generator().manual_seed(int(seed) + 7919)
        I_mc = torch.zeros((q, q), dtype=torch.float64, device=device)
        y_orig = self._pred_y
        M = max(1, int(n_draws))
        try:
            for _ in range(M):
                self._pred_y = self._simulate_pred_y(params, modules, gen, device).to(y_orig.device)
                fr = self._frozen_layer1(u_t, h_t, Z_t, lw_adj_t, None, device, newton_steps=8)
                lj_fn = fr["lj_of_u"]
                n_u = int(fr["r_w"].shape[0]) if fr["r_w"] is not None else int(lj_fn(u_t).shape[0])
                chunks = _unit_chunks(n_u, unit_chunk_size)
                if len(chunks) <= 1:
                    G = _jacobian(lambda uv: torch.logsumexp(lj_fn(uv), dim=1), u_t).reshape(-1, q)
                    I_mc = I_mc + G.T @ G
                else:
                    for i0, i1 in chunks:
                        G_c = _jacobian(
                            lambda uv, _i0=i0, _i1=i1: torch.logsumexp(lj_fn(uv)[_i0:_i1], dim=1), u_t
                        ).reshape(-1, q)
                        I_mc = I_mc + G_c.T @ G_c
        finally:
            self._pred_y = y_orig
        I_np = (I_mc / float(M)).detach().cpu().numpy()
        return 0.5 * (I_np + I_np.T)

    def _sparse_prior_hess_u(
        self,
        u_t: torch.Tensor,
        h_t: torch.Tensor,
        rows: np.ndarray,
        cols: np.ndarray,
        colors: List[np.ndarray],
        device: torch.device,
    ) -> sparse.csc_matrix:
        """Matrix-free colored sparse prior Hessian H_prior = -d^2 log p(u | h) / du^2 on `(rows, cols)`."""
        q = self.q_u
        if q == 0:
            return sparse.csc_matrix((0, 0), dtype=np.float64)
        adj = _build_sym_adj(q, rows, cols)
        u_p = u_t.detach().clone().requires_grad_(True)
        _, _, lp_u, _ = self._unpack_env(u_p, h_t.detach(), device)
        g_p = torch.autograd.grad(-lp_u, u_p, create_graph=True, allow_unused=True)[0]
        coo_r: List[int] = []
        coo_c: List[int] = []
        coo_v: List[float] = []
        n_col = len(colors)
        for c_idx, grp in enumerate(colors):
            if g_p is not None and g_p.requires_grad:
                v_c = torch.zeros(q, dtype=torch.float64, device=device)
                v_c[torch.as_tensor(grp, dtype=torch.long, device=device)] = 1.0
                hv = torch.autograd.grad(
                    g_p, u_p, grad_outputs=v_c, retain_graph=(c_idx + 1 < n_col), allow_unused=True
                )[0]
                hv_np = np.zeros(q, dtype=np.float64) if hv is None else hv.detach().cpu().numpy()
            else:
                hv_np = np.zeros(q, dtype=np.float64)
            for j in grp:
                ji = int(j)
                for r in adj[ji]:
                    coo_r.append(r)
                    coo_c.append(ji)
                    coo_v.append(float(hv_np[r]))
        H_coo = sparse.coo_matrix((coo_v, (coo_r, coo_c)), shape=(q, q), dtype=np.float64)
        return (0.5 * (H_coo + H_coo.T)).tocsc()

    def _sparse_louis_ggn(
        self,
        u_hat: Union[np.ndarray, torch.Tensor],
        h_hat: Union[np.ndarray, torch.Tensor],
        frozen: Dict[str, Any],
        rows: np.ndarray,
        cols: np.ndarray,
        colors: List[np.ndarray],
        gamma: float = 1.0,
        include_prior: bool = True,
    ) -> Tuple[sparse.csc_matrix, Dict[str, Any]]:
        """
        Matrix-free colored sparse Louis-GGN:
            H_sp = (H_comp - gamma * I_miss) [+ H_prior]
        assembled directly into a symmetric `scipy.sparse.csc_matrix` on `(rows, cols)` using
        pure reverse-mode double-VJP directional products (zero `jacfwd`, zero dense `q_u x q_u`).
        """
        if self._pred_fn is None:
            raise ValueError("curvature='louis_ggn' requires a registered @model.predictor.")
        q = self.q_u
        if q == 0:
            return sparse.csc_matrix((0, 0), dtype=np.float64), {"louis_gamma": float(gamma), "imiss_trace_ratio": float("nan")}

        device: torch.device = frozen["device"]
        u_t = torch.as_tensor(u_hat, dtype=torch.float64, device=device).detach().reshape(-1)
        h_t = torch.as_tensor(h_hat, dtype=torch.float64, device=device).detach().reshape(-1)
        r_w: Optional[torch.Tensor] = frozen["r_w"]
        latents_of = frozen["latents_of"]
        lj_of_u = frozen["lj_of_u"]
        adj = _build_sym_adj(q, rows, cols)
        n_col = len(colors)

        # 1. Forward graph for predictor eta(u), optional discrete log_pi(u), and prior lp_u(u)
        u_v = u_t.clone().requires_grad_(True)
        p_v, m_v, lp_u, _ = self._unpack_env(u_v, h_t, device)
        eta = self._call_pred(p_v, latents_of(p_v), m_v)
        W_eta, _ = self._predictor_ggn_weights(eta.detach(), {k: v.detach() for k, v in p_v.items()}, r_w, device)
        w_eta_dummy = torch.zeros_like(eta, requires_grad=True)
        g_eta = torch.autograd.grad(eta, u_v, grad_outputs=w_eta_dummy, create_graph=True, allow_unused=True)[0]

        # Optional discrete class-prior Fisher graph
        has_disc_pi = bool(
            self.n_states > 0 and self._disc_latent is not None and self._disc_latent.log_prior_fn is not None
        )
        lp_pi = None
        w_pi_val = None
        w_pi_dummy = None
        g_pi = None
        if has_disc_pi:
            lp_pi = self._eval_disc_log_prior(p_v, m_v, device)
            with torch.no_grad():
                pi_val = torch.exp(lp_pi)
                w_pi_val = pi_val * float(self.n_units) if lp_pi.ndim == 1 else pi_val
            w_pi_dummy = torch.zeros_like(lp_pi, requires_grad=True)
            g_pi = torch.autograd.grad(lp_pi, u_v, grad_outputs=w_pi_dummy, create_graph=True, allow_unused=True)[0]

        # Optional prior HVP graph
        g_prior = None
        if include_prior:
            g_prior = torch.autograd.grad(-lp_u, u_v, create_graph=True, allow_unused=True)[0]

        # 2. Forward graph for complete-data log-joint ll_iq(u) (for matrix-free I_miss @ v)
        u_l = None
        ll_iq = None
        w_ll_dummy = None
        g_ll = None
        if r_w is not None and float(gamma) != 0.0:
            u_l = u_t.clone().requires_grad_(True)
            ll_iq = lj_of_u(u_l)
            w_ll_dummy = torch.zeros_like(ll_iq, requires_grad=True)
            g_ll = torch.autograd.grad(ll_iq, u_l, grad_outputs=w_ll_dummy, create_graph=True, allow_unused=True)[0]

        coo_r: List[int] = []
        coo_c: List[int] = []
        coo_v: List[float] = []
        tr_comp = 0.0
        tr_miss = 0.0
        gam_f = float(gamma)

        for c_idx, grp in enumerate(colors):
            keep = (c_idx + 1 < n_col)
            v_c = torch.zeros(q, dtype=torch.float64, device=device)
            v_c[torch.as_tensor(grp, dtype=torch.long, device=device)] = 1.0

            # H_comp_eta @ v_c
            if g_eta is not None and g_eta.requires_grad:
                jv_eta = torch.autograd.grad(
                    g_eta, w_eta_dummy, grad_outputs=v_c, retain_graph=True, allow_unused=True
                )[0]
                if jv_eta is not None:
                    hv_comp_t = torch.autograd.grad(
                        eta, u_v, grad_outputs=(W_eta * jv_eta).detach(), retain_graph=True, allow_unused=True
                    )[0]
                    hv_comp = torch.zeros(q, dtype=torch.float64, device=device) if hv_comp_t is None else hv_comp_t.detach()
                else:
                    hv_comp = torch.zeros(q, dtype=torch.float64, device=device)
            else:
                hv_comp = torch.zeros(q, dtype=torch.float64, device=device)

            # + H_comp_pi @ v_c
            if has_disc_pi and g_pi is not None and g_pi.requires_grad:
                jv_pi = torch.autograd.grad(
                    g_pi, w_pi_dummy, grad_outputs=v_c, retain_graph=True, allow_unused=True
                )[0]
                if jv_pi is not None:
                    hv_pi_t = torch.autograd.grad(
                        lp_pi, u_v, grad_outputs=(w_pi_val * jv_pi).detach(), retain_graph=True, allow_unused=True
                    )[0]
                    if hv_pi_t is not None:
                        hv_comp = hv_comp + hv_pi_t.detach()

            # I_miss @ v_c via exact double-reverse identity:
            #   grad_u sum_{i,q} sg(r_iq * (s_iq.v - g_i.v)) * ll_iq(u) = I_miss @ v
            if r_w is not None and gam_f != 0.0 and g_ll is not None and g_ll.requires_grad:
                dot_iq = torch.autograd.grad(
                    g_ll, w_ll_dummy, grad_outputs=v_c, retain_graph=keep, allow_unused=True
                )[0]
                if dot_iq is not None:
                    c_iq = dot_iq - (r_w * dot_iq).sum(dim=1, keepdim=True)
                    hv_miss_t = torch.autograd.grad(
                        ll_iq, u_l, grad_outputs=(r_w * c_iq).detach(), retain_graph=keep, allow_unused=True
                    )[0]
                    hv_miss = torch.zeros(q, dtype=torch.float64, device=device) if hv_miss_t is None else hv_miss_t.detach()
                else:
                    hv_miss = torch.zeros(q, dtype=torch.float64, device=device)
            else:
                hv_miss = torch.zeros(q, dtype=torch.float64, device=device)

            # + H_prior @ v_c
            if include_prior and g_prior is not None and g_prior.requires_grad:
                hv_pr_t = torch.autograd.grad(
                    g_prior, u_v, grad_outputs=v_c, retain_graph=keep, allow_unused=True
                )[0]
                hv_prior = torch.zeros(q, dtype=torch.float64, device=device) if hv_pr_t is None else hv_pr_t.detach()
            else:
                hv_prior = torch.zeros(q, dtype=torch.float64, device=device)

            hv_comp_np = hv_comp.cpu().numpy()
            hv_miss_np = hv_miss.cpu().numpy()
            hv_tot_np = hv_comp_np - gam_f * hv_miss_np + hv_prior.cpu().numpy()

            for j in grp:
                ji = int(j)
                tr_comp += float(hv_comp_np[ji])
                tr_miss += float(hv_miss_np[ji])
                for r in adj[ji]:
                    coo_r.append(r)
                    coo_c.append(ji)
                    coo_v.append(float(hv_tot_np[r]))

        H_coo = sparse.coo_matrix((coo_v, (coo_r, coo_c)), shape=(q, q), dtype=np.float64)
        H_sp = (0.5 * (H_coo + H_coo.T)).tocsc()
        info = {
            "louis_gamma": gam_f,
            "louis_lambda_max": float("nan"),
            "louis_whiten": "sparse_direct",
            "imiss_trace_ratio": (tr_miss / tr_comp) if tr_comp > 0.0 else float("nan"),
        }
        return H_sp, info

    def _sparse_fisher_mc(
        self,
        u_hat: Union[np.ndarray, torch.Tensor],
        h_hat: Union[np.ndarray, torch.Tensor],
        frozen: Dict[str, Any],
        rows: np.ndarray,
        cols: np.ndarray,
        fisher_mc_draws: int = 32,
        seed: int = 1,
        unit_chunk_size: int = 256,
        colors: Optional[List[np.ndarray]] = None,
        include_prior: bool = False,
    ) -> sparse.csc_matrix:
        """
        Edge-accumulated sparse Monte Carlo expected marginal Fisher information:
            (I_mc)_{r,c} = (1 / M) sum_{m, i} g_{i, r}(y*_m) * g_{i, c}(y*_m)
        accumulated directly on the sparse edge arrays `(rows, cols)` in unit chunks of size
        `unit_chunk_size` without allocating a dense `q_u x q_u` matrix.
        """
        if self._pred_fn is None or self._pred_y is None or not self._ll_synth:
            raise ValueError(
                "curvature='fisher_mc' requires @model.predictor(family=..., y=...) with the synthesized "
                "log-likelihood (no custom @model.log_likelihood), so that replicate data can be simulated."
            )
        q = self.q_u
        if q == 0:
            return sparse.csc_matrix((0, 0), dtype=np.float64)

        device: torch.device = frozen["device"]
        Z_t: Optional[torch.Tensor] = frozen["Z_t"]
        lw_adj_t: Optional[torch.Tensor] = frozen["lw_adj_t"]
        u_t = torch.as_tensor(u_hat, dtype=torch.float64, device=device).detach().reshape(-1)
        h_t = torch.as_tensor(h_hat, dtype=torch.float64, device=device).detach().reshape(-1)

        # Unique upper-triangle edges (u_r <= u_c), always including diagonal
        edge_set = {(j, j) for j in range(q)}
        for r, c in zip(rows, cols):
            ri, ci = int(r), int(c)
            if 0 <= ri < q and 0 <= ci < q:
                edge_set.add((min(ri, ci), max(ri, ci)))
        edges = sorted(edge_set)
        u_r = np.array([e[0] for e in edges], dtype=np.int64)
        u_c = np.array([e[1] for e in edges], dtype=np.int64)
        edge_acc = np.zeros(len(edges), dtype=np.float64)
        n_edges = len(edges)

        params, modules, _, _ = self._unpack_env(u_t, h_t, device)
        gen = torch.Generator().manual_seed(int(seed) + 7919)
        y_orig = self._pred_y
        M = max(1, int(fisher_mc_draws))
        try:
            for _ in range(M):
                self._pred_y = self._simulate_pred_y(params, modules, gen, device).to(y_orig.device)
                fr_m = self._frozen_layer1(u_t, h_t, Z_t, lw_adj_t, None, device, newton_steps=8)
                lj_fn = fr_m["lj_of_u"]
                n_u = int(fr_m["r_w"].shape[0]) if fr_m["r_w"] is not None else int(lj_fn(u_t).shape[0])
                chunks = _unit_chunks(n_u, unit_chunk_size)
                for i0, i1 in chunks:
                    if len(chunks) == 1:
                        G_c = _jacobian(lambda uv: torch.logsumexp(lj_fn(uv), dim=1), u_t).reshape(-1, q).cpu().numpy()
                    else:
                        G_c = _jacobian(
                            lambda uv, _i0=i0, _i1=i1: torch.logsumexp(lj_fn(uv)[_i0:_i1], dim=1), u_t
                        ).reshape(-1, q).cpu().numpy()
                    for e0 in range(0, n_edges, 8192):
                        e1 = min(e0 + 8192, n_edges)
                        edge_acc[e0:e1] += np.einsum("ij,ij->j", G_c[:, u_r[e0:e1]], G_c[:, u_c[e0:e1]])
        finally:
            self._pred_y = y_orig

        edge_acc /= float(M)
        off_mask = u_r < u_c
        all_r = np.concatenate([u_r, u_c[off_mask]])
        all_c = np.concatenate([u_c, u_r[off_mask]])
        all_v = np.concatenate([edge_acc, edge_acc[off_mask]])
        I_sp = sparse.csc_matrix((all_v, (all_r, all_c)), shape=(q, q), dtype=np.float64)
        if include_prior:
            col_grps = colors if colors is not None else greedy_distance2_coloring(q, rows, cols)
            I_sp = (I_sp + self._sparse_prior_hess_u(u_t, h_t, rows, cols, col_grps, device)).tocsc()
        return I_sp

    def _gh_tensors(self, n_gh: int, device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if 1 <= self.d_theta <= 3:
            Z_np, lw_np = gh_grid_nd(self.d_theta, n_gh)
            log_phi_np = -0.5 * np.sum(Z_np ** 2, axis=1) - 0.5 * self.d_theta * _LOG_2PI
            return (
                torch.as_tensor(Z_np, dtype=torch.float64, device=device),
                torch.as_tensor(lw_np - log_phi_np, dtype=torch.float64, device=device),
            )
        return None, None

    def curvature_parts(
        self,
        u_hat: Union[np.ndarray, Sequence[float]],
        h_hat: Optional[Union[np.ndarray, Sequence[float]]] = None,
        n_gh: int = 11,
        fisher_mc_draws: int = 0,
        seed: int = 1,
        device: str = "cpu",
        unit_chunk_size: int = 256,
    ) -> Dict[str, Any]:
        """
        Return the Layer 2 curvature building blocks at (u_hat, h_hat) as dense numpy arrays:
          `H_prior`, `H_comp` (complete-data predictor GGN), `I_miss` (Louis missing information),
          `scores` ([N, q_u] marginal per-unit scores; G^T G is the empirical Fisher / BHHH),
          `louis_gamma` (auto gamma*), `I_mc` (MC expected marginal Fisher if fisher_mc_draws > 0),
          and `frozen` (the frozen Layer 1 node dict, with `lj_of_u(u) -> [N, Q]`).
        """
        dev = resolve_device(device)
        u_np = np.asarray(u_hat, dtype=np.float64).reshape(-1)
        h_np = np.zeros(self.dim_h, dtype=np.float64) if h_hat is None else np.asarray(h_hat, dtype=np.float64).reshape(-1)
        Z_t, lw_adj_t = self._gh_tensors(n_gh, dev)
        parts = self._louis_parts(
            u_np, h_np, Z_t, lw_adj_t, None, dev, newton_steps=8, unit_chunk_size=int(unit_chunk_size)
        )
        gamma, lam, whiten = self._louis_auto_gamma(parts["H_comp"], parts["I_miss"], parts["H_prior"])
        parts["louis_gamma"] = gamma
        parts["louis_lambda_max"] = lam
        parts["louis_whiten"] = whiten
        tr_c = float(np.trace(parts["H_comp"]))
        parts["imiss_trace_ratio"] = float(np.trace(parts["I_miss"])) / tr_c if tr_c > 0 else float("nan")
        if int(fisher_mc_draws) > 0:
            parts["I_mc"] = self._fisher_mc(
                u_np, h_np, Z_t, lw_adj_t, dev,
                n_draws=int(fisher_mc_draws), seed=seed, unit_chunk_size=int(unit_chunk_size),
            )
        return parts

    def _marginal_score_ggn_u(
        self,
        u_t: torch.Tensor,
        h_t: torch.Tensor,
        H_prior: torch.Tensor,
        Z_t: Optional[torch.Tensor],
        lw_adj_t: Optional[torch.Tensor],
        z_ref: Optional[torch.Tensor],
        device: torch.device,
        unit_chunk_size: int = 256,
    ) -> Tuple[np.ndarray, str]:
        # Mode 2: Automatic Marginal Score GGN / Empirical Fisher (G^T G + H_prior)
        if self.d_theta > 0:
            if Z_t is None or lw_adj_t is None:
                raise RuntimeError(f"GGN-Laplace quadrature requires d_theta <= 3 (got {self.d_theta}).")
            params_det, modules_det, _, _ = self._unpack_env(u_t, h_t, device)
            z_hat, S_z = self._solve_unit_modes(params_det, modules_det, device, z_init=z_ref, newton_steps=4)
            with torch.no_grad():
                log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
                z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, Z_t)

            def unit_ll_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_v, m_v, _, _ = self._unpack_env(u_v, h_t, device)
                lj = self._unit_log_joint(z_grid, p_v, m_v, device)
                return torch.logsumexp(lj + lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1), dim=1)

        elif self.n_states > 0:
            lat_disc = self._build_disc_latents(device)

            def unit_ll_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_v, m_v, _, _ = self._unpack_env(u_v, h_t, device)
                ll_ic = self._call_ll(p_v, lat_disc, m_v)
                while ll_ic.ndim > 2:
                    ll_ic = ll_ic.sum(dim=-1)
                log_pi = self._eval_disc_log_prior(p_v, m_v, device)
                if log_pi.ndim == 1:
                    log_pi = log_pi.unsqueeze(0)
                return torch.logsumexp(ll_ic + log_pi, dim=1)

        else:
            def unit_ll_of_u(u_v: torch.Tensor) -> torch.Tensor:
                p_v, m_v, _, _ = self._unpack_env(u_v, h_t, device)
                ll_raw = self._call_ll(p_v, {}, m_v)
                if ll_raw.ndim == 0:
                    raise ValueError(
                        "Marginal Score GGN (curvature='ggn') requires @model.log_likelihood to return "
                        "a per-unit 1D tensor of shape [N] (not a pre-summed scalar), or use @model.predictor."
                    )
                if ll_raw.ndim > 1:
                    ll_raw = ll_raw.reshape(ll_raw.shape[0], -1).sum(dim=-1)
                return ll_raw

        with torch.no_grad():
            n_u = int(unit_ll_of_u(u_t).shape[0])
        chunks = _unit_chunks(n_u, unit_chunk_size)
        if len(chunks) <= 1:
            G = _jacobian(unit_ll_of_u, u_t).reshape(-1, self.q_u)
            H_data = G.T @ G
        else:
            H_data = torch.zeros((self.q_u, self.q_u), dtype=torch.float64, device=device)
            for i0, i1 in chunks:
                G_c = _jacobian(lambda uv, _i0=i0, _i1=i1: unit_ll_of_u(uv)[_i0:_i1], u_t).reshape(-1, self.q_u)
                H_data = H_data + G_c.T @ G_c
        H_tot = H_data + H_prior
        H_np = H_tot.detach().cpu().numpy()
        return 0.5 * (H_np + H_np.T), "marginal_score_ggn"

    def _build_latents(
        self,
        z_theta: torch.Tensor,
        params: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        # z_theta: [B, Q, d_theta]
        latent_dict: Dict[str, torch.Tensor] = {}
        col_at = 0
        for ls in self._latents:
            z_sl = z_theta[:, :, col_at : col_at + ls.n_cols]
            col_at += ls.n_cols
            if isinstance(ls.prior, Normal):
                mu_t, sd_t = ls.prior.p_args(params, device)
                val = mu_t + sd_t * z_sl
            else:
                val = z_sl
            if len(ls.shape) == 0:
                latent_dict[ls.name] = val.squeeze(-1)  # [B, Q]
            else:
                latent_dict[ls.name] = val.reshape(z_theta.shape[0], z_theta.shape[1], *ls.shape)
        return latent_dict

    def _unit_log_joint(
        self,
        z_theta: torch.Tensor,
        params: Dict[str, torch.Tensor],
        modules: Dict[str, Callable[..., torch.Tensor]],
        device: torch.device,
    ) -> torch.Tensor:
        latent_dict = self._build_latents(z_theta, params, device)
        ll = self._call_ll(params, latent_dict, modules)
        while ll.ndim > 2:
            ll = ll.sum(dim=-1)
        lp_z = -0.5 * (z_theta ** 2).sum(dim=2) - 0.5 * self.d_theta * _LOG_2PI
        return ll + lp_z

    def _solve_unit_modes(
        self,
        params_det: Dict[str, torch.Tensor],
        modules_det: Dict[str, Callable[..., torch.Tensor]],
        device: torch.device,
        z_init: Optional[torch.Tensor] = None,
        newton_steps: int = 6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = (
            torch.zeros((self.n_units, self.d_theta), dtype=torch.float64, device=device)
            if z_init is None
            else z_init.detach().clone()
        )
        if self.d_theta == 1:
            h2_last = None
            converged = False
            for _ in range(newton_steps):
                z_v = z.requires_grad_(True)
                lj = self._unit_log_joint(z_v.unsqueeze(1), params_det, modules_det, device).squeeze(1)
                g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
                h2_last = torch.autograd.grad(g.sum(), z_v, create_graph=False)[0].detach()
                with torch.no_grad():
                    step = torch.clamp(g.detach() / torch.clamp(-h2_last, min=1e-4), -2.0, 2.0)
                    z = z + step
                    if step.abs().max().item() < 1e-6:
                        converged = True
                        break
            if not converged or h2_last is None:
                z_v = z.requires_grad_(True)
                lj = self._unit_log_joint(z_v.unsqueeze(1), params_det, modules_det, device).squeeze(1)
                g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
                h2_last = torch.autograd.grad(g.sum(), z_v, create_graph=False)[0].detach()
            with torch.no_grad():
                S_z = torch.rsqrt(torch.clamp(-h2_last, min=1e-6)).unsqueeze(-1)
            return z.detach(), S_z.detach()

        H_last = None
        converged = False
        for _ in range(newton_steps):
            z_v = z.requires_grad_(True)
            lj = self._unit_log_joint(z_v.unsqueeze(1), params_det, modules_det, device).squeeze(1)
            g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
            h_cols = [
                torch.autograd.grad(g[:, k].sum(), z_v, retain_graph=(k + 1 < self.d_theta))[0]
                for k in range(self.d_theta)
            ]
            H_last = torch.stack(h_cols, dim=-1).detach()
            with torch.no_grad():
                negH = -0.5 * (H_last + H_last.transpose(1, 2))
                evals, evecs = torch.linalg.eigh(negH)
                inv_e = 1.0 / torch.clamp(evals, min=1e-4)
                step = torch.clamp(torch.einsum("nij,nj,nkj,nk->ni", evecs, inv_e, evecs, g.detach()), -2.0, 2.0)
                z = z + step
                if step.abs().max().item() < 1e-6:
                    converged = True
                    break
        if not converged or H_last is None:
            z_v = z.requires_grad_(True)
            lj = self._unit_log_joint(z_v.unsqueeze(1), params_det, modules_det, device).squeeze(1)
            g = torch.autograd.grad(lj.sum(), z_v, create_graph=True)[0]
            h_cols = [
                torch.autograd.grad(g[:, k].sum(), z_v, retain_graph=(k + 1 < self.d_theta))[0]
                for k in range(self.d_theta)
            ]
            H_last = torch.stack(h_cols, dim=-1).detach()
        with torch.no_grad():
            negH = -0.5 * (H_last + H_last.transpose(1, 2))
            evals, evecs = torch.linalg.eigh(negH)
            negH_pd = torch.einsum("nij,nj,nkj->nik", evecs, torch.clamp(evals, min=1e-5), evecs)
            eye_d = torch.eye(self.d_theta, dtype=torch.float64, device=device).unsqueeze(0)
            L = torch.linalg.cholesky(negH_pd)
            Linv = torch.linalg.solve_triangular(L, eye_d.expand_as(L), upper=False)
            S_z = Linv.transpose(1, 2)
        return z.detach(), S_z.detach()

    def _smart_init(self, seed: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(int(seed) + 17)
        u0 = np.zeros(self.q_u, dtype=np.float64)
        off = 0
        for blk in self._u_blocks:
            d = blk.unc_dim
            if blk.ordered:
                arr = np.full(blk.shape, -0.2, dtype=np.float64)
                arr_t = np.moveaxis(arr, blk.ordered_axis - 1, -1)
                arr_t[..., 0] = -0.8
                u0[off : off + d] = np.moveaxis(arr_t, -1, blk.ordered_axis - 1).ravel(order="F")
            elif blk.prior.bijector in ("log", "positive"):
                u0[off : off + d] = 0.0
            off += d
        for ms in self._modules:
            # Small deterministic symmetry-breaking init for neural network weights
            u0[off : off + ms.total_params] = rng.normal(0.0, 0.15, size=ms.total_params)
            off += ms.total_params

        h0 = np.zeros(self.dim_h, dtype=np.float64)
        off = 0
        for blk in self._h_blocks:
            d = blk.unc_dim
            if blk.prior.bijector in ("log", "positive"):
                h0[off : off + d] = -0.2
            off += d
        return u0, h0

    def _to_natural_batch(self, draws_u: np.ndarray, draws_h: np.ndarray, device: torch.device) -> np.ndarray:
        S = draws_u.shape[0]
        par_names = self._build_par_names()
        p_nat = len(par_names)
        if p_nat == 0:
            return np.zeros((S, 0), dtype=np.float64)
        out = np.empty((S, p_nat), dtype=np.float64)
        u_all = torch.as_tensor(draws_u, dtype=torch.float64, device=device)
        h_all = torch.as_tensor(draws_h, dtype=torch.float64, device=device)
        with torch.no_grad():
            for s in range(S):
                params: Dict[str, torch.Tensor] = {}
                chunks: List[np.ndarray] = []
                off = 0
                for blk in self._h_blocks:
                    p_args = blk.prior.p_args(params, device) if blk.prior.bijector == "interval" else []
                    blk_dict = {"bijector": blk.prior.bijector, "ordered_axis": None, "fix_vals": None}
                    nat, _, _, _ = biject_block(h_all[s, off : off + blk.unc_dim], blk_dict, blk.shape, p_args)
                    off += blk.unc_dim
                    params[blk.name] = nat
                    chunks.append(flatten_fortran_np(nat))
                off = 0
                for blk in self._u_blocks:
                    p_args = blk.prior.p_args(params, device) if blk.prior.bijector == "interval" else []
                    blk_dict = {
                        "bijector": blk.prior.bijector,
                        "ordered_axis": blk.ordered_axis if blk.ordered else None,
                        "fix_vals": None,
                    }
                    nat, _, _, _ = biject_block(u_all[s, off : off + blk.unc_dim], blk_dict, blk.shape, p_args)
                    off += blk.unc_dim
                    params[blk.name] = nat
                    chunks.append(flatten_fortran_np(nat))
                for ms in self._modules:
                    chunks.append(u_all[s, off : off + ms.total_params].detach().cpu().numpy())
                    off += ms.total_params
                out[s] = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
        return out

    def _eval_neg_log_post(
        self,
        u: np.ndarray,
        h: np.ndarray,
        Z_t: Optional[torch.Tensor],
        lw_adj_t: Optional[torch.Tensor],
        device: torch.device,
        z_cache: Optional[torch.Tensor] = None,
        need_grad: bool = True,
        newton_steps: int = 6,
    ) -> Tuple[float, np.ndarray, np.ndarray, Optional[torch.Tensor]]:
        u_t = torch.as_tensor(u, dtype=torch.float64, device=device).clone().requires_grad_(need_grad and self.q_u > 0)
        h_t = torch.as_tensor(h, dtype=torch.float64, device=device).clone().requires_grad_(need_grad and self.dim_h > 0)

        params, modules, lp_u, lp_h = self._unpack_env(u_t, h_t, device)
        z_out = z_cache

        if self.d_theta > 0:
            if Z_t is None or lw_adj_t is None:
                raise RuntimeError(f"cvb() quadrature requires d_theta <= 3 (got {self.d_theta}); use gva() or iwvi().")
            u_det = u_t.detach()
            h_det = h_t.detach()
            p_det, m_det, _, _ = self._unpack_env(u_det, h_det, device)
            z_hat, S_z = self._solve_unit_modes(p_det, m_det, device, z_init=z_cache, newton_steps=newton_steps)
            z_out = z_hat
            log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
            z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, Z_t)
            lj_grid = self._unit_log_joint(z_grid, params, modules, device)
            log_terms = lj_grid + lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
            total_ll = torch.logsumexp(log_terms, dim=1).sum()
        elif self.n_states > 0:
            lat_disc = self._build_disc_latents(device)
            ll_ic = self._call_ll(params, lat_disc, modules)
            while ll_ic.ndim > 2:
                ll_ic = ll_ic.sum(dim=-1)
            log_pi = self._eval_disc_log_prior(params, modules, device)
            if log_pi.ndim == 1:
                log_pi = log_pi.unsqueeze(0)
            total_ll = torch.logsumexp(ll_ic + log_pi, dim=1).sum()
        else:
            ll_raw = self._call_ll(params, {}, modules)
            total_ll = ll_raw.sum()

        neg_lp = -(total_ll + lp_u + lp_h)
        if not need_grad:
            return float(neg_lp.item()), np.zeros(self.q_u), np.zeros(self.dim_h), z_out

        targets = []
        if self.q_u > 0:
            targets.append(u_t)
        if self.dim_h > 0:
            targets.append(h_t)
        grads = torch.autograd.grad(neg_lp, targets, allow_unused=True) if targets else ()
        g_idx = 0
        if self.q_u > 0:
            gu = np.zeros(self.q_u) if grads[g_idx] is None else grads[g_idx].detach().cpu().numpy()
            g_idx += 1
        else:
            gu = np.zeros(0)
        if self.dim_h > 0:
            gh = np.zeros(self.dim_h) if grads[g_idx] is None else grads[g_idx].detach().cpu().numpy()
        else:
            gh = np.zeros(0)
        return float(neg_lp.item()), gu.astype(np.float64), gh.astype(np.float64), z_out

    def _probe_sparsity(
        self,
        u_ref: np.ndarray,
        h_ref: np.ndarray,
        Z_t: Optional[torch.Tensor],
        lw_adj_t: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        if self.q_u == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), []
        rng = np.random.default_rng(12345)
        u_probe = u_ref + rng.normal(0.0, 0.05, size=self.q_u)
        _, _, _, z_ref = self._eval_neg_log_post(u_probe, h_ref, Z_t, lw_adj_t, device, need_grad=False, newton_steps=2)

        def grad_u_probe(u_v: np.ndarray) -> np.ndarray:
            _, gu, _, _ = self._eval_neg_log_post(u_v, h_ref, Z_t, lw_adj_t, device, z_cache=z_ref, need_grad=True, newton_steps=1)
            return gu

        rows, cols = probe_hessian_sparsity(grad_u_probe, u_probe)
        colors = greedy_distance2_coloring(self.q_u, rows, cols)
        return rows, cols, colors

    # --- Dry-Run Check, Printing & Visualization ---

    def check(self, n_gh: int = 7, device: str = "cpu", threads: int = 1) -> Dict[str, Any]:
        """Run a dry-run forward + backward autograd pass and Hessian sparsity probe."""
        if threads > 0:
            torch.set_num_threads(int(threads))
        dev = resolve_device(device)
        Z_t, lw_adj_t = None, None
        if 1 <= self.d_theta <= 3:
            Z_np, lw_np = gh_grid_nd(self.d_theta, n_gh)
            log_phi_np = -0.5 * np.sum(Z_np ** 2, axis=1) - 0.5 * self.d_theta * _LOG_2PI
            Z_t = torch.as_tensor(Z_np, dtype=torch.float64, device=dev)
            lw_adj_t = torch.as_tensor(lw_np - log_phi_np, dtype=torch.float64, device=dev)

        u0, h0 = self._smart_init(seed=1)
        neg_lp, gu, gh, _ = self._eval_neg_log_post(u0, h0, Z_t, lw_adj_t, dev, need_grad=True, newton_steps=2)
        rows, cols, colors = self._probe_sparsity(u0, h0, Z_t, lw_adj_t, dev)

        lp_val = -float(neg_lp)
        lp_ok = math.isfinite(lp_val)
        gu_ok = bool(np.all(np.isfinite(gu))) if gu.size > 0 else True
        gh_ok = bool(np.all(np.isfinite(gh))) if gh.size > 0 else True
        ok = lp_ok and gu_ok and gh_ok

        grad_norm_u = float(np.linalg.norm(gu)) if gu.size > 0 else 0.0
        grad_norm_h = float(np.linalg.norm(gh)) if gh.size > 0 else 0.0
        l1_desc = (
            ", ".join(l.name for l in self._latents)
            if self._latents
            else (f"{self._disc_latent.name}[{self.n_states} states]" if self._disc_latent is not None else "none")
        )
        lines = [
            f"pyjaba Model('{self.name}').check() {'PASSED' if ok else 'FAILED'}",
            f"  Layer 3 (Hyperparameters, dim_h={self.dim_h}): {', '.join(b.name for b in self._h_blocks) or 'none'}",
            f"  Layer 2 (Parameters+Modules, q_u={self.q_u}, probed colors={len(colors)}): "
            f"{', '.join([b.name for b in self._u_blocks] + [m.name for m in self._modules]) or 'none'}",
            f"  Layer 1 (Latents, d_theta={self.d_theta}, n_states={self.n_states}, n_units={self.n_units}): {l1_desc}",
            f"  Initial log-posterior = {lp_val:.4f} (finite={lp_ok})",
            f"  Autograd norms: ||grad_u|| = {grad_norm_u:.4f} (finite={gu_ok}), ||grad_h|| = {grad_norm_h:.4f} (finite={gh_ok})",
        ]
        report = "\n".join(lines)
        if not ok:
            raise RuntimeError(report)
        return {
            "ok": ok,
            "log_post": lp_val,
            "grad_norm_u": grad_norm_u,
            "grad_norm_h": grad_norm_h,
            "dim_h": self.dim_h,
            "dim_u": self.q_u,
            "d_theta": self.d_theta,
            "n_states": self.n_states,
            "n_units": self.n_units,
            "n_colors": len(colors),
            "hess_nnz": int(len(rows)),
            "report": report,
        }

    def _dag_meta(self) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
        nodes: List[Dict[str, Any]] = []
        edges: List[Tuple[str, str]] = []
        for b in self._h_blocks:
            shp_s = "(" + "x".join(str(s) for s in b.shape) + ")" if b.shape else "(1)"
            nodes.append({"name": b.name, "layer": "layer3_h", "dist": b.prior.label(), "shape_str": shp_s})
        for b in self._u_blocks:
            shp_s = "(" + "x".join(str(s) for s in b.shape) + ")" if b.shape else "(1)"
            lbl = f"ordered({b.prior.label()})" if b.ordered else b.prior.label()
            nodes.append({"name": b.name, "layer": "layer2_u", "dist": lbl, "shape_str": shp_s})
            for ref in b.prior.arg_refs():
                edges.append((ref, b.name))
        for ms in self._modules:
            nodes.append({"name": ms.name, "layer": "layer2_u", "dist": f"nn.Module({ms.total_params}w)", "shape_str": f"({ms.total_params})"})
            if isinstance(ms.prior_sd, str):
                edges.append((ms.prior_sd, ms.name))
        for l in self._latents:
            shp_s = f"({self.n_units})" if not l.shape else f"({self.n_units}x{'x'.join(str(s) for s in l.shape)})"
            nodes.append({"name": l.name, "layer": "layer1", "dist": l.prior.label(), "shape_str": shp_s})
            for ref in l.prior.arg_refs():
                edges.append((ref, l.name))
        if self._disc_latent is not None:
            dl = self._disc_latent
            shp_s = f"({self.n_units}x{dl.n_states})" if dl.is_1d else f"({self.n_units}x{dl.n_states}x{dl.n_cols})"
            nodes.append({"name": dl.name, "layer": "layer1", "dist": f"Discrete({dl.n_states})", "shape_str": shp_s})
        if self._ll_fn is not None:
            ll_name = getattr(self._pred_fn or self._ll_fn, "__name__", "log_likelihood")
            nodes.append({"name": ll_name, "layer": "outcome", "dist": self._pred_family or "log_likelihood", "shape_str": f"(n={self.n_units})"})
            for b in self._h_blocks + self._u_blocks:
                edges.append((b.name, ll_name))
            for ms in self._modules:
                edges.append((ms.name, ll_name))
            for l in self._latents:
                edges.append((l.name, ll_name))
            if self._disc_latent is not None:
                edges.append((self._disc_latent.name, ll_name))
        return nodes, edges

    def summary(self) -> str:
        l1_tag = f"n_states={self.n_states}" if self.n_states > 0 else f"d_theta={self.d_theta}"
        lines = [
            f"pyjaba.Model('{self.name}', n_units={self.n_units}, {l1_tag}, q_u={self.q_u}, dim_h={self.dim_h})",
            f"  {'Node':<16s} {'Layer':<18s} {'Prior / Type':<26s} {'Shape'}",
            "  " + "-" * 72,
        ]
        layer_labels = {
            "layer3_h": "Layer 3 (Hyper)",
            "layer2_u": "Layer 2 (Param)",
            "layer1":   "Layer 1 (Latent)",
            "outcome":  "Log-Likelihood",
        }
        nodes, _ = self._dag_meta()
        for nd in nodes:
            lines.append(
                f"  {nd['name']:<16s} {layer_labels.get(nd['layer'], nd['layer']):<18s} {nd['dist'][:25]:<26s} {nd['shape_str']}"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()

    def to_svg(self, title: Optional[str] = None) -> str:
        nodes, edges = self._dag_meta()
        return render_dag_svg(nodes, edges, title=title or f"pyjaba Model: {self.name}")

    def _repr_svg_(self) -> str:
        return self.to_svg()

    def plot(self, path: Optional[str] = None, title: Optional[str] = None) -> str:
        svg = self.to_svg(title=title)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(svg)
            return str(path)
        return svg

    # --- Fitting (cvb / gva / iwvi) ---

    def fit(
        self,
        method: str = "cvb",
        n_gh: int = 11,
        outer_method: str = "auto",
        outer_gh: int = 5,
        S_draws: int = 1000,
        M_psis: int = 800,
        k_stop: float = 0.7,
        K: int = 16,
        steps: int = 600,
        lr: float = 0.04,
        curvature: str = "auto",
        louis_gamma: Optional[float] = None,
        fisher_mc_draws: int = 32,
        unit_chunk_size: int = 256,
        sparse: Optional[bool] = None,
        seed: int = 1,
        device: str = "cpu",
        threads: int = 1,
    ) -> FitResult:
        """
        Fit the model. `curvature` selects the Layer 2 Laplace precision for `method="cvb"`:
          - "hessian": observed Hessian (colored finite differences of autograd gradients);
          - "ggn": complete-data Predictor-Space GGN (or Marginal Score GGN without a predictor);
          - "louis_ggn": H_comp - gamma * I_miss + H_prior (Louis 1982 missing information);
            when `louis_gamma=None`, automatically falls back to `"fisher_mc"` if raw
            H_comp - I_miss + H_prior is not PD (when `@predictor(y=...)` can simulate replicates);
          - "fisher_mc": Monte Carlo expected marginal Fisher (`fisher_mc_draws` replicate datasets) + H_prior;
          - "auto": "hessian" if no nn.Module is registered; "louis_ggn" (with auto fallback to
            "fisher_mc") if nn.Module(s) + `@predictor` are registered; else Marginal Score "ggn".
        `unit_chunk_size` caps per-chunk unit Jacobian memory; `sparse=None` automatically uses
        matrix-free colored sparse curvature when `q_u > 300` and `n_colors < 0.6 * q_u`.
        """
        if threads is not None and int(threads) > 0:
            torch.set_num_threads(int(threads))
        dev = resolve_device(device)
        curv = str(curvature).lower()
        if curv not in ("auto", "hessian", "ggn", "louis_ggn", "fisher_mc"):
            raise ValueError(
                f"Unsupported curvature '{curvature}' (use 'auto', 'hessian', 'ggn', 'louis_ggn', or 'fisher_mc')."
            )
        if method == "cvb":
            return self._fit_cvb(
                n_gh=n_gh, outer_method=outer_method, outer_gh=outer_gh,
                S_draws=S_draws, M_psis=M_psis, k_stop=k_stop, curvature=curv,
                seed=seed, device=dev, louis_gamma=louis_gamma,
                fisher_mc_draws=int(fisher_mc_draws),
                unit_chunk_size=max(1, int(unit_chunk_size)),
                use_sparse_opt=sparse,
            )
        if method in ("iwvi", "gvaq", "gva"):
            return self._fit_vi(
                method=method, K=K, steps=steps, lr=lr, S_draws=S_draws,
                n_gh=n_gh, seed=seed, device=dev,
            )
        raise ValueError(f"Unsupported method '{method}' for pyjaba.Model (use 'cvb', 'iwvi', 'gvaq', or 'gva').")

    def predict_linearized(
        self,
        result: FitResult,
        eta_fn: Callable[..., torch.Tensor],
        family: str = "bernoulli_logit",
        level: float = 0.95,
    ) -> Dict[str, np.ndarray]:
        """
        Linearized Laplace function-space predictive distribution at MAP `(u_hat, h_hat)`.

        `eta_fn(params, modules)` (or `eta_fn(params)`) returns a 1D/ND tensor of linear
        predictors `eta_new`. Computes `eta_hat = eta_new(u_hat)`, exact Jacobian
        `J = d(eta_new)/du`, and epistemic variance `v_k = J_k Sigma_u J_k^T` using dense
        `cov_u` or sparse/banded RCM Cholesky triangular solves.
        """
        fam = str(family).lower()
        if fam not in ("bernoulli_logit", "normal"):
            raise ValueError(f"predict_linearized() supports family='bernoulli_logit' or 'normal', got '{family}'.")
        lvl = float(level)
        if not (0.0 < lvl < 1.0):
            raise ValueError(f"level must be in (0, 1), got {level}.")

        diag = result.diagnostics
        if "u_hat" not in diag:
            raise ValueError("predict_linearized() requires a FitResult from method='cvb' containing diagnostics['u_hat'].")

        dev = resolve_device(str(diag.get("device", "cpu")))
        u_hat = np.asarray(diag["u_hat"], dtype=np.float64).reshape(-1)
        h_hat = np.asarray(diag.get("h_hat", np.zeros(self.dim_h, dtype=np.float64)), dtype=np.float64).reshape(-1)
        u_t = torch.as_tensor(u_hat, dtype=torch.float64, device=dev)
        h_t = torch.as_tensor(h_hat, dtype=torch.float64, device=dev)

        sig = inspect.signature(eta_fn)
        n_pos = sum(
            1 for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )

        def eta_of_u(u_v: torch.Tensor) -> torch.Tensor:
            params, modules, _, _ = self._unpack_env(u_v, h_t, dev)
            if n_pos <= 1:
                return eta_fn(params)
            return eta_fn(params, modules)

        with torch.no_grad():
            eta_hat_t = eta_of_u(u_t)
        out_shape = tuple(eta_hat_t.shape)
        eta_mean = eta_hat_t.detach().cpu().numpy().astype(np.float64, copy=False)

        q = self.q_u
        if q == 0:
            var_eta = np.zeros(out_shape, dtype=np.float64)
        else:
            J_t = _jacobian(eta_of_u, u_t)
            J_2d = J_t.detach().cpu().numpy().reshape(-1, q)
            rcm_factor = diag.get("rcm_factor")
            cov_u = diag.get("cov_u")
            if rcm_factor is not None and (cov_u is None or bool(diag.get("sparse_used", False))):
                var_1d = _quad_form_from_rcm_factor(rcm_factor, J_2d)
            elif cov_u is not None:
                S_np = np.asarray(cov_u, dtype=np.float64)
                var_1d = np.einsum("ka,ab,kb->k", J_2d, S_np, J_2d)
            elif rcm_factor is not None:
                var_1d = _quad_form_from_rcm_factor(rcm_factor, J_2d)
            else:
                raise ValueError("result.diagnostics contains neither 'cov_u' nor 'rcm_factor'.")
            var_eta = np.maximum(var_1d.reshape(out_shape), 0.0)

        eta_sd = np.sqrt(var_eta)
        z_crit = float(special.ndtri(0.5 * (1.0 + lvl)))
        eta_lower = eta_mean - z_crit * eta_sd
        eta_upper = eta_mean + z_crit * eta_sd

        out: Dict[str, np.ndarray] = {
            "eta_mean": eta_mean,
            "eta_sd": eta_sd,
            "eta_lower": eta_lower,
            "eta_upper": eta_upper,
        }
        if fam == "bernoulli_logit":
            denom = np.sqrt(1.0 + (math.pi / 8.0) * var_eta)
            out["prob_mean"] = special.expit(eta_mean / denom)
            out["prob_lower"] = special.expit(eta_lower)
            out["prob_upper"] = special.expit(eta_upper)
        return out

    def _compute_unit_scores(
        self,
        u_np: np.ndarray,
        h_np: np.ndarray,
        Z_t: Optional[torch.Tensor],
        lw_adj_t: Optional[torch.Tensor],
        z_cache: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        if self.n_states > 0 and self._disc_latent is not None:
            u_t = torch.as_tensor(u_np, dtype=torch.float64, device=device)
            h_t = torch.as_tensor(h_np, dtype=torch.float64, device=device)
            with torch.no_grad():
                params, modules, _, _ = self._unpack_env(u_t, h_t, device)
                lat_disc = self._build_disc_latents(device)
                ll_ic = self._call_ll(params, lat_disc, modules)
                while ll_ic.ndim > 2:
                    ll_ic = ll_ic.sum(dim=-1)
                log_pi = self._eval_disc_log_prior(params, modules, device)
                if log_pi.ndim == 1:
                    log_pi = log_pi.unsqueeze(0)
                probs = torch.softmax(ll_ic + log_pi, dim=1)  # [N, C]
                dl = self._disc_latent
                st_2d = dl.states.to(device=device, dtype=torch.float64).reshape(dl.n_states, dl.n_cols)
                unit_mean = probs @ st_2d  # [N, K]
                diff_sq = (st_2d.unsqueeze(0) - unit_mean.unsqueeze(1)) ** 2
                unit_var = (probs.unsqueeze(-1) * diff_sq).sum(dim=1).clamp(min=0.0)
                unit_sd = torch.sqrt(unit_var)
                return unit_mean.cpu().numpy(), unit_sd.cpu().numpy(), probs.cpu().numpy()

        if self.d_theta <= 0 or Z_t is None or lw_adj_t is None:
            return None, None, None
        u_t = torch.as_tensor(u_np, dtype=torch.float64, device=device)
        h_t = torch.as_tensor(h_np, dtype=torch.float64, device=device)
        params, modules, _, _ = self._unpack_env(u_t, h_t, device)
        z_hat, S_z = self._solve_unit_modes(params, modules, device, z_init=z_cache)
        with torch.no_grad():
            log_det_S = torch.log(torch.diagonal(S_z, dim1=1, dim2=2)).sum(dim=1)
            z_grid = z_hat.unsqueeze(1) + torch.einsum("nij,qj->nqi", S_z, Z_t)
            lj_grid = self._unit_log_joint(z_grid, params, modules, device)
            lw = lj_grid + lw_adj_t.unsqueeze(0) + log_det_S.unsqueeze(1)
            w_post = torch.softmax(lw, dim=1)
            lat_nat = self._build_latents(z_grid, params, device)
            means, sds = [], []
            for ls in self._latents:
                tv = lat_nat[ls.name]
                if tv.ndim == 2:
                    tv = tv.unsqueeze(-1)
                else:
                    tv = tv.reshape(self.n_units, Z_t.shape[0], -1)
                for cc in range(tv.shape[2]):
                    tk = tv[:, :, cc]
                    eap = (w_post * tk).sum(dim=1)
                    var = (w_post * (tk - eap.unsqueeze(1)) ** 2).sum(dim=1).clamp(min=0.0)
                    means.append(eap.cpu().numpy())
                    sds.append(torch.sqrt(var).cpu().numpy())
            return np.column_stack(means), np.column_stack(sds), None

    def _fit_cvb(
        self,
        n_gh: int,
        outer_method: str,
        outer_gh: int,
        S_draws: int,
        M_psis: int,
        k_stop: float,
        curvature: str,
        seed: int,
        device: torch.device,
        louis_gamma: Optional[float] = None,
        fisher_mc_draws: int = 32,
        unit_chunk_size: int = 256,
        use_sparse_opt: Optional[bool] = None,
    ) -> FitResult:
        t0 = time.perf_counter()
        S_draws = max(2, int(S_draws))
        rng = np.random.default_rng(int(seed))
        par_names = self._build_par_names()

        curvature_requested = str(curvature)
        if curvature == "auto":
            if len(self._modules) == 0:
                use_curv = "hessian"
            elif self._pred_fn is not None:
                use_curv = "louis_ggn"
            else:
                use_curv = "ggn"
        else:
            use_curv = curvature

        can_fisher_mc = bool(self._pred_fn is not None and self._pred_y is not None and self._ll_synth)

        Z_t, lw_adj_t = None, None
        if 1 <= self.d_theta <= 3:
            Z_np, lw_np = gh_grid_nd(self.d_theta, n_gh)
            log_phi_np = -0.5 * np.sum(Z_np ** 2, axis=1) - 0.5 * self.d_theta * _LOG_2PI
            Z_t = torch.as_tensor(Z_np, dtype=torch.float64, device=device)
            lw_adj_t = torch.as_tensor(lw_np - log_phi_np, dtype=torch.float64, device=device)

        u_init, h_init = self._smart_init(seed=seed)

        use_sparse = False
        hess_rows = np.zeros(0, dtype=np.int64)
        hess_cols = np.zeros(0, dtype=np.int64)
        color_groups: List[np.ndarray] = []

        if self.q_u > 0:
            if use_curv == "hessian":
                hess_rows, hess_cols, color_groups = self._probe_sparsity(u_init, h_init, Z_t, lw_adj_t, device)
            elif use_curv in ("louis_ggn", "fisher_mc"):
                if use_sparse_opt is True:
                    hess_rows, hess_cols, color_groups = self._probe_sparsity(u_init, h_init, Z_t, lw_adj_t, device)
                    use_sparse = True
                elif use_sparse_opt is None and self.q_u > 300:
                    hess_rows, hess_cols, color_groups = self._probe_sparsity(u_init, h_init, Z_t, lw_adj_t, device)
                    use_sparse = bool(len(color_groups) < 0.6 * self.q_u)

        z_anchor = [
            torch.zeros((self.n_units, self.d_theta), dtype=torch.float64, device=device)
            if self.d_theta > 0 else None
        ]

        def factor_curv_u(
            u_vec: np.ndarray, h_vec: np.ndarray, z_ref: Optional[torch.Tensor]
        ) -> Tuple[Dict[str, Any], float, float, float, str, str, Dict[str, Any], bool]:
            """
            Evaluate and RCM-Cholesky-factorize Layer 2 curvature at `(u_vec, h_vec)`.
            Returns `(factor, logdet_H, damping_added, min_eig_raw, curv_used, curv_detail, curv_info, fallback_flag)`.
            """
            if self.q_u == 0:
                empty_f = {"kind": "dense", "L_perm": np.zeros((0, 0), dtype=np.float64), "perm": np.zeros(0, dtype=np.int64)}
                return empty_f, 0.0, 0.0, 0.0, use_curv, "empty", {}, False

            if use_curv == "ggn":
                H_g, det_g = self._eval_ggn_u(
                    u_vec, h_vec, Z_t, lw_adj_t, z_ref, device, unit_chunk_size=unit_chunk_size
                )
                fac, ld, damp, meig = _rcm_cholesky_dense_factor(H_g)
                return fac, ld, damp, meig, "ggn", det_g, {}, False

            if use_curv == "louis_ggn":
                if use_sparse:
                    u_tt = torch.as_tensor(u_vec, dtype=torch.float64, device=device)
                    h_tt = torch.as_tensor(h_vec, dtype=torch.float64, device=device)
                    fr = self._frozen_layer1(u_tt, h_tt, Z_t, lw_adj_t, z_ref, device)
                    gam_req = 1.0 if louis_gamma is None else float(louis_gamma)
                    H_sp, info = self._sparse_louis_ggn(
                        u_tt, h_tt, fr, hess_rows, hess_cols, color_groups, gamma=gam_req, include_prior=True
                    )
                    fac, ld, damp, meig = _rcm_cholesky_sparse(H_sp)
                    if louis_gamma is None and damp > 0.0 and can_fisher_mc:
                        H_f_sp = self._sparse_fisher_mc(
                            u_tt, h_tt, fr, hess_rows, hess_cols,
                            fisher_mc_draws=fisher_mc_draws, seed=seed,
                            unit_chunk_size=unit_chunk_size, colors=color_groups, include_prior=True,
                        )
                        fac_f, ld_f, damp_f, meig_f = _rcm_cholesky_sparse(H_f_sp)
                        info_f = dict(info)
                        info_f["fisher_mc_draws"] = int(fisher_mc_draws)
                        return fac_f, ld_f, damp_f, meig_f, "fisher_mc", "sparse_fisher_mc_fallback", info_f, True
                    return fac, ld, damp, meig, "louis_ggn", "sparse_louis_ggn", info, False

                parts = self._louis_parts(
                    u_vec, h_vec, Z_t, lw_adj_t, z_ref, device, unit_chunk_size=unit_chunk_size
                )
                tr_c = float(np.trace(parts["H_comp"]))
                imiss_ratio = float(np.trace(parts["I_miss"])) / tr_c if tr_c > 0 else float("nan")
                if louis_gamma is None:
                    gam, lam, whiten = self._louis_auto_gamma(parts["H_comp"], parts["I_miss"], parts["H_prior"])
                    H_raw = parts["H_comp"] - parts["I_miss"] + parts["H_prior"]
                    H_raw_sym = 0.5 * (H_raw + H_raw.T)
                    raw_not_pd = (gam < 1.0 - 1e-6) or (float(np.linalg.eigvalsh(H_raw_sym)[0]) <= 0.0)
                    info = {
                        "louis_gamma": gam,
                        "louis_lambda_max": lam,
                        "louis_whiten": whiten,
                        "imiss_trace_ratio": imiss_ratio,
                    }
                    if raw_not_pd and can_fisher_mc:
                        I_mc = self._fisher_mc(
                            u_vec, h_vec, Z_t, lw_adj_t, device,
                            n_draws=fisher_mc_draws, seed=seed, unit_chunk_size=unit_chunk_size,
                        )
                        H_f = I_mc + parts["H_prior"]
                        fac_f, ld_f, damp_f, meig_f = _rcm_cholesky_dense_factor(H_f)
                        info["fisher_mc_draws"] = int(fisher_mc_draws)
                        return fac_f, ld_f, damp_f, meig_f, "fisher_mc", "fisher_mc_fallback", info, True
                    H_l = parts["H_comp"] - gam * parts["I_miss"] + parts["H_prior"]
                    fac, ld, damp, meig = _rcm_cholesky_dense_factor(H_l)
                    return fac, ld, damp, meig, "louis_ggn", "louis_ggn", info, False

                gam = float(louis_gamma)
                info = {
                    "louis_gamma": gam,
                    "louis_lambda_max": float("nan"),
                    "louis_whiten": "fixed",
                    "imiss_trace_ratio": imiss_ratio,
                }
                H_l = parts["H_comp"] - gam * parts["I_miss"] + parts["H_prior"]
                fac, ld, damp, meig = _rcm_cholesky_dense_factor(H_l)
                return fac, ld, damp, meig, "louis_ggn", "louis_ggn", info, False

            if use_curv == "fisher_mc":
                u_tt = torch.as_tensor(u_vec, dtype=torch.float64, device=device)
                h_tt = torch.as_tensor(h_vec, dtype=torch.float64, device=device)
                if use_sparse:
                    fr = {"Z_t": Z_t, "lw_adj_t": lw_adj_t, "device": device}
                    H_f_sp = self._sparse_fisher_mc(
                        u_tt, h_tt, fr, hess_rows, hess_cols,
                        fisher_mc_draws=fisher_mc_draws, seed=seed,
                        unit_chunk_size=unit_chunk_size, colors=color_groups, include_prior=True,
                    )
                    fac, ld, damp, meig = _rcm_cholesky_sparse(H_f_sp)
                    return fac, ld, damp, meig, "fisher_mc", "sparse_fisher_mc", {"fisher_mc_draws": int(fisher_mc_draws)}, False

                H_p = self._eval_prior_hess_u(u_tt, h_tt, device).detach().cpu().numpy()
                I_mc = self._fisher_mc(
                    u_vec, h_vec, Z_t, lw_adj_t, device,
                    n_draws=fisher_mc_draws, seed=seed, unit_chunk_size=unit_chunk_size,
                )
                H_f = I_mc + H_p
                fac, ld, damp, meig = _rcm_cholesky_dense_factor(H_f)
                return fac, ld, damp, meig, "fisher_mc", "fisher_mc", {"fisher_mc_draws": int(fisher_mc_draws)}, False

            _, g0, _, z_new = self._eval_neg_log_post(u_vec, h_vec, Z_t, lw_adj_t, device, z_cache=z_ref, need_grad=True, newton_steps=2)

            def gu_fn(uv: np.ndarray) -> np.ndarray:
                _, gu, _, _ = self._eval_neg_log_post(uv, h_vec, Z_t, lw_adj_t, device, z_cache=z_new, need_grad=True, newton_steps=2)
                return gu

            H_obs = eval_colored_hessian(gu_fn, u_vec, hess_rows, hess_cols, color_groups, g0=g0)
            fac, ld, damp, meig = _rcm_cholesky_dense_factor(H_obs)
            return fac, ld, damp, meig, "hessian", "observed_hessian", {}, False

        def solve_layer2(h_vec: np.ndarray, u_start: np.ndarray, gtol: float = 1e-6, maxiter: int = 200):
            if self.q_u == 0:
                val, _, _, z_out = self._eval_neg_log_post(np.zeros(0), h_vec, Z_t, lw_adj_t, device, z_cache=z_anchor[0], need_grad=False)
                z_anchor[0] = z_out
                empty_f = {"kind": "dense", "L_perm": np.zeros((0, 0), dtype=np.float64), "perm": np.zeros(0, dtype=np.int64)}
                return -val, np.zeros(0), empty_f, z_out, True, None, 0.0, use_curv, "empty", {}, False

            z_cur = [z_anchor[0]]

            def obj_u(u_vec: np.ndarray):
                val, gu, _, z_new = self._eval_neg_log_post(u_vec, h_vec, Z_t, lw_adj_t, device, z_cache=z_cur[0], need_grad=True)
                z_cur[0] = z_new
                return val, gu

            r_u = optimize.minimize(
                obj_u, u_start.copy(), method="L-BFGS-B", jac=True,
                options={"ftol": 1e-10, "gtol": gtol, "maxiter": maxiter},
            )
            u_star = r_u.x
            z_anchor[0] = z_cur[0]
            factor, logdet_H, damping_added, min_eig_raw, curv_used, curv_detail, curv_info, fb_flag = factor_curv_u(
                u_star, h_vec, z_cur[0]
            )
            log_post_h = -float(r_u.fun) + 0.5 * self.q_u * _LOG_2PI - 0.5 * logdet_H
            ok_u = bool(r_u.success or r_u.status == 0)
            return log_post_h, u_star, factor, z_cur[0], ok_u, min_eig_raw, damping_added, curv_used, curv_detail, curv_info, fb_flag

        if self.dim_h == 0:
            h0 = np.zeros(0, dtype=np.float64)
            log_ev, u_hat, factor, z_hat, ok_u, min_eig_raw, damping_added, curv_used, curv_detail, curv_info, fb_flag = solve_layer2(
                h0, u_init, gtol=1e-6, maxiter=250
            )
            draws_u = _sample_from_rcm_factor(factor, u_hat, S_draws, rng)
            draws_h = np.zeros((S_draws, 0), dtype=np.float64)
            draws_nat = self._to_natural_batch(draws_u, draws_h, device)
            est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
            vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
            if draws_nat.shape[1] == 1:
                vc = np.array([[float(vc)]])
            unit_mean, unit_sd, unit_probs = self._compute_unit_scores(u_hat, h0, Z_t, lw_adj_t, z_hat, device)
            cov_u = _cov_from_rcm_factor(factor) if self.q_u <= 1000 else None
            return FitResult(
                par_names=par_names,
                estimate=est,
                sd=np.sqrt(np.maximum(np.diag(vc), 0.0)) if draws_nat.shape[1] > 0 else np.zeros(0),
                vcov=vc,
                draws=draws_nat,
                log_evidence=float(log_ev),
                converged=ok_u,
                unit_mean=unit_mean,
                unit_sd=unit_sd,
                unit_probs=unit_probs,
                diagnostics={
                    "method": "cvb",
                    "curvature": curv_used,
                    "curvature_requested": curvature_requested,
                    "curvature_used": curv_used,
                    "curvature_detail": curv_detail,
                    "sparse_used": bool(use_sparse),
                    "fallback_to_fisher_mc": bool(fb_flag),
                    "min_eig_raw": min_eig_raw,
                    "damping_added": float(damping_added),
                    "u_hat": u_hat.copy(),
                    "h_hat": h0.copy(),
                    "cov_u": cov_u,
                    "rcm_factor": factor,
                    "louis_gamma": curv_info.get("louis_gamma"),
                    "imiss_trace_ratio": curv_info.get("imiss_trace_ratio"),
                    "curvature_info": dict(curv_info),
                    "device": str(device),
                    "seed": int(seed),
                    "fit_sec": time.perf_counter() - t0,
                    "q_u": self.q_u,
                    "dim_h": 0,
                    "n_colors": len(color_groups),
                    "outer_method": "laplace",
                    "pareto_k_h": None,
                },
            )

        u_mode_anchor = [u_init.copy()]
        inner_maxit = max(120, 2 * self.q_u)

        def neg_marginal_h_opt(h_vec: np.ndarray) -> float:
            lp, u_s, _, _, _, _, _, _, _, _, _ = solve_layer2(h_vec, u_mode_anchor[0], gtol=1e-4, maxiter=inner_maxit)
            if np.all(np.isfinite(u_s)):
                u_mode_anchor[0] = u_s
            return -lp

        res_h = optimize.minimize(
            neg_marginal_h_opt, h_init, method="BFGS",
            options={"gtol": 2e-3, "eps": 2e-3, "maxiter": 25},
        )
        h_hat = res_h.x
        lp0, u_hat_mode, factor_mode, z_hat_mode, ok_mode, min_eig_raw, damping_added, curv_used, curv_detail, curv_info, fb_flag = solve_layer2(
            h_hat, u_mode_anchor[0], gtol=1e-6, maxiter=max(180, 3 * self.q_u)
        )
        f0 = -lp0

        def neg_marginal_h_fixed(h_vec: np.ndarray) -> float:
            lp, _, _, _, _, _, _, _, _, _, _ = solve_layer2(h_vec, u_hat_mode, gtol=1e-5, maxiter=inner_maxit)
            return -lp

        H_h = np.zeros((self.dim_h, self.dim_h), dtype=np.float64)
        eps_h = 3e-3
        for i in range(self.dim_h):
            ei = np.zeros(self.dim_h)
            ei[i] = eps_h
            fp = neg_marginal_h_fixed(h_hat + ei)
            fm = neg_marginal_h_fixed(h_hat - ei)
            H_h[i, i] = max((fp - 2.0 * f0 + fm) / (eps_h ** 2), 0.25)
            for j in range(i + 1, self.dim_h):
                ej = np.zeros(self.dim_h)
                ej[j] = eps_h
                fpp = neg_marginal_h_fixed(h_hat + ei + ej)
                fpm = neg_marginal_h_fixed(h_hat + ei - ej)
                fmp = neg_marginal_h_fixed(h_hat - ei + ej)
                fmm = neg_marginal_h_fixed(h_hat - ei - ej)
                H_h[i, j] = H_h[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps_h ** 2)
        eigvals, eigvecs = np.linalg.eigh(0.5 * (H_h + H_h.T))
        H_h_pd = eigvecs @ np.diag(np.maximum(eigvals, 0.25)) @ eigvecs.T
        V_h = np.linalg.inv(H_h_pd)
        S_h = linalg.cholesky(0.5 * (V_h + V_h.T), lower=True)
        log_det_S = float(np.sum(np.log(np.diag(S_h))))

        use_method = outer_method if outer_method != "auto" else ("aghq" if self.dim_h <= 3 else "psis")
        pareto_k = None
        if use_method == "aghq":
            n_pt = outer_gh if self.dim_h <= 2 else min(outer_gh, 3)
            Z_h, lw_h = gh_grid_nd(self.dim_h, n_pt)
            H_nodes = h_hat[None, :] + Z_h @ S_h.T
            M = H_nodes.shape[0]
            log_posts = np.zeros(M)
            u_stars = np.zeros((M, self.q_u))
            factor_list: List[Dict[str, Any]] = []
            for m in range(M):
                lp_m, u_m, fac_m, _, _, _, _, _, _, _, _ = solve_layer2(H_nodes[m], u_hat_mode, gtol=1e-6, maxiter=120)
                log_posts[m] = lp_m
                u_stars[m] = u_m
                factor_list.append(fac_m)
            log_phi_h = -0.5 * np.sum(Z_h ** 2, axis=1) - 0.5 * self.dim_h * _LOG_2PI
            log_unnorm = log_posts + log_det_S + lw_h - log_phi_h
            mx = float(np.max(log_unnorm))
            log_ev = mx + float(np.log(np.sum(np.exp(log_unnorm - mx))))
            weights = np.exp(log_unnorm - log_ev)
        else:
            df_t = 6.0
            half_M = max(32, int(M_psis) // 2)
            M_norm = half_M // 2
            M_t = half_M - M_norm
            w_mix_norm = float(M_norm) / float(half_M)
            w_mix_t = float(M_t) / float(half_M)
            z_norm_half = rng.standard_normal((M_norm, self.dim_h))
            z_t_raw = rng.standard_normal((M_t, self.dim_h))
            chi_t = rng.chisquare(df_t, size=(M_t, 1))
            Z_half = np.vstack([z_norm_half, z_t_raw / np.sqrt(chi_t / df_t)])
            Z_all = np.vstack([Z_half, -Z_half])
            M = Z_all.shape[0]
            r2 = np.sum(Z_all ** 2, axis=1)
            lp_n = -0.5 * r2 - 0.5 * self.dim_h * _LOG_2PI
            lp_t = (
                math.lgamma(0.5 * (df_t + self.dim_h)) - math.lgamma(0.5 * df_t)
                - 0.5 * self.dim_h * math.log(df_t * math.pi)
                - 0.5 * (df_t + self.dim_h) * np.log1p(r2 / df_t)
            )
            log_q_h = np.logaddexp(math.log(w_mix_norm) + lp_n, math.log(w_mix_t) + lp_t) - log_det_S
            H_nodes = h_hat[None, :] + Z_all @ S_h.T
            log_posts = np.zeros(M)
            u_stars = np.zeros((M, self.q_u))
            factor_list = []
            for m in range(M):
                lp_m, u_m, fac_m, _, _, _, _, _, _, _, _ = solve_layer2(H_nodes[m], u_hat_mode, gtol=1e-6, maxiter=100)
                log_posts[m] = lp_m
                u_stars[m] = u_m
                factor_list.append(fac_m)
            weights, pareto_k, log_ev = psis_smooth_log_weights(log_posts - log_q_h)
            if pareto_k is not None and pareto_k > float(k_stop):
                raise RuntimeError(f"PSIS Pareto k_hat = {pareto_k:.3f} exceeds k_stop = {k_stop:.2f}.")

        idx_s = rng.choice(M, size=S_draws, replace=True, p=weights)
        draws_h = H_nodes[idx_s]
        draws_u = np.zeros((S_draws, self.q_u), dtype=np.float64)
        for m in np.unique(idx_s):
            rows_m = np.where(idx_s == m)[0]
            draws_u[rows_m] = _sample_from_rcm_factor(factor_list[m], u_stars[m], len(rows_m), rng)

        draws_nat = self._to_natural_batch(draws_u, draws_h, device)
        est = draws_nat.mean(axis=0)
        vc = np.cov(draws_nat, rowvar=False)
        if draws_nat.shape[1] == 1:
            vc = np.array([[float(vc)]])

        unit_mean, unit_sd, unit_probs = self._compute_unit_scores(u_hat_mode, h_hat, Z_t, lw_adj_t, z_hat_mode, device)
        cov_u = _cov_from_rcm_factor(factor_mode) if self.q_u <= 1000 else None
        outer_ok = bool(ok_mode and np.isfinite(log_ev))
        return FitResult(
            par_names=par_names,
            estimate=est,
            sd=np.sqrt(np.maximum(np.diag(vc), 0.0)),
            vcov=vc,
            draws=draws_nat,
            log_evidence=float(log_ev),
            converged=outer_ok,
            unit_mean=unit_mean,
            unit_sd=unit_sd,
            unit_probs=unit_probs,
            diagnostics={
                "method": "cvb",
                "curvature": curv_used,
                "curvature_requested": curvature_requested,
                "curvature_used": curv_used,
                "curvature_detail": curv_detail,
                "sparse_used": bool(use_sparse),
                "fallback_to_fisher_mc": bool(fb_flag),
                "min_eig_raw": min_eig_raw,
                "damping_added": float(damping_added),
                "u_hat": u_hat_mode.copy(),
                "h_hat": h_hat.copy(),
                "cov_u": cov_u,
                "rcm_factor": factor_mode,
                "louis_gamma": curv_info.get("louis_gamma"),
                "imiss_trace_ratio": curv_info.get("imiss_trace_ratio"),
                "curvature_info": dict(curv_info),
                "device": str(device),
                "seed": int(seed),
                "fit_sec": time.perf_counter() - t0,
                "q_u": self.q_u,
                "dim_h": self.dim_h,
                "n_colors": len(color_groups),
                "outer_method": use_method,
                "outer_nodes": int(M),
                "pareto_k_h": pareto_k,
            },
        )

    def _fit_vi(
        self,
        method: str,
        K: int,
        steps: int,
        lr: float,
        S_draws: int,
        n_gh: int = 11,
        seed: int = 1,
        device: Optional[torch.device] = None,
    ) -> FitResult:
        if device is None:
            device = resolve_device("cpu")
        t0 = time.perf_counter()
        S_draws = max(2, int(S_draws))
        rng = np.random.default_rng(int(seed))
        gen = torch.Generator(device=device).manual_seed(int(seed))
        par_names = self._build_par_names()

        u_init, h_init = self._smart_init(seed=seed)
        K_mc = max(1, int(K))
        is_gvaq = (method == "gvaq")
        is_iw = (method == "iwvi")
        use_iw_bound = is_iw and (K_mc > 1)
        if is_gvaq and self.d_theta > 3:
            raise ValueError(f"gvaq() requires d_theta <= 3 (got {self.d_theta}); use iwvi().")

        if self.d_theta == 0:
            # Mean-field Gaussian VI directly on (u, h) (with exact discrete Layer 1 enumeration if n_states > 0)
            d_tot = self.q_u + self.dim_h
            mu_all = torch.tensor(np.concatenate([u_init, h_init]), dtype=torch.float64, device=device, requires_grad=True)
            lsd_all = torch.full((d_tot,), -1.0, dtype=torch.float64, device=device, requires_grad=True)
            opt = torch.optim.Adam([mu_all, lsd_all], lr=float(lr))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)
            elbo_val = float("-inf")
            lat_disc = self._build_disc_latents(device) if self.n_states > 0 else None
            for _ in range(int(steps)):
                opt.zero_grad()
                lsd_c = torch.clamp(lsd_all, -6.0, 2.0)
                sd_c = torch.exp(lsd_c)
                eps = torch.randn((K_mc, d_tot), generator=gen, dtype=torch.float64, device=device)
                elbos = []
                for k_i in range(K_mc):
                    th_k = mu_all + sd_c * eps[k_i]
                    uk = th_k[: self.q_u]
                    hk = th_k[self.q_u :]
                    params, modules, lp_u, lp_h = self._unpack_env(uk, hk, device)
                    if self.n_states > 0 and lat_disc is not None:
                        ll_ic = self._call_ll(params, lat_disc, modules)
                        while ll_ic.ndim > 2:
                            ll_ic = ll_ic.sum(dim=-1)
                        log_pi = self._eval_disc_log_prior(params, modules, device)
                        if log_pi.ndim == 1:
                            log_pi = log_pi.unsqueeze(0)
                        ll = torch.logsumexp(ll_ic + log_pi, dim=1).sum()
                    else:
                        ll = self._call_ll(params, {}, modules).sum()
                    elbos.append(ll + lp_u + lp_h)
                ent = 0.5 * d_tot * (1.0 + _LOG_2PI) + lsd_c.sum()
                elbo = torch.stack(elbos).mean() + ent
                (-elbo).backward()
                torch.nn.utils.clip_grad_norm_([mu_all, lsd_all], max_norm=20.0)
                opt.step()
                sched.step()
                elbo_val = float(elbo.item())
            mu_np = mu_all.detach().cpu().numpy()
            sd_np = np.exp(np.clip(lsd_all.detach().cpu().numpy(), -6.0, 2.0))
            draws_all = mu_np[None, :] + sd_np[None, :] * rng.standard_normal((S_draws, d_tot))
            draws_nat = self._to_natural_batch(draws_all[:, : self.q_u], draws_all[:, self.q_u :], device)
            est = draws_nat.mean(axis=0)
            vc = np.cov(draws_nat, rowvar=False)
            if draws_nat.shape[1] == 1:
                vc = np.array([[float(vc)]])
            unit_mean, unit_sd, unit_probs = self._compute_unit_scores(
                mu_np[: self.q_u], mu_np[self.q_u :], None, None, None, device
            )
            return FitResult(
                par_names=par_names,
                estimate=est,
                sd=np.sqrt(np.maximum(np.diag(vc), 0.0)),
                vcov=vc,
                draws=draws_nat,
                log_evidence=elbo_val,
                converged=bool(math.isfinite(elbo_val)),
                unit_mean=unit_mean,
                unit_sd=unit_sd,
                unit_probs=unit_probs,
                diagnostics={
                    "method": method, "device": str(device), "seed": int(seed),
                    "fit_sec": time.perf_counter() - t0, "q_u": self.q_u, "dim_h": self.dim_h, "steps": int(steps),
                },
            )

        u_param = torch.tensor(u_init, dtype=torch.float64, device=device, requires_grad=(self.q_u > 0))
        h_param = torch.tensor(h_init, dtype=torch.float64, device=device, requires_grad=(self.dim_h > 0))
        mu_z = torch.zeros((self.n_units, self.d_theta), dtype=torch.float64, device=device, requires_grad=True)
        log_sd_z = torch.full((self.n_units, self.d_theta), -0.3, dtype=torch.float64, device=device, requires_grad=True)

        Z_gh_t: Optional[torch.Tensor] = None
        w_gh_t: Optional[torch.Tensor] = None
        if is_gvaq:
            Z_np, lw_np = gh_grid_nd(self.d_theta, int(n_gh))
            Z_gh_t = torch.as_tensor(Z_np, dtype=torch.float64, device=device)
            w_gh_t = torch.exp(torch.as_tensor(lw_np, dtype=torch.float64, device=device))
            w_gh_t = w_gh_t / w_gh_t.sum()

        recent_elbo: List[float] = []
        if is_gvaq:
            assert Z_gh_t is not None and w_gh_t is not None
            n_mu = self.n_units * self.d_theta
            x0 = np.concatenate([
                u_init.astype(np.float64),
                h_init.astype(np.float64),
                np.zeros(n_mu, dtype=np.float64),
                np.full(n_mu, -0.3, dtype=np.float64),
            ])
            bounds = [(None, None)] * (self.q_u + self.dim_h + n_mu) + [(-5.0, 2.5)] * n_mu

            def _m_gvaq_obj(x_vec: np.ndarray) -> Tuple[float, np.ndarray]:
                xt = torch.tensor(x_vec, dtype=torch.float64, device=device, requires_grad=True)
                off = 0
                ut = xt[off : off + self.q_u]; off += self.q_u
                ht = xt[off : off + self.dim_h]; off += self.dim_h
                mt = xt[off : off + n_mu].view(self.n_units, self.d_theta); off += n_mu
                lsdt = xt[off : off + n_mu].view(self.n_units, self.d_theta)
                sdt = torch.exp(lsdt)
                params, modules, lp_u, lp_h = self._unpack_env(ut, ht, device)
                z_s = mt.unsqueeze(1) + sdt.unsqueeze(1) * Z_gh_t.unsqueeze(0)
                lj = self._unit_log_joint(z_s, params, modules, device)
                ent_i = 0.5 * self.d_theta * (1.0 + _LOG_2PI) + lsdt.sum(dim=1)
                elbo = ((lj * w_gh_t.unsqueeze(0)).sum(dim=1) + ent_i).sum() + lp_u + lp_h
                neg = -elbo
                if not bool(torch.isfinite(neg).item()):
                    return 1e30, np.zeros_like(x_vec)
                g = torch.autograd.grad(neg, xt, allow_unused=True)[0]
                g_np = np.zeros_like(x_vec) if g is None else g.detach().cpu().numpy().astype(np.float64, copy=False)
                if not np.all(np.isfinite(g_np)):
                    return 1e30, np.zeros_like(x_vec)
                return float(neg.item()), g_np

            res_opt = optimize.minimize(
                _m_gvaq_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                options={"maxiter": max(50, int(steps)), "ftol": 1e-10, "gtol": 1e-5},
            )
            x_hat = res_opt.x
            off = 0
            u_hat = x_hat[off : off + self.q_u].copy(); off += self.q_u
            h_hat = x_hat[off : off + self.dim_h].copy(); off += self.dim_h
            mu_det = torch.tensor(x_hat[off : off + n_mu].reshape(self.n_units, self.d_theta), dtype=torch.float64, device=device)
            off += n_mu
            lsd_det = torch.tensor(np.clip(x_hat[off : off + n_mu].reshape(self.n_units, self.d_theta), -5.0, 2.5), dtype=torch.float64, device=device)
            sd_det = torch.exp(lsd_det)
            u_param = torch.tensor(u_hat, dtype=torch.float64, device=device)
            h_param = torch.tensor(h_hat, dtype=torch.float64, device=device)
            recent_elbo.append(float(-res_opt.fun))
            z_h_fixed = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * Z_gh_t.unsqueeze(0)
            lq_h_fixed = None
        else:
            opt_params = [mu_z, log_sd_z] + ([u_param] if self.q_u > 0 else []) + ([h_param] if self.dim_h > 0 else [])
            opt = torch.optim.Adam(opt_params, lr=float(lr))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)

            for _ in range(int(steps)):
                opt.zero_grad()
                params, modules, lp_u, lp_h = self._unpack_env(u_param, h_param, device)
                lsd_b = torch.clamp(log_sd_z, -5.0, 2.5)
                sd_b = torch.exp(lsd_b)
                eps = torch.randn((self.n_units, K_mc, self.d_theta), generator=gen, dtype=torch.float64, device=device)
                z_s = mu_z.unsqueeze(1) + sd_b.unsqueeze(1) * eps
                lj = self._unit_log_joint(z_s, params, modules, device)
                if use_iw_bound:
                    log_q = -0.5 * (eps ** 2).sum(dim=2) - lsd_b.sum(dim=1, keepdim=True) - 0.5 * self.d_theta * _LOG_2PI
                    unit_obj = (torch.logsumexp(lj - log_q, dim=1) - math.log(float(K_mc))).sum()
                else:
                    ent_i = 0.5 * self.d_theta * (1.0 + _LOG_2PI) + lsd_b.sum(dim=1)
                    unit_obj = (lj.mean(dim=1) + ent_i).sum()
                elbo = unit_obj + lp_u + lp_h
                (-elbo).backward()
                torch.nn.utils.clip_grad_norm_(opt_params, max_norm=20.0)
                opt.step()
                sched.step()
                recent_elbo.append(float(elbo.item()))

            u_hat = u_param.detach().cpu().numpy()
            h_hat = h_param.detach().cpu().numpy()
            mu_det = mu_z.detach()
            lsd_det = torch.clamp(log_sd_z.detach(), -5.0, 2.5)
            sd_det = torch.exp(lsd_det)
            eps_h = torch.randn((self.n_units, max(16, K_mc), self.d_theta), generator=gen, dtype=torch.float64, device=device)
            z_h_fixed = mu_det.unsqueeze(1) + sd_det.unsqueeze(1) * eps_h
            lq_h_fixed = -0.5 * (eps_h ** 2).sum(dim=2) - lsd_det.sum(dim=1, keepdim=True) - 0.5 * self.d_theta * _LOG_2PI

        def _m_vi_obj(lj_e: torch.Tensor) -> torch.Tensor:
            if is_gvaq:
                assert w_gh_t is not None
                return (lj_e * w_gh_t.unsqueeze(0)).sum(dim=1)
            if use_iw_bound:
                assert lq_h_fixed is not None
                return torch.logsumexp(lj_e - lq_h_fixed, dim=1) - math.log(float(z_h_fixed.shape[1]))
            return lj_e.mean(dim=1)

        if self.q_u > 0:
            h_det_t = h_param.detach()

            def grad_u_vi(u_vec: np.ndarray) -> np.ndarray:
                ut = torch.as_tensor(u_vec, dtype=torch.float64, device=device).clone().requires_grad_(True)
                p_e, m_e, lp_u_e, lp_h_e = self._unpack_env(ut, h_det_t, device)
                lj_e = self._unit_log_joint(z_h_fixed, p_e, m_e, device)
                u_e = _m_vi_obj(lj_e)
                obj_e = u_e.sum() + lp_u_e + lp_h_e
                g = torch.autograd.grad(-obj_e, ut, allow_unused=True)[0]
                return np.zeros(self.q_u) if g is None else g.detach().cpu().numpy()

            rows, cols = probe_hessian_sparsity(grad_u_vi, u_hat)
            colors = greedy_distance2_coloring(self.q_u, rows, cols)
            H_u = eval_colored_hessian(grad_u_vi, u_hat, rows, cols, colors)
            L_perm, perm, _ = rcm_cholesky(H_u)
            draws_u = sample_from_rcm_cholesky(L_perm, perm, u_hat, S_draws, rng)
        else:
            draws_u = np.zeros((S_draws, 0), dtype=np.float64)

        if self.dim_h > 0:
            u_det_t = u_param.detach()

            def grad_h_vi(h_vec: np.ndarray) -> np.ndarray:
                ht = torch.as_tensor(h_vec, dtype=torch.float64, device=device).clone().requires_grad_(True)
                p_e, m_e, lp_u_e, lp_h_e = self._unpack_env(u_det_t, ht, device)
                lj_e = self._unit_log_joint(z_h_fixed, p_e, m_e, device)
                u_e = _m_vi_obj(lj_e)
                obj_e = u_e.sum() + lp_u_e + lp_h_e
                g = torch.autograd.grad(-obj_e, ht, allow_unused=True)[0]
                return np.zeros(self.dim_h) if g is None else g.detach().cpu().numpy()

            g0_h = grad_h_vi(h_hat)
            H_h = np.zeros((self.dim_h, self.dim_h), dtype=np.float64)
            eps_fd = 1e-4
            for i in range(self.dim_h):
                dh = np.zeros(self.dim_h, dtype=np.float64)
                dh[i] = eps_fd
                H_h[:, i] = (grad_h_vi(h_hat + dh) - g0_h) / eps_fd
            H_h = 0.5 * (H_h + H_h.T)
            Lh_perm, ph_perm, _ = rcm_cholesky(H_h)
            draws_h = sample_from_rcm_cholesky(Lh_perm, ph_perm, h_hat, S_draws, rng)
        else:
            draws_h = np.zeros((S_draws, 0), dtype=np.float64)

        draws_nat = self._to_natural_batch(draws_u, draws_h, device)
        est = draws_nat.mean(axis=0) if draws_nat.shape[1] > 0 else np.zeros(0)
        vc = np.cov(draws_nat, rowvar=False) if draws_nat.shape[1] > 0 else np.zeros((0, 0))
        if draws_nat.shape[1] == 1:
            vc = np.array([[float(vc)]])

        with torch.no_grad():
            p_env, _, _, _ = self._unpack_env(u_param.detach(), h_param.detach(), device)
            l1_mu = self._build_latents(mu_det.unsqueeze(1), p_env, device)
            l1_hi = self._build_latents((mu_det + sd_det).unsqueeze(1), p_env, device)
            means, sds = [], []
            for ls in self._latents:
                mv = l1_mu[ls.name][:, 0]
                sv = torch.abs(l1_hi[ls.name][:, 0] - mv)
                if mv.ndim == 1:
                    means.append(mv.cpu().numpy())
                    sds.append(sv.cpu().numpy())
                else:
                    mv2 = mv.reshape(self.n_units, -1)
                    sv2 = sv.reshape(self.n_units, -1)
                    for cc in range(mv2.shape[1]):
                        means.append(mv2[:, cc].cpu().numpy())
                        sds.append(sv2[:, cc].cpu().numpy())
            unit_mean = np.column_stack(means)
            unit_sd = np.column_stack(sds)

        final_elbo = recent_elbo[-1] if recent_elbo else float("nan")
        return FitResult(
            par_names=par_names,
            estimate=est,
            sd=np.sqrt(np.maximum(np.diag(vc), 0.0)) if draws_nat.shape[1] > 0 else np.zeros(0),
            vcov=vc,
            draws=draws_nat,
            log_evidence=final_elbo,
            converged=bool(math.isfinite(final_elbo)),
            unit_mean=unit_mean,
            unit_sd=unit_sd,
            diagnostics={
                "method": method,
                "device": str(device),
                "seed": int(seed),
                "fit_sec": time.perf_counter() - t0,
                "q_u": self.q_u,
                "dim_h": self.dim_h,
                "steps": int(steps),
            },
        )
