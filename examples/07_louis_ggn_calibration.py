"""
Example 07: Louis-GGN curvature calibration for monotonic neural IRT (function-space study).

Question: does the complete-data GGN under-cover because it ignores the Layer 1 missing
information (Louis 1982)?  All Gaussian methods use the SAME MAP u_hat and differ only in the
Layer 2 precision matrix; every comparison is made in FUNCTION space (ICC values on a theta
grid), never in weight space (hidden-unit permutations make weights non-identified).

Data-generating process: identical to example 05 (asymmetric cloglog / log-log ICCs,
N_train = 350, N_test = 150, J = 8, MonotonicICCNet with 4 hidden units, AGHQ n_gh = 15).

Methods (precision of the Gaussian posterior over u at u_hat):
  1. Observed Hessian            (package curvature="hessian")
  2. Complete-data GGN           (package curvature="ggn")             H_comp + H_prior
  3. Empirical Fisher / BHHH     (sum_i g_i g_i^T + H_prior)
  4. Louis-GGN gamma = 1         (H_comp - I_miss + H_prior, minimal jitter if indefinite)
  5. Louis-GGN auto gamma        (package curvature="louis_ggn")
  6. Exact expected marg. Fisher (2^8 = 256 response-pattern enumeration) + H_prior
  7. MC expected marg. Fisher    (package curvature="fisher_mc", M = 32)
  8. Collapsed HMC reference     (4 chains, dense mass matrix, on the GH-marginalised posterior)

Setting B (primary): sigma_w fixed at 1.0 (no Layer 3) on R replicate datasets (seeds 1..R).
Setting A (secondary): sigma_w ~ HalfNormal(1.5) integrated by the outer Layer 3 AGHQ (dataset seed 1).

Raw per-replicate numbers go to py_jaba_bench/louis_ggn_calibration.csv.
"""

from __future__ import annotations

import csv
import itertools
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg, optimize, special, stats

import pyjaba as pj
from pyjaba.model import _jacobian

torch.set_default_dtype(torch.float64)

N_TRAIN, N_TEST, J, N_HID = 350, 150, 8, 4
N_GH = 15                       # Layer 1 AGHQ nodes (package fits)
N_GH_HMC = 101                  # fixed GH nodes for the HMC target (log-lik error ~1e-5 at u_hat)
THETA_GRID = np.linspace(-3.0, 3.0, 41)
S_GAUSS = 4000                  # Gaussian pushforward draws per method
HMC_CHAINS, HMC_WARMUP, HMC_SAMPLES = 4, 1000, 2000
FISHER_MC_DRAWS = 32
SIGMA_W_FIXED = 1.0
R_REPLICATES = int(os.environ.get("PYJABA_EX07_R", "5"))
RUN_SETTING_A = os.environ.get("PYJABA_EX07_A", "1") == "1"
DEV = torch.device("cpu")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CSV_PATH = os.path.join(ROOT, "py_jaba_bench", "louis_ggn_calibration.csv")


# ---------------------------------------------------------------------------
# Model pieces (identical to example 05)
# ---------------------------------------------------------------------------

class MonotonicICCNet(torch.nn.Module):
    """Strictly increasing neural ICC: theta [..., 1] -> item logits [..., J]."""

    def __init__(self, n_items: int, n_hidden: int = 4):
        super().__init__()
        self.raw_w1 = torch.nn.Parameter(torch.zeros(n_hidden, 1))
        self.b1 = torch.nn.Parameter(torch.zeros(n_hidden))
        self.raw_w2 = torch.nn.Parameter(torch.zeros(n_items, n_hidden))
        self.b2 = torch.nn.Parameter(torch.zeros(n_items))
        self.raw_skip = torch.nn.Parameter(torch.zeros(n_items))

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        w1 = F.softplus(self.raw_w1)
        w2 = F.softplus(self.raw_w2)
        a_skip = F.softplus(self.raw_skip)
        h = torch.tanh(F.linear(theta, w1, self.b1))
        return F.linear(h, w2, self.b2) + theta * a_skip


def true_asymmetric_icc(theta: np.ndarray) -> np.ndarray:
    th = np.asarray(theta, dtype=np.float64)[:, None]
    a_vals = np.array([1.65, 1.80, 1.55, 1.75, 1.65, 1.80, 1.55, 1.75])
    b_vals = np.array([-0.80, -0.25, 0.30, 0.80, -0.80, -0.25, 0.30, 0.80])
    probs = np.empty((th.shape[0], 8))
    for j in range(4):
        probs[:, j] = -np.expm1(-np.exp(np.clip(a_vals[j] * (th[:, 0] - b_vals[j]), -20.0, 10.0)))
    for j in range(4, 8):
        probs[:, j] = np.exp(-np.exp(np.clip(-a_vals[j] * (th[:, 0] - b_vals[j]), -20.0, 10.0)))
    return np.clip(probs, 1e-9, 1.0 - 1e-9)


def simulate(seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    th_tr = rng.normal(0.0, 1.0, size=N_TRAIN)
    th_te = rng.normal(0.0, 1.0, size=N_TEST)
    y_tr = rng.binomial(1, true_asymmetric_icc(th_tr)).astype(np.float64)
    y_te = rng.binomial(1, true_asymmetric_icc(th_te)).astype(np.float64)
    return {"theta_train": th_tr, "theta_test": th_te, "y_train": y_tr, "y_test": y_te}


def build_model(y: np.ndarray, setting: str) -> pj.Model:
    torch.manual_seed(2026)
    net = MonotonicICCNet(n_items=J, n_hidden=N_HID)
    m = pj.Model(n_units=y.shape[0], name=f"monotonic_neural_irt_{setting}")
    if setting == "A":
        m.hyper("sigma_w", pj.HalfNormal(1.5))
        m.latent("theta", pj.Normal(0.0, 1.0))
        m.add_module("icc_net", net, prior_sd="sigma_w")
    else:
        m.latent("theta", pj.Normal(0.0, 1.0))
        m.add_module("icc_net", net, prior_sd=SIGMA_W_FIXED)
    y_t = torch.as_tensor(y, dtype=torch.float64)

    @m.predictor(family="bernoulli_logit", y=y_t)
    def eta_fn(params, latent, modules):
        return modules["icc_net"](latent["theta"].unsqueeze(-1))

    return m


# ---------------------------------------------------------------------------
# Batched network evaluation directly from flat weight vectors U [S, 56]
# ---------------------------------------------------------------------------

def eta_batch(U: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
    """Item logits [S, G, J] for weight vectors U [S, q_u] at abilities th [G]."""
    S = U.shape[0]
    o = 0
    raw_w1 = U[:, o:o + N_HID]; o += N_HID
    b1 = U[:, o:o + N_HID]; o += N_HID
    raw_w2 = U[:, o:o + J * N_HID].reshape(S, J, N_HID); o += J * N_HID
    b2 = U[:, o:o + J]; o += J
    raw_skip = U[:, o:o + J]
    h = torch.tanh(th[None, :, None] * F.softplus(raw_w1)[:, None, :] + b1[:, None, :])  # [S, G, H]
    eta = torch.einsum("sgh,sjh->sgj", h, F.softplus(raw_w2)) + b2[:, None, :]
    return eta + th[None, :, None] * F.softplus(raw_skip)[:, None, :]


def icc_draws(U: np.ndarray, theta: np.ndarray, chunk: int = 2000) -> np.ndarray:
    th = torch.as_tensor(theta, dtype=torch.float64)
    out = []
    with torch.no_grad():
        for s0 in range(0, U.shape[0], chunk):
            out.append(torch.sigmoid(eta_batch(torch.as_tensor(U[s0:s0 + chunk]), th)).numpy())
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# Collapsed log posterior on fixed GH nodes (batched over chains) + dense-mass HMC
# ---------------------------------------------------------------------------

def make_collapsed_log_post(y: np.ndarray, setting: str) -> Callable[[torch.Tensor], torch.Tensor]:
    pats, counts = np.unique(y, axis=0, return_counts=True)
    P_t = torch.as_tensor(pats)
    c_t = torch.as_tensor(counts.astype(np.float64))
    z, lw = pj.gh_rule_standard_normal(N_GH_HMC)
    z_t, lw_t = torch.as_tensor(z), torch.as_tensor(lw)
    q_u = 2 * N_HID + J * N_HID + 2 * J  # 56 for J = 8, H = 4

    def log_post(Q: torch.Tensor) -> torch.Tensor:
        U = Q[:, :q_u]
        eta = eta_batch(U, z_t)                                                      # [C, Qn, J]
        ll = torch.einsum("kj,cqj->ckq", P_t, eta) - F.softplus(eta).sum(-1)[:, None, :]
        log_lik = (torch.logsumexp(ll + lw_t[None, None, :], dim=2) * c_t[None, :]).sum(1)
        if setting == "A":
            h = Q[:, q_u]
            sig = torch.exp(h)
            lp_u = -0.5 * (U ** 2).sum(1) / sig ** 2 - q_u * h - 0.5 * q_u * math.log(2.0 * math.pi)
            lp_h = math.log(2.0) - 0.5 * math.log(2.0 * math.pi) - math.log(1.5) - 0.5 * (sig / 1.5) ** 2 + h
            return log_lik + lp_u + lp_h
        lp_u = -0.5 * (U ** 2).sum(1) / SIGMA_W_FIXED ** 2 - q_u * math.log(SIGMA_W_FIXED) - 0.5 * q_u * math.log(2.0 * math.pi)
        return log_lik + lp_u

    return log_post


def run_hmc(
    log_post: Callable[[torch.Tensor], torch.Tensor],
    q_center: np.ndarray,
    Sigma0: np.ndarray,
    n_chains: int,
    n_warmup: int,
    n_samples: int,
    seed: int,
    target_accept: float = 0.7,
    traj_len: float = 2.0,
) -> Dict[str, Any]:
    """Vectorized multi-chain HMC with dense mass-matrix adaptation and per-chain dual averaging."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d = q_center.size

    def vg(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        qt = torch.tensor(q, requires_grad=True)
        lp = log_post(qt)
        g = torch.autograd.grad(lp.sum(), qt)[0]
        return lp.detach().numpy(), g.numpy()

    Sigma = 0.5 * (Sigma0 + Sigma0.T)
    Lc = linalg.cholesky(Sigma, lower=True)
    q = q_center[None, :] + rng.standard_normal((n_chains, d)) @ Lc.T          # overdispersed-ish init
    lp, g = vg(q)
    bad = ~np.isfinite(lp)
    if np.any(bad):
        q[bad] = q_center
        lp, g = vg(q)

    eps = np.full(n_chains, 0.2)
    mu = np.log(10.0 * eps)
    h_bar = np.zeros(n_chains)
    log_eps_bar = np.zeros(n_chains)
    t_da = 0
    n_leap = int(np.clip(math.ceil(traj_len / 0.2), 4, 100))
    w_start, w_upd = int(0.15 * n_warmup), [int(0.45 * n_warmup), int(0.85 * n_warmup)]
    buf: List[np.ndarray] = []
    draws = np.empty((n_chains, n_samples, d))
    lps = np.empty((n_chains, n_samples))
    acc_sum = np.zeros(n_chains)
    n_div = 0
    for it in range(n_warmup + n_samples):
        L_it = int(rng.integers(max(1, n_leap // 2), n_leap + 1))
        zt = rng.standard_normal((n_chains, d))
        p0 = linalg.solve_triangular(Lc.T, zt.T, lower=False).T                 # p ~ N(0, Sigma^{-1})
        kin0 = 0.5 * np.sum((p0 @ Lc) ** 2, axis=1)
        qn, pn, gn = q.copy(), p0 + 0.5 * eps[:, None] * g, g.copy()
        ok = np.ones(n_chains, dtype=bool)
        lpn = lp.copy()
        for lf in range(L_it):
            qn = qn + eps[:, None] * (pn @ Sigma)
            lpn, gn = vg(qn)
            fin = np.isfinite(lpn) & np.all(np.isfinite(gn), axis=1)
            ok &= fin
            gn = np.where(fin[:, None], gn, 0.0)
            lpn = np.where(fin, lpn, -np.inf)
            pn = pn + (eps[:, None] if lf < L_it - 1 else 0.5 * eps[:, None]) * gn
        kin1 = 0.5 * np.sum((pn @ Lc) ** 2, axis=1)
        log_acc = np.where(ok, (lpn - kin1) - (lp - kin0), -np.inf)
        log_acc = np.where(np.isfinite(log_acc), log_acc, -np.inf)
        acc_prob = np.exp(np.minimum(0.0, log_acc))
        n_div += int(np.sum(log_acc < -1000.0))
        accept = rng.random(n_chains) < acc_prob
        q = np.where(accept[:, None], qn, q)
        lp = np.where(accept, lpn, lp)
        g = np.where(accept[:, None], gn, g)
        if it < n_warmup:
            t_da += 1
            w = 1.0 / (t_da + 10.0)
            h_bar = (1.0 - w) * h_bar + w * (target_accept - acc_prob)
            log_eps = mu - (math.sqrt(t_da) / 0.05) * h_bar
            eps = np.clip(np.exp(log_eps), 1e-4, 2.0)
            kap = t_da ** -0.75
            log_eps_bar = kap * log_eps + (1.0 - kap) * log_eps_bar
            if it >= w_start:
                buf.append(q.copy())
            if it in w_upd:
                B = np.concatenate(buf, axis=0)
                n_b = B.shape[0]
                S_hat = np.cov(B, rowvar=False)
                Sigma = (n_b / (n_b + 5.0)) * S_hat + 1e-3 * (5.0 / (n_b + 5.0)) * np.eye(d)
                Sigma = 0.5 * (Sigma + Sigma.T)
                Lc = linalg.cholesky(Sigma, lower=True)
                buf = []
                eps = np.exp(log_eps_bar)
                mu = np.log(10.0 * eps)
                h_bar[:] = 0.0
                log_eps_bar[:] = 0.0
                t_da = 0
                n_leap = int(np.clip(math.ceil(traj_len / float(np.median(eps))), 4, 100))
            if it == n_warmup - 1:
                eps = np.exp(log_eps_bar)
                n_leap = int(np.clip(math.ceil(traj_len / float(np.median(eps))), 4, 100))
        else:
            s = it - n_warmup
            draws[:, s] = q
            lps[:, s] = lp
            acc_sum += acc_prob
    return {
        "draws": draws, "log_post": lps, "accept": acc_sum / n_samples, "eps": eps,
        "n_leap": n_leap, "sec": time.perf_counter() - t0, "n_div": n_div,
    }


# ---------------------------------------------------------------------------
# Rank-normalized split R-hat and bulk ESS (Vehtari et al. 2021)
# ---------------------------------------------------------------------------

def _split_chains(x: np.ndarray) -> np.ndarray:
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, n:2 * n]], axis=0)


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    r = stats.rankdata(x.ravel(), method="average").reshape(x.shape)
    return stats.norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat_basic(x: np.ndarray) -> float:
    m, n = x.shape
    W = np.mean(np.var(x, axis=1, ddof=1))
    B = n * np.var(np.mean(x, axis=1), ddof=1)
    if W <= 1e-300:
        return 1.0
    return float(math.sqrt(((n - 1.0) / n * W + B / n) / W))


def _ess_basic(x: np.ndarray) -> float:
    m, n = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.rfft(xc, n=nfft, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=nfft, axis=1)[:, :n] / n
    chain_var = acov[:, 0] * n / (n - 1.0)
    mean_var = np.mean(chain_var)
    var_plus = mean_var * (n - 1.0) / n + (np.var(np.mean(x, axis=1), ddof=1) if m > 1 else 0.0)
    if var_plus <= 1e-300:
        return float(m * n)
    rho = 1.0 - (mean_var - np.mean(acov, axis=0)) / var_plus
    rho[0] = 1.0
    # Geyer initial positive + monotone sequence
    pair_sums = []
    t = 0
    while t + 1 < n:
        ps = rho[t] + rho[t + 1]
        if ps < 0.0:
            break
        pair_sums.append(ps)
        t += 2
    pair_sums = np.minimum.accumulate(np.asarray(pair_sums)) if pair_sums else np.array([1.0])
    tau = -1.0 + 2.0 * float(np.sum(pair_sums))
    return float(m * n / max(tau, 1.0 / math.log10(m * n)))


def rhat_ess(chains: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """chains [C, S, D] -> (rank-normalized split R-hat = max(bulk, folded), bulk ESS) per summary."""
    D = chains.shape[2]
    rh, es = np.empty(D), np.empty(D)
    for k in range(D):
        xs = _split_chains(chains[:, :, k])
        z = _rank_normalize(xs)
        zf = _rank_normalize(np.abs(xs - np.median(xs)))
        rh[k] = max(_rhat_basic(z), _rhat_basic(zf))
        es[k] = _ess_basic(z)
    return rh, es


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def marginal_test_nll(y_test: np.ndarray, p_nodes: np.ndarray, lw_gh: np.ndarray) -> float:
    p = np.clip(p_nodes, 1e-12, 1.0 - 1e-12)
    ll_iq = y_test @ np.log(p).T + (1.0 - y_test) @ np.log1p(-p).T
    return float(-np.mean(special.logsumexp(ll_iq + lw_gh[None, :], axis=1)) / y_test.shape[1])


def brier_and_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    y_f = y_true.ravel()
    p_f = np.clip(p_pred.ravel(), 1e-12, 1.0 - 1e-12)
    brier = float(np.mean((y_f - p_f) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (p_f >= edges[b]) & (p_f <= edges[b + 1] if b == n_bins - 1 else p_f < edges[b + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_f[mask])) - float(np.mean(p_f[mask])))
    return brier, ece


def w1_per_cell(a: np.ndarray, b: np.ndarray, n_q: int = 1000) -> np.ndarray:
    """1-Wasserstein distance per cell between samples a [Sa, ...] and b [Sb, ...] (quantile matching)."""
    lv = (np.arange(n_q) + 0.5) / n_q
    return np.mean(np.abs(np.quantile(a, lv, axis=0) - np.quantile(b, lv, axis=0)), axis=0)


def function_metrics(icc: np.ndarray, icc_hmc: np.ndarray, p_true: np.ndarray) -> Dict[str, float]:
    sd_m, sd_h = icc.std(axis=0, ddof=1), icc_hmc.std(axis=0, ddof=1)
    ratio = sd_m / np.maximum(sd_h, 1e-12)
    lo, hi = np.quantile(icc, [0.025, 0.975], axis=0)
    lo_h, hi_h = np.quantile(icc_hmc, [0.025, 0.975], axis=0)
    return {
        "sd_ratio_median": float(np.median(ratio)),
        "sd_ratio_mean": float(np.mean(ratio)),
        "abs_log_sd_ratio": float(np.mean(np.abs(np.log(ratio)))),
        "bandwidth_ratio": float(np.mean((hi - lo) / np.maximum(hi_h - lo_h, 1e-12))),
        "w1_vs_hmc": float(np.mean(w1_per_cell(icc, icc_hmc))),
        "icc_rmse": float(np.sqrt(np.mean((icc.mean(axis=0) - p_true) ** 2))),
        "coverage_true": float(np.mean((p_true >= lo) & (p_true <= hi))),
    }


def predictive_metrics_mc(U: np.ndarray, data: Dict[str, np.ndarray], z_gh: np.ndarray, lw_gh: np.ndarray) -> Dict[str, float]:
    Us = U[:: max(1, U.shape[0] // 1000)]
    p_nodes = icc_draws(Us, z_gh).mean(axis=0)
    p_te = icc_draws(Us, data["theta_test"]).mean(axis=0)
    br, ece = brier_and_ece(data["y_test"], p_te)
    return {"test_nll_mc": marginal_test_nll(data["y_test"], p_nodes, lw_gh), "brier_mc": br, "ece_mc": ece}


def predictive_metrics_lin(u_hat: np.ndarray, cov_u: np.ndarray, data: Dict[str, np.ndarray], z_gh: np.ndarray, lw_gh: np.ndarray) -> Dict[str, float]:
    u_t = torch.as_tensor(u_hat)

    def p_lin(th_np: np.ndarray) -> np.ndarray:
        th_t = torch.as_tensor(th_np)
        fn = lambda uv: eta_batch(uv.unsqueeze(0), th_t)[0]  # noqa: E731
        with torch.no_grad():
            eta_hat = fn(u_t).numpy()
        Jm = _jacobian(fn, u_t).numpy()
        return pj.linearized_probit_prob(eta_hat, Jm, cov_u)

    br, ece = brier_and_ece(data["y_test"], p_lin(data["theta_test"]))
    return {"test_nll_lin": marginal_test_nll(data["y_test"], p_lin(z_gh), lw_gh), "brier_lin": br, "ece_lin": ece}


def linearized_sd_ratio(u_hat: np.ndarray, cov_u: np.ndarray, icc_hmc: np.ndarray) -> float:
    """Median over cells of the delta-method ICC SD, p(1-p) sqrt(J Sigma J^T), divided by the HMC SD."""
    u_t = torch.as_tensor(u_hat)
    th_t = torch.as_tensor(THETA_GRID)
    fn = lambda uv: eta_batch(uv.unsqueeze(0), th_t)[0]  # noqa: E731
    with torch.no_grad():
        p = torch.sigmoid(fn(u_t)).numpy()
    Jm = _jacobian(fn, u_t).numpy()
    sd_eta = np.sqrt(np.maximum(np.einsum("gja,ab,gjb->gj", Jm, cov_u, Jm), 0.0))
    return float(np.median(p * (1.0 - p) * sd_eta / np.maximum(icc_hmc.std(axis=0, ddof=1), 1e-12)))


def gaussian_draws(u_hat: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    Lc = linalg.cholesky(0.5 * (cov + cov.T), lower=True)
    return u_hat[None, :] + rng.standard_normal((n, u_hat.size)) @ Lc.T


def precision_to_cov(P: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Return (cov, min_eig_raw, minimal jitter) with jitter = 0 if P is PD."""
    P = 0.5 * (P + P.T)
    ev = np.linalg.eigvalsh(P)
    lam = float(ev[0])
    jit = 0.0 if lam > 1e-10 * max(1.0, float(ev[-1])) else (-lam + 1e-6 * max(1.0, float(ev[-1])))
    Pj = P + jit * np.eye(P.shape[0])
    cov = linalg.cho_solve(linalg.cho_factor(Pj, lower=True), np.eye(P.shape[0]))
    return 0.5 * (cov + cov.T), lam, jit


def exact_expected_fisher(setting: str, u: np.ndarray, h: Optional[np.ndarray]) -> np.ndarray:
    """Exact expected marginal Fisher by enumerating all 2^J response patterns (persons share one design)."""
    pats = np.array(list(itertools.product([0.0, 1.0], repeat=J)))
    m_pat = build_model(pats, setting)
    pp = m_pat.curvature_parts(u, h, n_gh=N_GH)
    with torch.no_grad():
        log_p = torch.logsumexp(pp["frozen"]["lj_of_u"](torch.as_tensor(u)), dim=1).numpy()
    p = np.exp(log_p)
    if abs(float(p.sum()) - 1.0) > 1e-6:
        print(f"  WARNING: pattern probabilities sum to {p.sum():.8f}")
    G = pp["scores"]
    return N_TRAIN * (G.T * p[None, :]) @ G


# ---------------------------------------------------------------------------
# Setting B: one replicate
# ---------------------------------------------------------------------------

METHODS = [
    "1 Observed Hessian", "2 Complete-data GGN", "3 Empirical Fisher (BHHH)", "4 Louis-GGN gamma=1",
    "5 Louis-GGN auto gamma", "6 Exact expected Fisher", "7 MC expected Fisher (M=32)", "8 Collapsed HMC",
]


def hmc_function_chains(res_hmc: Dict[str, Any], q_u: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return function-space summaries [C, S, G*J + 1] (ICC grid + log posterior) and flattened ICC draws."""
    C, S, _ = res_hmc["draws"].shape
    U_all = res_hmc["draws"][:, :, :q_u].reshape(C * S, q_u)
    icc = icc_draws(U_all, THETA_GRID)                                   # [C*S, G, J]
    summ = np.concatenate([icc.reshape(C, S, -1), res_hmc["log_post"][:, :, None]], axis=2)
    return summ, icc


def run_hmc_checked(log_post, q_center, Sigma0, seed, q_u, label) -> Tuple[Dict[str, Any], np.ndarray, Dict[str, float]]:
    n_samp = HMC_SAMPLES
    for attempt in range(3):
        res = run_hmc(log_post, q_center, Sigma0, HMC_CHAINS, HMC_WARMUP if attempt == 0 else 2 * HMC_WARMUP, n_samp, seed + 1000 * attempt)
        summ, icc = hmc_function_chains(res, q_u)
        rh, es = rhat_ess(summ)
        diag = {
            "hmc_max_rhat": float(np.max(rh)), "hmc_min_ess": float(np.min(es)), "hmc_median_ess": float(np.median(es)),
            "hmc_rhat_logpost": float(rh[-1]), "hmc_ess_logpost": float(es[-1]),
            "hmc_accept_min": float(np.min(res["accept"])), "hmc_accept_max": float(np.max(res["accept"])),
            "hmc_n_leap": float(res["n_leap"]), "hmc_sec": float(res["sec"]), "hmc_samples_per_chain": float(n_samp),
            "hmc_divergent": float(res["n_div"]),
        }
        print(
            f"  [{label}] HMC {HMC_CHAINS}x{n_samp}: accept=[{diag['hmc_accept_min']:.2f},{diag['hmc_accept_max']:.2f}] "
            f"L={res['n_leap']} max R-hat={diag['hmc_max_rhat']:.4f} min bulk-ESS={diag['hmc_min_ess']:.0f} "
            f"(log-post R-hat={diag['hmc_rhat_logpost']:.4f}, ESS={diag['hmc_ess_logpost']:.0f}) {res['sec']:.1f}s"
        )
        if diag["hmc_max_rhat"] < 1.01 and diag["hmc_min_ess"] >= 400:
            return res, icc, diag
        n_samp *= 2
        print(f"  [{label}] HMC convergence criteria not met; extending (samples per chain -> {n_samp}).")
    print(f"  [{label}] WARNING: HMC criteria (R-hat < 1.01, ESS >= 400) still not met after extensions.")
    return res, icc, diag


def run_setting_b(seed: int, z_gh: np.ndarray, lw_gh: np.ndarray) -> List[Dict[str, Any]]:
    data = simulate(seed)
    p_true = true_asymmetric_icc(THETA_GRID)
    m = build_model(data["y_train"], "B")
    rng = np.random.default_rng(seed + 500)
    print(f"\n=== Setting B, replicate seed={seed} (sigma_w fixed = {SIGMA_W_FIXED}, q_u={m.q_u}) ===")

    fits = {}
    for key, kw in [
        ("hess", dict(curvature="hessian")),
        ("ggn", dict(curvature="ggn")),
        ("louis", dict(curvature="louis_ggn")),
        ("fmc", dict(curvature="fisher_mc", fisher_mc_draws=FISHER_MC_DRAWS)),
    ]:
        fits[key] = m.fit(method="cvb", n_gh=N_GH, S_draws=10, seed=1, **kw)
    u_hat = fits["ggn"].diagnostics["u_hat"]
    du = max(float(np.max(np.abs(f.diagnostics["u_hat"] - u_hat))) for f in fits.values())
    print(f"  MAP shared across fits: max |u_hat_k - u_hat_ggn| = {du:.2e}")

    t0 = time.perf_counter()
    parts = m.curvature_parts(u_hat, n_gh=N_GH)
    t_parts = time.perf_counter() - t0
    t0 = time.perf_counter()
    I_exact = exact_expected_fisher("B", u_hat, None)
    t_exact = time.perf_counter() - t0
    H_prior = parts["H_prior"]
    G = parts["scores"]
    imiss_ratio = parts["imiss_trace_ratio"]
    t_map = fits["ggn"].diagnostics["fit_sec"]

    # Quadrature consistency: package AGHQ-15 vs fixed GH-41 used by HMC
    lp_fn = make_collapsed_log_post(data["y_train"], "B")
    with torch.no_grad():
        lp_hmc = float(lp_fn(torch.as_tensor(u_hat)[None, :])[0])
    lp_pkg = -m._eval_neg_log_post(u_hat, np.zeros(0), *m._gh_tensors(N_GH, DEV), DEV, need_grad=False, newton_steps=8)[0]
    print(f"  Log posterior at u_hat: package AGHQ-{N_GH} = {lp_pkg:.6f}, GH-{N_GH_HMC} (HMC target) = {lp_hmc:.6f}")

    covs: Dict[str, Tuple[np.ndarray, Dict[str, Any]]] = {}
    for key, name in [("hess", METHODS[0]), ("ggn", METHODS[1]), ("louis", METHODS[4]), ("fmc", METHODS[6])]:
        d = fits[key].diagnostics
        covs[name] = (d["cov_u"], {
            "time_s": d["fit_sec"], "min_eig_raw": d["min_eig_raw"], "damping": d["damping_added"],
            "gamma": d.get("louis_gamma") if d.get("louis_gamma") is not None else float("nan"),
        })
    for name, P, tsec, gam in [
        (METHODS[2], G.T @ G + H_prior, t_map + t_parts, float("nan")),
        (METHODS[3], parts["H_comp"] - parts["I_miss"] + H_prior, t_map + t_parts, 1.0),
        (METHODS[5], I_exact + H_prior, t_map + t_exact, float("nan")),
    ]:
        cov, lam, jit = precision_to_cov(P)
        covs[name] = (cov, {"time_s": tsec, "min_eig_raw": lam, "damping": jit, "gamma": gam})

    # HMC reference (sigma_w fixed)
    res_hmc, icc_hmc, hdiag = run_hmc_checked(lp_fn, u_hat, fits["ggn"].diagnostics["cov_u"], 9000 + seed, m.q_u, f"B seed={seed}")
    U_hmc = res_hmc["draws"].reshape(-1, res_hmc["draws"].shape[2])

    rows = []
    for name in METHODS:
        if name == METHODS[7]:
            icc = icc_hmc
            rec = {"time_s": hdiag["hmc_sec"], "min_eig_raw": float("nan"), "damping": float("nan"), "gamma": float("nan")}
            rec.update(function_metrics(icc, icc_hmc, p_true))
            rec.update(predictive_metrics_mc(U_hmc, data, z_gh, lw_gh))
            rec.update({"test_nll_lin": float("nan"), "brier_lin": float("nan"), "ece_lin": float("nan")})
            rec["sd_ratio_lin_median"] = 1.0
        else:
            cov, rec = covs[name]
            rec = dict(rec)
            U = gaussian_draws(u_hat, cov, S_GAUSS, rng)
            icc = icc_draws(U, THETA_GRID)
            rec.update(function_metrics(icc, icc_hmc, p_true))
            rec.update(predictive_metrics_mc(U, data, z_gh, lw_gh))
            rec.update(predictive_metrics_lin(u_hat, cov, data, z_gh, lw_gh))
            rec["sd_ratio_lin_median"] = linearized_sd_ratio(u_hat, cov, icc_hmc)
        rec.update({"setting": "B", "replicate_seed": seed, "method": name, "imiss_trace_ratio": imiss_ratio,
                    "sigma_w_mean": SIGMA_W_FIXED, "auto_gamma_pkg": fits["louis"].diagnostics["louis_gamma"]})
        rec.update(hdiag)
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Setting A: Layer 3 integration over sigma_w
# ---------------------------------------------------------------------------

def custom_outer_aghq(
    m: pj.Model,
    curv_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    u_init: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
    outer_gh: int = 5,
) -> Dict[str, Any]:
    """1D outer Laplace/AGHQ over h = log(sigma_w) with a user-supplied Layer 2 precision (pre-jitter)."""
    t0 = time.perf_counter()
    Z_t, lw_t = m._gh_tensors(N_GH, DEV)
    cache = {"u": u_init.copy(), "z": None}

    def solve(h: float, u_start: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray, np.ndarray, float, float]:
        hv = np.array([h])

        def obj(u: np.ndarray):
            val, gu, _, z = m._eval_neg_log_post(u, hv, Z_t, lw_t, DEV, z_cache=cache["z"], need_grad=True)
            cache["z"] = z
            return val, gu

        r = optimize.minimize(obj, (cache["u"] if u_start is None else u_start).copy(), method="L-BFGS-B", jac=True,
                              options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 500})
        cache["u"] = r.x
        P = curv_fn(r.x, hv)
        cov, lam, jit = precision_to_cov(P)
        logdet = float(np.linalg.slogdet(0.5 * (P + P.T) + jit * np.eye(P.shape[0]))[1])
        return -float(r.fun) + 0.5 * m.q_u * math.log(2.0 * math.pi) - 0.5 * logdet, r.x, cov, lam, jit

    rs = optimize.minimize_scalar(lambda h: -solve(h)[0], bounds=(math.log(0.05), math.log(5.0)), method="bounded",
                                  options={"xatol": 1e-4})
    h_hat = float(rs.x)
    f0, u_mode, _, lam0, jit0 = solve(h_hat)
    eps = 3e-3
    fp = solve(h_hat + eps, u_mode)[0]
    fm = solve(h_hat - eps, u_mode)[0]
    H_h = max(-(fp - 2.0 * f0 + fm) / eps ** 2, 0.25)
    s_h = 1.0 / math.sqrt(H_h)
    Zh, lwh = pj.gh_grid_nd(1, outer_gh)
    nodes = h_hat + s_h * Zh[:, 0]
    logp, us, cvs = [], [], []
    for hk in nodes:
        lp_k, u_k, cov_k, _, _ = solve(float(hk), u_mode)
        logp.append(lp_k); us.append(u_k); cvs.append(cov_k)
    log_phi = -0.5 * Zh[:, 0] ** 2 - 0.5 * math.log(2.0 * math.pi)
    lu = np.asarray(logp) + math.log(s_h) + lwh - log_phi
    w = np.exp(lu - special.logsumexp(lu))
    idx = rng.choice(len(nodes), size=n_draws, p=w)
    U = np.empty((n_draws, m.q_u))
    for k in np.unique(idx):
        rows = np.where(idx == k)[0]
        U[rows] = gaussian_draws(us[k], cvs[k], len(rows), rng)
    return {"U": U, "h": nodes[idx], "u_mode": u_mode, "h_hat": h_hat, "min_eig_raw": lam0, "damping": jit0,
            "weights": w, "sec": time.perf_counter() - t0, "cov_mode": cvs[len(nodes) // 2]}


def run_setting_a(seed: int, z_gh: np.ndarray, lw_gh: np.ndarray) -> List[Dict[str, Any]]:
    data = simulate(seed)
    p_true = true_asymmetric_icc(THETA_GRID)
    m = build_model(data["y_train"], "A")
    rng = np.random.default_rng(seed + 700)
    print(f"\n=== Setting A, dataset seed={seed} (sigma_w ~ HalfNormal(1.5), outer AGHQ, q_u={m.q_u}) ===")

    res: Dict[str, Dict[str, Any]] = {}
    for name, kw in [
        (METHODS[0], dict(curvature="hessian")),
        (METHODS[1], dict(curvature="ggn")),
        (METHODS[4], dict(curvature="louis_ggn")),
        (METHODS[6], dict(curvature="fisher_mc", fisher_mc_draws=FISHER_MC_DRAWS)),
    ]:
        f = m.fit(method="cvb", n_gh=N_GH, outer_gh=5, S_draws=S_GAUSS, seed=1, **kw)
        d = f.diagnostics
        res[name] = {"U": f.draws[:, 1:], "sigma": f.draws[:, 0], "u_mode": d["u_hat"], "cov_mode": d["cov_u"],
                     "time_s": d["fit_sec"], "min_eig_raw": d["min_eig_raw"], "damping": d["damping_added"],
                     "gamma": d.get("louis_gamma") if d.get("louis_gamma") is not None else float("nan")}
        print(f"  {name:<30s} sigma_w mean = {float(np.mean(f.draws[:, 0])):.3f} (h_hat={float(d['h_hat'][0]):+.3f}) {d['fit_sec']:.1f}s")

    def c_ggn(u, h):
        return m._eval_ggn_u(u, h, *m._gh_tensors(N_GH, DEV), None, DEV)[0]

    def c_bhhh(u, h):
        pp = m.curvature_parts(u, h, n_gh=N_GH)
        return pp["scores"].T @ pp["scores"] + pp["H_prior"]

    def c_louis1(u, h):
        pp = m.curvature_parts(u, h, n_gh=N_GH)
        return pp["H_comp"] - pp["I_miss"] + pp["H_prior"]

    def c_exact(u, h):
        pp = m.curvature_parts(u, h, n_gh=N_GH)
        return exact_expected_fisher("A", u, h) + pp["H_prior"]

    u0 = res[METHODS[1]]["u_mode"]
    chk = custom_outer_aghq(m, c_ggn, u0, S_GAUSS, rng)
    print(f"  [check] custom outer AGHQ with GGN: sigma_w mean = {float(np.mean(np.exp(chk['h']))):.3f} "
          f"(package GGN: {float(np.mean(res[METHODS[1]]['sigma'])):.3f})")
    for name, fn in [(METHODS[2], c_bhhh), (METHODS[3], c_louis1), (METHODS[5], c_exact)]:
        o = custom_outer_aghq(m, fn, u0, S_GAUSS, rng)
        res[name] = {"U": o["U"], "sigma": np.exp(o["h"]), "u_mode": o["u_mode"], "cov_mode": o["cov_mode"],
                     "time_s": o["sec"], "min_eig_raw": o["min_eig_raw"], "damping": o["damping"],
                     "gamma": 1.0 if name == METHODS[3] else float("nan")}
        print(f"  {name:<30s} sigma_w mean = {float(np.mean(res[name]['sigma'])):.3f} (h_hat={o['h_hat']:+.3f}) {o['sec']:.1f}s")

    lp_fn = make_collapsed_log_post(data["y_train"], "A")
    d_g = res[METHODS[1]]
    q_c = np.concatenate([d_g["u_mode"], [float(np.log(np.mean(d_g["sigma"])))]])
    Sig0 = linalg.block_diag(d_g["cov_mode"], np.array([[0.05]]))
    res_hmc, icc_hmc, hdiag = run_hmc_checked(lp_fn, q_c, Sig0, 7000 + seed, m.q_u, f"A seed={seed}")
    flat = res_hmc["draws"].reshape(-1, res_hmc["draws"].shape[2])
    sig_hmc = np.exp(flat[:, m.q_u])
    sig_ch = np.exp(res_hmc["draws"][:, :, m.q_u:m.q_u + 1])
    rh_s, es_s = rhat_ess(sig_ch)
    print(f"  HMC sigma_w mean = {float(np.mean(sig_hmc)):.3f} (R-hat={rh_s[0]:.4f}, ESS={es_s[0]:.0f})")

    rows = []
    for name in METHODS:
        if name == METHODS[7]:
            rec = {"time_s": hdiag["hmc_sec"], "min_eig_raw": float("nan"), "damping": float("nan"), "gamma": float("nan")}
            rec.update(function_metrics(icc_hmc, icc_hmc, p_true))
            rec.update(predictive_metrics_mc(flat[:, :m.q_u], data, z_gh, lw_gh))
            rec.update({"test_nll_lin": float("nan"), "brier_lin": float("nan"), "ece_lin": float("nan")})
            rec["sd_ratio_lin_median"] = 1.0
            rec["sigma_w_mean"] = float(np.mean(sig_hmc))
        else:
            r = res[name]
            rec = {k: r[k] for k in ("time_s", "min_eig_raw", "damping", "gamma")}
            icc = icc_draws(r["U"], THETA_GRID)
            rec.update(function_metrics(icc, icc_hmc, p_true))
            rec.update(predictive_metrics_mc(r["U"], data, z_gh, lw_gh))
            rec.update(predictive_metrics_lin(r["u_mode"], r["cov_mode"], data, z_gh, lw_gh))
            rec["sd_ratio_lin_median"] = linearized_sd_ratio(r["u_mode"], r["cov_mode"], icc_hmc)
            rec["sigma_w_mean"] = float(np.mean(r["sigma"]))
        rec.update({"setting": "A", "replicate_seed": seed, "method": name, "imiss_trace_ratio": float("nan"),
                    "auto_gamma_pkg": res[METHODS[4]]["gamma"]})
        rec.update(hdiag)
        rec["hmc_sigma_rhat"] = float(rh_s[0])
        rec["hmc_sigma_ess"] = float(es_s[0])
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def fmt_ms(vals: List[float], spec: str) -> str:
    v = np.asarray(vals, dtype=np.float64)
    if np.all(np.isnan(v)):
        return "n/a"
    if v.size == 1:
        return format(float(v[0]), spec)
    return f"{format(float(np.nanmean(v)), spec)}+-{format(float(np.nanstd(v, ddof=1)), spec)}"


def print_tables(rows: List[Dict[str, Any]], setting: str) -> None:
    sub = [r for r in rows if r["setting"] == setting]
    if not sub:
        return
    reps = sorted({r["replicate_seed"] for r in sub})
    tag = f"mean+-SD over R={len(reps)} replicates" if len(reps) > 1 else f"single dataset (seed {reps[0]})"
    W = 150
    print("\n" + "=" * W)
    print(f"Setting {setting}: curvature diagnostics and function-space calibration vs HMC ({tag})")
    print("=" * W)
    cols1 = [("time_s", "Time(s)", ".1f"), ("min_eig_raw", "min_eig_raw", ".3g"), ("damping", "Jitter", ".2g"),
             ("gamma", "gamma", ".3f"), ("sd_ratio_median", "SDr med", ".3f"), ("sd_ratio_mean", "SDr mean", ".3f"),
             ("abs_log_sd_ratio", "|logSDr|", ".3f"), ("sd_ratio_lin_median", "SDr lin med", ".3f"), ("bandwidth_ratio", "BW95 r", ".3f"), ("w1_vs_hmc", "W1 vs HMC", ".4f")]
    if setting == "A":
        cols1.append(("sigma_w_mean", "E[sigma_w]", ".3f"))
    print(f"{'Method':<30s}" + "".join(f"{h:>18s}" for _, h, _ in cols1))
    print("-" * W)
    for name in METHODS:
        rr = [r for r in sub if r["method"] == name]
        print(f"{name:<30s}" + "".join(f"{fmt_ms([r[k] for r in rr], s):>18s}" for k, _, s in cols1))
    print("-" * W)
    cols2 = [("icc_rmse", "ICC RMSE", ".4f"), ("coverage_true", "Cov(true)95", ".3f"), ("test_nll_mc", "NLL MC", ".4f"),
             ("test_nll_lin", "NLL lin", ".4f"), ("brier_mc", "Brier MC", ".4f"), ("brier_lin", "Brier lin", ".4f"),
             ("ece_mc", "ECE MC", ".4f"), ("ece_lin", "ECE lin", ".4f")]
    print(f"{'Method':<30s}" + "".join(f"{h:>18s}" for _, h, _ in cols2))
    print("-" * W)
    for name in METHODS:
        rr = [r for r in sub if r["method"] == name]
        print(f"{name:<30s}" + "".join(f"{fmt_ms([r[k] for r in rr], s):>18s}" for k, _, s in cols2))
    print("-" * W)
    hm = [r for r in sub if r["method"] == METHODS[7]]
    if setting == "B":
        print(f"tr(I_miss)/tr(H_comp) = {fmt_ms([r['imiss_trace_ratio'] for r in hm], '.3f')}; "
              f"package auto gamma = {fmt_ms([r['auto_gamma_pkg'] for r in hm], '.4f')}")
    print(f"HMC: max split R-hat (function space + log-post) = {fmt_ms([r['hmc_max_rhat'] for r in hm], '.4f')}, "
          f"min bulk ESS = {fmt_ms([r['hmc_min_ess'] for r in hm], '.0f')}, "
          f"samples/chain = {fmt_ms([r['hmc_samples_per_chain'] for r in hm], '.0f')}, "
          f"accept range = [{min(r['hmc_accept_min'] for r in hm):.2f}, {max(r['hmc_accept_max'] for r in hm):.2f}]")
    print("Notes: SDr = sd_method / sd_HMC of ICC values over 41 theta points x 8 items; BW95 r = 95% band-width ratio;")
    print("       SDr lin med = delta-method (linearized) ICC SD / HMC SD (Setting A: conditional on the sigma_w mode);")
    print("       W1 = 1-Wasserstein distance between Gaussian-pushforward and HMC ICC draws, averaged over cells;")
    print("       Cov(true)95 = coverage of the TRUE ICC by 95% bands (confounded by bias / misspecification; compare HMC row);")
    print("       NLL = held-out marginal NLL per response of the posterior-mean ICC (MC: draws; lin: MacKay probit);")
    print("       Brier / ECE are evaluated at the true test abilities (as in example 05).")
    print("=" * W)


def main() -> None:
    torch.set_num_threads(1)
    t_all = time.perf_counter()
    z_gh, lw_gh = pj.gh_rule_standard_normal(N_GH_HMC)
    rows: List[Dict[str, Any]] = []
    for seed in range(1, R_REPLICATES + 1):
        rows.extend(run_setting_b(seed, z_gh, lw_gh))
        print(f"  elapsed {time.perf_counter() - t_all:.0f}s")
    if RUN_SETTING_A:
        rows.extend(run_setting_a(1, z_gh, lw_gh))
    print_tables(rows, "B")
    print_tables(rows, "A")

    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    first = ["setting", "replicate_seed", "method"]
    keys = first + [k for k in keys if k not in first]
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in keys})
    print(f"\nRaw per-replicate results written to {CSV_PATH}")
    print(f"Total runtime: {time.perf_counter() - t_all:.0f}s")


if __name__ == "__main__":
    main()
