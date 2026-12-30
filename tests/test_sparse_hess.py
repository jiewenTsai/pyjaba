"""Unit tests for pyjaba.sparse_hess: the pattern, the groups of columns, exact Hessian recovery, RCM Cholesky."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.sparse_hess import (
    BandedCholeskyFactor,
    distance2_coloring,
    eval_colored_hessian,
    louis_auto_gamma,
    quad_form_from_rcm_cholesky,
    rcm_cholesky,
    sample_from_rcm_cholesky,
)
from stored_graphs import load_graph


class TestSparseHess(unittest.TestCase):
    def test_distance2_coloring_and_exact_hessian_recovery(self) -> None:
        # Tridiagonal / chain objective: f(x) = sum_i (x_i^2 + 0.1 x_i^4) + sum_{i} 0.5 (x_i - x_{i+1})^2
        q = 12

        def f_torch(x: torch.Tensor) -> torch.Tensor:
            diag_term = (x ** 2 + 0.1 * x ** 4).sum()
            chain_term = 0.5 * ((x[1:] - x[:-1]) ** 2).sum()
            return diag_term + chain_term

        def grad_np(x_np: np.ndarray) -> np.ndarray:
            xt = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
            val = f_torch(xt)
            return torch.autograd.grad(val, xt)[0].detach().numpy()

        x0 = np.linspace(-0.8, 0.9, q, dtype=np.float64)
        coloring = distance2_coloring(np.abs(np.subtract.outer(np.arange(q), np.arange(q))) <= 1)

        # A tridiagonal matrix needs only 3 Distance-2 colors (far fewer than q=12!)
        self.assertLessEqual(len(coloring[2]), 3)

        H_colored = eval_colored_hessian(grad_np, x0, coloring)
        H_dense = torch.autograd.functional.hessian(f_torch, torch.as_tensor(x0, dtype=torch.float64)).numpy()

        np.testing.assert_allclose(H_colored, H_dense, rtol=1e-5, atol=1e-6)

    def test_groups_of_a_booklet_design(self) -> None:
        """Booklets: two items meet only when some person took both."""
        y = np.full((40, 8), np.nan)
        for i in range(40):
            first = 2 * (i % 3)
            y[i, first : first + 4] = np.random.default_rng(i).integers(0, 2, 4)
        meet = (~np.isnan(y)).T.astype(int) @ (~np.isnan(y)).astype(int) > 0
        rows, cols, groups = distance2_coloring(meet)
        np.testing.assert_array_equal(np.stack([rows, cols]), np.stack(np.nonzero(meet)))
        for g in groups:  # no row reads two columns of a group
            self.assertLessEqual(meet[:, g].sum(axis=1).max(), 1)

    def test_the_pattern_covers_the_hessian(self) -> None:
        """Against all columns by central differences, for priors that name other parameters, thresholds and fixed slopes."""
        for name in ("structure_hierarchical", "graded", "graded_first_slope_fixed", "2pl_latent_regression"):
            eng = GLLVAMPyTorchEngine(*load_graph(name).to_spec(), n_points=7)
            u, h = eng._smart_init()
            u = u + np.random.default_rng(3).normal(size=eng.q_u) * 0.2
            z = eng.eval_neg_log_post(u, h, None, False, 30)[3]
            grad = lambda x: eng.eval_neg_log_post(x, h, z_cache=z, newton_steps=8)[1]  # noqa: E731
            H = np.stack([(grad(u + 1e-4 * s) - grad(u - 1e-4 * s)) / 2e-4 for s in np.eye(eng.q_u)], axis=1)
            meet = np.zeros_like(H, dtype=bool)
            meet[eng.coloring[0], eng.coloring[1]] = True
            self.assertFalse((~meet & (np.abs(H) > 1e-5 * np.abs(H).max())).any(), name)

    def test_rcm_cholesky_and_sampling(self) -> None:
        q = 10
        A = np.zeros((q, q), dtype=np.float64)
        for i in range(q):
            A[i, i] = 3.0 + 0.2 * i
            if i + 1 < q:
                A[i, i + 1] = A[i + 1, i] = -0.8

        L_perm, perm, logdet = rcm_cholesky(A)
        sign, logdet_exact = np.linalg.slogdet(A)
        self.assertEqual(sign, 1.0)
        self.assertAlmostEqual(logdet, float(logdet_exact), places=10)

        rng = np.random.default_rng(123)
        mean = np.arange(q, dtype=np.float64) * 0.1
        draws = sample_from_rcm_cholesky(L_perm, perm, mean, n_draws=20000, rng=rng)
        self.assertEqual(draws.shape, (20000, q))
        cov_exact = np.linalg.inv(A)
        cov_emp = np.cov(draws, rowvar=False)
        np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.03)
        np.testing.assert_allclose(cov_emp, cov_exact, atol=0.04)

    def test_banded_rcm_cholesky_large_sparse(self) -> None:
        # 100-item 2PL-like block-diagonal sparse Hessian (q = 200 > 128, bw = 1)
        J = 100
        q = 2 * J
        H = np.zeros((q, q), dtype=np.float64)
        for j in range(J):
            H[2 * j, 2 * j] = 4.0 + 0.01 * j
            H[2 * j + 1, 2 * j + 1] = 3.0 + 0.01 * j
            H[2 * j, 2 * j + 1] = H[2 * j + 1, 2 * j] = 0.6

        L_perm, perm, logdet, damp = rcm_cholesky(H, return_info=True)
        self.assertIsInstance(L_perm, BandedCholeskyFactor)
        self.assertEqual(damp, 0.0)
        self.assertLessEqual(L_perm.bw, 2)
        sign, logdet_exact = np.linalg.slogdet(H)
        self.assertEqual(sign, 1.0)
        self.assertAlmostEqual(logdet, float(logdet_exact), places=9)

        rng = np.random.default_rng(77)
        cov_exact = np.linalg.inv(H)
        A = rng.normal(size=(7, q))
        np.testing.assert_allclose(quad_form_from_rcm_cholesky(L_perm, perm, A), np.diag(A @ cov_exact @ A.T), rtol=1e-10)

        mean = np.linspace(-0.5, 0.5, q)
        draws = sample_from_rcm_cholesky(L_perm, perm, mean, n_draws=6000, rng=rng)
        self.assertEqual(draws.shape, (6000, q))
        np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.04)
        np.testing.assert_allclose(np.var(draws, axis=0), np.diag(cov_exact), atol=0.04)

    def test_louis_auto_gamma_shared(self) -> None:
        H_comp = np.diag([4.0, 2.0])
        H_prior = np.diag([0.5, 0.5])
        I_small = np.diag([1.0, 0.5])
        g1, lam1, w1 = louis_auto_gamma(H_comp, I_small, H_prior)
        self.assertEqual(g1, 1.0)
        self.assertAlmostEqual(lam1, 0.25, places=10)
        self.assertEqual(w1, "H_comp")

        I_large = np.diag([8.0, 1.0])
        g2, lam2, _ = louis_auto_gamma(H_comp, I_large, H_prior)
        self.assertLess(g2, 0.51)
        self.assertGreater(lam2, 1.9)


if __name__ == "__main__":
    unittest.main()
