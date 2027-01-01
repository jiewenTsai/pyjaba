"""Unit tests for pyjaba.sparse_hess: the pattern, the groups of columns, exact Hessian recovery, Cholesky."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.sparse_hess import (
    cholesky,
    distance2_coloring,
    from_groups,
    group_seeds,
    normal_draws,
    unwhiten,
    whiten_gradient,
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

        x0 = np.linspace(-0.8, 0.9, q, dtype=np.float64)
        coloring = distance2_coloring(np.abs(np.subtract.outer(np.arange(q), np.arange(q))) <= 1)

        # A tridiagonal matrix needs only 3 Distance-2 colors (far fewer than q=12!)
        self.assertLessEqual(len(coloring[2]), 3)

        H_dense = torch.autograd.functional.hessian(f_torch, torch.as_tensor(x0, dtype=torch.float64)).numpy()
        H_colored = from_groups(coloring, H_dense @ group_seeds(q, coloring[2]).T).toarray()  # 3 products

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

    def test_cholesky_solves_and_draws(self) -> None:
        q = 10
        A = np.diag(3.0 + 0.2 * np.arange(q)) - 0.8 * (np.eye(q, k=1) + np.eye(q, k=-1))
        L, logdet, damping = cholesky(A)
        self.assertEqual(damping, 0.0)
        self.assertAlmostEqual(logdet, float(np.linalg.slogdet(A)[1]), places=10)
        v = np.arange(q) - 3.0
        np.testing.assert_allclose(unwhiten(L, whiten_gradient(L, v)), np.linalg.solve(A, v), rtol=1e-10)

        mean = np.arange(q) * 0.1
        draws = normal_draws(L, mean, 20000, np.random.default_rng(123))
        self.assertEqual(draws.shape, (20000, q))
        np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.03)
        np.testing.assert_allclose(np.cov(draws, rowvar=False), np.linalg.inv(A), atol=0.04)


if __name__ == "__main__":
    unittest.main()
