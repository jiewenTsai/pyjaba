"""Unit tests for pyjaba.sparse_hess: Distance-2 coloring, probing, exact Hessian recovery, RCM Cholesky."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pyjaba.sparse_hess import (
    eval_colored_hessian,
    greedy_distance2_coloring,
    probe_hessian_sparsity,
    rcm_cholesky,
    sample_from_rcm_cholesky,
)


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
        rows, cols = probe_hessian_sparsity(grad_np, x0)
        colors = greedy_distance2_coloring(q, rows, cols)

        # A tridiagonal matrix needs only 3 Distance-2 colors (far fewer than q=12!)
        self.assertLessEqual(len(colors), 3)

        H_colored = eval_colored_hessian(grad_np, x0, rows, cols, colors)
        H_dense = torch.autograd.functional.hessian(f_torch, torch.as_tensor(x0, dtype=torch.float64)).numpy()

        np.testing.assert_allclose(H_colored, H_dense, rtol=1e-5, atol=1e-6)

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


if __name__ == "__main__":
    unittest.main()
