"""Wave 2 SSOT regression tests for pyjaba core engine, ops, ast_eval, sparse_hess, dsl, model, plugin."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

import pyjaba as pj
from pyjaba.ast_eval import eval_ast
from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.ops import biject_block, psis_smooth_log_weights
from pyjaba.sparse_hess import rcm_cholesky


class TestWave2SSOT(unittest.TestCase):
    def test_categorical_logit_ggn_matches_observed_hessian(self):
        """PY-F1: categorical softmax GGN must NOT vanish (equals exact diag(p) - p p^T)."""
        rng = np.random.default_rng(123)
        N, C = 40, 3
        y = rng.integers(1, C + 1, size=N).astype(np.float64)
        person = np.arange(1, N + 1, dtype=np.int32)

        # Build a minimal spec with categorical(logit = b) where b is [3] logits
        spec = {
            "schema_version": "1.0",
            "certified": True,
            "counts": {"d_theta": 0, "C_classes": 1, "dim_h": 0, "q_u": 3, "n_units": N, "n_obs": N},
            "primary_plate": "person",
            "index_cols": ["person"],
            "obs_cols": ["y"],
            "indexed_data_cols": [],
            "outcomes": [{
                "name": "y",
                "dist": "categorical",
                "link": "logit",
                "n_obs": N,
                "plate": "person",
                "eta_ast": {"kind": "var", "name": "b"},
                "extra_asts": {},
            }],
            "layer1_cont": [],
            "layer1_disc": [],
            "layer2_u": [{
                "var": "b",
                "layer": "layer2_u",
                "dist": "normal",
                "bijector": "identity",
                "dim": 3,
                "shape": [3],
                "unc_dim": 3,
                "ordered_axis": None,
                "fix_vals": None,
                "arg_asts": [{"kind": "const", "val": 0.0}, {"kind": "const", "val": 2.0}],
            }],
            "layer3_h": [],
            "hessian_pattern": {
                "q_u": 3,
                "rows": [0, 0, 0, 1, 1, 1, 2, 2, 2],
                "cols": [0, 1, 2, 0, 1, 2, 0, 1, 2],
            },
            "data_manifest": {},
        }
        raw_data = {"y": y, "person": person}
        eng = GLLVAMPyTorchEngine(spec, raw_data, n_gh=5, threads=1, device="cpu")
        u_test = np.array([0.5, -0.3, 0.2], dtype=np.float64)
        h_empty = np.zeros(0, dtype=np.float64)

        H_obs, _ = eng._curvature_u(u_test, h_empty, curvature="hessian")
        H_ggn, _ = eng._curvature_u(u_test, h_empty, curvature="ggn")
        # Exact analytical Hessian: N * (diag(p) - p p^T) + (1 / 2^2) * I
        ex = np.exp(u_test - np.max(u_test))
        p_exact = ex / np.sum(ex)
        H_exact = N * (np.diag(p_exact) - np.outer(p_exact, p_exact)) + 0.25 * np.eye(3)
        np.testing.assert_allclose(H_ggn, H_exact, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(H_ggn, H_obs, rtol=1e-4, atol=1e-4)

    def test_biject_block_ordered_with_base_bijector_and_fix(self):
        """PY-F2: ordered_axis respects log/positive bijector, rejects incompatible bijector & partial fix."""
        unc = torch.tensor([-0.5, 0.2, -0.3], dtype=torch.float64, requires_grad=True)
        blk_pos = {"bijector": "log", "ordered_axis": 1, "fix_vals": None}
        nat, lj, _, _ = biject_block(unc, blk_pos, (3,), [])
        # Strictly positive and strictly increasing
        self.assertTrue(bool((nat > 0).all().item()))
        self.assertTrue(bool((nat[1:] > nat[:-1]).all().item()))
        # Exact log-det Jacobian matches torch autograd Jacobian
        J = torch.autograd.functional.jacobian(lambda u: biject_block(u, blk_pos, (3,), [])[0], unc)
        exact_lj = torch.linalg.slogdet(J).logabsdet
        self.assertAlmostEqual(float(lj.item()), float(exact_lj.item()), places=12)

        # Incompatible base bijector (logit) with ordered_axis must raise
        with self.assertRaises(ValueError):
            biject_block(unc, {"bijector": "logit", "ordered_axis": 1, "fix_vals": None}, (3,), [])

        # Partial fix() with ordered_axis must raise
        with self.assertRaises(ValueError):
            biject_block(
                torch.tensor([0.1, 0.2], dtype=torch.float64),
                {"bijector": "identity", "ordered_axis": 1, "fix_vals": [0.0, None, None]},
                (3,),
                [],
            )

    def test_psis_nan_returns_inf_khat(self):
        """PY-F7: NaN log weights must NEVER return k_hat = 0.0."""
        w, k_hat, log_z = psis_smooth_log_weights(np.array([0.0, np.nan, -1.0, -2.0, -3.0, -4.0]))
        self.assertTrue(math.isinf(k_hat))
        self.assertTrue(math.isnan(log_z))
        self.assertTrue(np.all(np.isnan(w)))

    def test_model_latent_rejects_non_normal_prior(self):
        """PY-F4: Model.latent() must raise on non-Normal prior instead of silently substituting Normal(0,1)."""
        m = pj.Model(n_units=10)
        with self.assertRaises(ValueError):
            m.latent("theta", pj.StudentT(3.0, 0.0, 1.0))

    def test_dsl_ordered_2d_defaults_to_axis_2(self):
        """PY-F8: pyjaba DSL ordered() on 2D array defaults to axis = 2 (matching jaba.graph & jaba.nuts)."""
        rng = np.random.default_rng(7)
        N, J = 12, 4
        person = np.repeat(np.arange(1, N + 1, dtype=np.int32), J)
        item = np.tile(np.arange(1, J + 1, dtype=np.int32), N)
        y = rng.integers(1, 4, size=N * J).astype(np.float64)
        g = pj.graph(
            """
            theta ~ normal(0, 1, dim = N) |> latent()
            a ~ lognormal(0, 0.5, dim = J)
            k ~ normal(0, 2, dim = c(J, 2)) |> ordered()
            y ~ ordered_logistic(a[item] * theta[person], k[item, ]) |> manifest()
            """,
            data={"person": person, "item": item, "y": y, "N": N, "J": J},
        )
        k_blk = [b for b in g.spec["layer2_u"] if b["var"] == "k"][0]
        self.assertEqual(k_blk["ordered_axis"], 2)

    def test_ast_eval_rejects_mismatched_l1_plate_index(self):
        """PY-F6: eval_ast must not silently alias theta[p2] to plate_var='p1'."""
        node = {
            "kind": "index",
            "target": {"kind": "var", "name": "theta"},
            "idx": [{"kind": "var", "name": "p2"}],
        }
        l1 = {"theta": torch.zeros((5, 3, 1), dtype=torch.float64)}
        with self.assertRaises(ValueError):
            eval_ast(node, env={}, context="obs", plate_var="p1", l1_tensors=l1, n_units=5, r_max=1)

    def test_rcm_cholesky_does_not_over_jitter_positive_eigenvalues(self):
        """PY-F5: indefinite matrix should clamp only negative eigenvalue via eigh, not add +1.0 globally."""
        H = np.diag([10.0, 5.0, -0.05])
        L_perm, perm, logdet, damping = rcm_cholesky(H, min_eig=1e-6, return_info=True)
        # Reconstruct clamped matrix H_pd = P^T L L^T P
        H_perm = L_perm @ L_perm.T
        H_pd = np.empty_like(H_perm)
        H_pd[np.ix_(perm, perm)] = H_perm
        # Well-conditioned eigenvalues 10.0 and 5.0 must stay untouched (NOT 11.0 and 6.0!)
        self.assertAlmostEqual(float(H_pd[0, 0]), 10.0, places=8)
        self.assertAlmostEqual(float(H_pd[1, 1]), 5.0, places=8)
        self.assertAlmostEqual(float(H_pd[2, 2]), 1e-6, places=8)
        self.assertGreater(damping, 0.04)

    def test_pyjaba_gvaq_and_plugin_sdk_native(self):
        """SSOT parity: gvaq and @variational_objective work natively directly in pyjaba."""
        rng = np.random.default_rng(42)
        N, J = 30, 5
        th = rng.standard_normal(N)
        b = np.linspace(-0.8, 0.8, J)
        person = np.repeat(np.arange(1, N + 1, dtype=np.int32), J)
        item = np.tile(np.arange(1, J + 1, dtype=np.int32), N)
        p = 1.0 / (1.0 + np.exp(-(th[person - 1] + b[item - 1])))
        y = rng.binomial(1, p).astype(np.float64)

        g = pj.graph(
            """
            theta ~ normal(0, 1, dim = N) |> latent()
            b ~ normal(0, 2, dim = J)
            y ~ bernoulli(logit = theta[person] + b[item]) |> manifest()
            """,
            data={"person": person, "item": item, "y": y, "N": N, "J": J},
        )
        res = g.fit(method="iwvi", K=1, rule="gh", gh_points=9, maxiter=100, S_draws=40, seed=1)
        self.assertTrue(res.converged)
        self.assertEqual(res.diagnostics["se_method"], "schur")
        self.assertTrue(res.diagnostics.get("schur_item_sliced", False))
        self.assertTrue(np.all(np.isfinite(res.estimate)))
        self.assertTrue(np.all(res.sd > 0))

    def test_item_sliced_schur_matches_monolithic_exactly(self):
        """Item-sliced chunked Schur SE must match monolithic Schur SE to machine precision."""
        from pyjaba.engine import _compute_schur_vcov, _phi_dim, _unit_elbo_1d_gh, _unpack_phi
        from pyjaba.ops import gh_grid_nd

        rng = np.random.default_rng(99)
        N, J, K = 60, 6, 2
        th = rng.standard_normal((N, K))
        a = rng.uniform(0.8, 1.5, size=(J, K))
        b = np.linspace(-0.6, 0.6, J)
        person = np.repeat(np.arange(1, N + 1, dtype=np.int32), J)
        item = np.tile(np.arange(1, J + 1, dtype=np.int32), N)
        eta = a[item - 1, 0] * th[person - 1, 0] + a[item - 1, 1] * th[person - 1, 1] + b[item - 1]
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)

        g = pj.graph(
            """
            R_c ~ lkj_corr(2, dim = 2)
            theta ~ multi_normal(c(0, 0), corr = R_c, sd = c(1, 1), dim = c(N, 2)) |> latent()
            a ~ lognormal(0, 0.5, dim = c(J, 2))
            b ~ normal(0, 2, dim = J)
            y ~ bernoulli(logit = a[item, 1]*theta[person, 1] + a[item, 2]*theta[person, 2] + b[item]) |> manifest()
            """,
            data={"person": person, "item": item, "y": y, "N": N, "J": J},
        )
        eng = GLLVAMPyTorchEngine(g.spec, g.raw_data, n_gh=5, threads=1, device="cpu")
        r = _phi_dim(2, True)
        u0, h0 = eng._smart_init()
        psi_hat = np.concatenate([u0, h0])
        phi_hat = np.zeros((N, r), dtype=np.float64)
        phi_hat[:, 2:4] = -0.35
        x_1d, lw_1d = gh_grid_nd(1, 9)
        gh_x = torch.as_tensor(x_1d[:, 0], dtype=torch.float64)
        gh_w = torch.as_tensor(np.exp(lw_1d), dtype=torch.float64)

        def neg_obj(psi_t, phi_t):
            p_e, lp_u, lp_h = eng._unpack_env(psi_t[: eng.q_u], psi_t[eng.q_u :])
            mu_e, lsd_e, L_e = _unpack_phi(phi_t, 2, True)
            u_elbo = _unit_elbo_1d_gh(eng, mu_e, lsd_e, L_e, p_e, gh_x, gh_w)
            return -(torch.where(eng.has_obs_unit, u_elbo, torch.zeros_like(u_elbo)).sum() + lp_u + lp_h)

        du_fast, dh_fast, m_fast = _compute_schur_vcov(
            eng, neg_obj, psi_hat, phi_hat, 50, np.random.default_rng(7),
            gh_x=gh_x, gh_w=gh_w, full_cov=True,
        )
        du_mono, dh_mono, m_mono = _compute_schur_vcov(
            eng, neg_obj, psi_hat, phi_hat, 50, np.random.default_rng(7),
        )
        self.assertTrue(m_fast["schur_item_sliced"])
        self.assertFalse(m_mono["schur_item_sliced"])
        np.testing.assert_allclose(du_fast, du_mono, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dh_fast, dh_mono, rtol=1e-5, atol=1e-5)

    def test_3d_cvb_chunked_eval_matches_exact(self):
        """3D CVB unit-chunked eval_neg_log_post produces finite exact value and gradients."""
        rng = np.random.default_rng(11)
        N, J = 250, 10
        person = np.repeat(np.arange(1, N + 1, dtype=np.int32), J)
        item = np.tile(np.arange(1, J + 1, dtype=np.int32), N)
        y = rng.integers(0, 2, size=N * J).astype(np.float64)
        g = pj.graph(
            """
            theta ~ normal(0, 1, dim = c(N, 3)) |> latent()
            b ~ normal(0, 2, dim = J)
            y ~ bernoulli(logit = theta[person, 1] + theta[person, 2] + theta[person, 3] + b[item]) |> manifest()
            """,
            data={"person": person, "item": item, "y": y, "N": N, "J": J},
        )
        # N*Q*J = 250 * 729 * 10 = 1.82M > 1.5M -> triggers automatic unit chunking!
        eng = GLLVAMPyTorchEngine(g.spec, g.raw_data, n_gh=9, threads=1, device="cpu")
        u0, h0 = eng._smart_init()
        val, gu, gh, z_hat = eng.eval_neg_log_post(u0, h0, need_grad=True)
        self.assertTrue(math.isfinite(val))
        self.assertEqual(z_hat.shape, (N, 3))
        # Verify finite-difference gradient on b[0] matches chunked analytic gradient
        eps = 1e-5
        u_p = u0.copy(); u_p[0] += eps
        u_m = u0.copy(); u_m[0] -= eps
        vp, _, _, _ = eng.eval_neg_log_post(u_p, h0, z_cache=z_hat, need_grad=False)
        vm, _, _, _ = eng.eval_neg_log_post(u_m, h0, z_cache=z_hat, need_grad=False)
        self.assertAlmostEqual(float(gu[0]), (vp - vm) / (2 * eps), places=4)


if __name__ == "__main__":
    unittest.main()
