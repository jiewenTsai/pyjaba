"""Tests for deepening features: A1 affine guard, A2 amortized iwvi, B1 neural DSL ops, B2 QMC SE, B3 jaba_data, B4 alignment."""

import unittest
import numpy as np
import pyjaba as pj


class TestDeepeningFeatures(unittest.TestCase):
    def test_a1_non_affine_unfolding_triggers_gvaq_and_amvi_fallback(self):
        rng = np.random.default_rng(101)
        N, J = 120, 6
        b_t = np.linspace(-1.2, 1.2, J)
        th = rng.normal(0.0, 1.0, size=N)
        eta = 1.0 - 0.8 * (th[:, None] - b_t[None, :]) ** 2
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
        data = pj.jaba_data(Y)
        code = """
            c0    ~ normal(0, 2)
            b     ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            eta   <- c0 - 0.8 * (theta[person] - b[item])^2
            y     ~ bernoulli(logit = eta) |> manifest()
        """
        g = pj.graph(code, data)
        r_gvaq = g.fit(method="iwvi", K=1, rule="gh", points=11, S_draws=100, seed=1)
        r_amvi = g.fit(method="iwvi", amortized=True, points=11, steps=80, S_draws=100, seed=1)
        self.assertTrue(r_gvaq.converged)
        self.assertTrue(r_amvi.converged)
        self.assertTrue(r_gvaq.diagnostics.get("affine_fallback", False))
        self.assertTrue(r_amvi.diagnostics.get("affine_fallback", False))
        self.assertEqual(r_gvaq.diagnostics.get("requested_method"), "iwvi")
        self.assertEqual(r_amvi.diagnostics.get("requested_method"), "iwvi")

    def test_a2_iwvi_amortized_true_delegates_to_amvi(self):
        rng = np.random.default_rng(102)
        N, J = 100, 6
        b_t = np.linspace(-1.0, 1.0, J)
        th = rng.normal(0.0, 1.0, size=N)
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(th[:, None] - b_t[None, :])))).astype(float)
        code = """
            b     ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y     ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
        """
        g = pj.graph(code, pj.jaba_data(Y))
        res = g.fit(method="iwvi", amortized=True, points=11, hidden=32, steps=120, batch=50, polish=15, S_draws=150, seed=1)
        self.assertTrue(res.converged)
        self.assertTrue(res.diagnostics["amortized"])
        self.assertGreater(float(np.corrcoef(res.estimate, b_t)[0, 1]), 0.90)

    def test_b1_neural_dsl_nn_monotone_and_softplus_auto_louis_ggn(self):
        rng = np.random.default_rng(103)
        N, J, H = 180, 6, 3
        th = rng.normal(0.0, 1.0, size=N)
        b_t = np.linspace(-1.0, 1.0, J)
        logits = 1.3 * np.tanh(1.1 * (th[:, None] - b_t[None, :])) + 0.4 * (th[:, None] - b_t[None, :])
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(float)
        d = pj.jaba_data(Y)
        d["H"] = H
        code = """
            w1    ~ normal(0, 1, dim = c(J, H))
            b1    ~ normal(0, 1.5, dim = c(J, H))
            w2    ~ normal(0, 1, dim = c(J, H))
            b2    ~ normal(0, 1.5, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            eta   <- nn_monotone(theta[person], w1[item, ], b1[item, ], w2[item, ], b2[item])
            y     ~ bernoulli(logit = eta) |> manifest()
        """
        g = pj.graph(code, d)
        res = g.fit(method="cvb", points=9, S_draws=150, seed=1)
        self.assertTrue(res.converged)
        self.assertEqual(res.diagnostics["curvature_used"], "louis_ggn")
        self.assertTrue(np.all(np.isfinite(res.estimate)))
        self.assertTrue(np.all(res.sd > 0.0))
        self.assertGreater(float(np.corrcoef(res.unit_mean[:, 0], th)[0, 1]), 0.70)

        # Also check nn_mlp + softplus
        code_mlp = """
            w1    ~ normal(0, 1, dim = c(J, H))
            b1    ~ normal(0, 1.5, dim = c(J, H))
            w2    ~ normal(0, 1, dim = c(J, H))
            theta ~ normal(0, 1, dim = N) |> latent()
            eta   <- nn_mlp(theta[person], w1[item, ], b1[item, ], w2[item, ]) + softplus(0.1)
            y     ~ bernoulli(logit = eta) |> manifest()
        """
        res_mlp = pj.graph(code_mlp, d).fit(method="cvb", points=7, S_draws=100, seed=1)
        self.assertEqual(res_mlp.diagnostics["curvature_used"], "louis_ggn")
        self.assertTrue(np.all(np.isfinite(res_mlp.estimate)))

    def test_b2_iwvi_mc_qmc_marginal_hess_se_calibration(self):
        rng = np.random.default_rng(2026)
        N, J = 250, 8
        a_t = np.exp(np.linspace(-0.3, 0.3, J))
        b_t = np.linspace(-1.1, 1.1, J)
        th = rng.normal(0.0, 1.0, size=N)
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(a_t[None, :] * (th[:, None] - b_t[None, :]))))).astype(float)
        code = """
            a     ~ lognormal(0, 0.5, dim = J)
            b     ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            eta   <- a[item] * (theta[person] - b[item])
            y     ~ bernoulli(logit = eta) |> manifest()
        """
        g = pj.graph(code, pj.jaba_data(Y))
        r_cvb = g.fit(method="cvb", points=11, S_draws=400, seed=1)
        r_iw = g.fit(method="iwvi", K=16, rule="mc", batch=125, steps=350, polish=30, S_draws=400, seed=1)
        self.assertTrue(r_iw.converged)
        self.assertEqual(r_iw.diagnostics["se_method"], "qmc_marginal_hess")
        self.assertGreaterEqual(r_iw.diagnostics["K_qmc"], 64)
        self.assertGreater(float(np.corrcoef(r_iw.estimate, r_cvb.estimate)[0, 1]), 0.995)
        se_ratio = float(np.mean(r_iw.sd) / np.mean(r_cvb.sd))
        self.assertGreater(se_ratio, 0.90)
        self.assertLess(se_ratio, 1.10)

    def test_b3_jaba_data_wide_missing_rt_cov(self):
        Y = np.array([[1.0, 0.0, np.nan], [0.0, 1.0, 1.0], [np.nan, np.nan, np.nan]])
        T = np.array([[2.0, 3.0, np.nan], [1.5, np.nan, 4.0], [np.nan, np.nan, np.nan]])
        X = np.array([[0.5, -1.0], [1.2, 0.3], [0.0, 0.0]])
        d = pj.jaba_data(Y, time=T, cov=X)
        self.assertEqual(d["N"], 2)  # 3rd all-missing person dropped
        self.assertEqual(d["J"], 3)
        self.assertEqual(len(d["y"]), 5)
        self.assertEqual(len(d["lt"]), 4)
        self.assertEqual(d["X"].shape, (2, 2))
        self.assertEqual(d["P"], 2)

    def test_b4_align_loadings_and_align_classes(self):
        A_ref = np.array([[1.2, 0.1], [1.0, 0.0], [0.1, 1.3], [0.0, 1.1]])
        # Orthogonal 90-deg rotation + sign flip
        R_true = np.array([[0.0, -1.0], [1.0, 0.0]])
        A_rot = A_ref @ R_true
        A_al, R_est = pj.align_loadings(A_rot, reference=A_ref, rotate=True)
        self.assertLess(float(np.max(np.abs(A_al - A_ref))), 1e-10)
        self.assertLess(float(np.max(np.abs(R_est @ R_est.T - np.eye(2)))), 1e-10)

        # Permuted discrete class profiles
        P_ref = np.array([[0.1, 0.2, 0.1], [0.5, 0.6, 0.4], [0.9, 0.85, 0.95]])
        P_perm = P_ref[[2, 0, 1]]
        P_al, perm = pj.align_classes(P_perm, reference=P_ref)
        self.assertLess(float(np.max(np.abs(P_al - P_ref))), 1e-12)
        self.assertEqual(perm.tolist(), [1, 2, 0])

    def test_unfolding_hcm_cosh_and_log_cosh(self):
        rng = np.random.default_rng(303)
        N, J = 180, 8
        delta_t = np.linspace(-1.5, 1.5, J)
        rho_t = np.full(J, 1.2)
        th = rng.normal(0.0, 1.0, size=N)
        eta = np.log(np.cosh(rho_t[None, :])) - np.log(np.cosh(th[:, None] - delta_t[None, :]))
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
        d = pj.jaba_data(Y)
        code = """
            delta ~ normal(0, 2, dim = J)
            rho   ~ half_normal(2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            eta   <- log_cosh(rho[item]) - log_cosh(theta[person] - delta[item])
            y     ~ bernoulli(logit = eta) |> manifest()
        """
        g = pj.graph(code, d)
        r_cvb = g.fit(method="cvb", points=11, S_draws=200, seed=1)
        r_gvaq = g.fit(method="iwvi", K=1, rule="gh", points=11, S_draws=200, seed=1)
        self.assertTrue(r_cvb.converged)
        self.assertTrue(r_gvaq.converged)
        self.assertTrue(r_gvaq.diagnostics.get("affine_fallback", False))
        # Also verify log(cosh(...)) directly
        code2 = code.replace("log_cosh(", "log(cosh(").replace("delta[item])", "delta[item]))").replace("rho[item])", "rho[item]))")
        r_cosh = pj.graph(code2, d).fit(method="cvb", points=11, S_draws=100, seed=1)
        self.assertTrue(r_cosh.converged)
        self.assertAlmostEqual(r_cvb.log_evidence, r_cosh.log_evidence, places=4)

    def test_pytorch2_torch_compile_parity(self):
        self.assertTrue(pj.torch_compile_available())
        rng = np.random.default_rng(404)
        N, J = 120, 6
        b_t = np.linspace(-1.0, 1.0, J)
        th = rng.normal(0.0, 1.0, size=N)
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(th[:, None] - b_t[None, :])))).astype(float)
        code = """
            b     ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y     ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
        """
        g = pj.graph(code, pj.jaba_data(Y))
        r_eager = g.fit(method="cvb", points=9, S_draws=200, seed=1, compile="off")
        r_comp = g.fit(method="cvb", points=9, S_draws=200, seed=1, compile=True)
        self.assertTrue(r_comp.converged)
        self.assertTrue(r_comp.diagnostics["torch_compile"])
        self.assertFalse(r_eager.diagnostics["torch_compile"])
        self.assertAlmostEqual(r_eager.log_evidence, r_comp.log_evidence, places=5)
        self.assertLess(float(np.max(np.abs(r_eager.estimate - r_comp.estimate))), 1e-4)

        r_amvi_c = g.fit(method="iwvi", amortized=True, points=9, hidden=24, steps=40, batch=60, polish=10, S_draws=100, seed=1, compile="on")
        self.assertTrue(r_amvi_c.converged)
        self.assertTrue(r_amvi_c.diagnostics["torch_compile"])

    def test_compile_ast_fn_parity_and_bounds(self):
        import torch
        from pyjaba.ast_eval import compile_ast_fn, eval_ast

        # Test fused log(cosh(a[item] * theta[person] - b[item]))
        ast_node = {
            "kind": "call",
            "fn": "log",
            "args": [
                {
                    "kind": "call",
                    "fn": "cosh",
                    "args": [
                        {
                            "kind": "call",
                            "fn": "-",
                            "args": [
                                {
                                    "kind": "call",
                                    "fn": "*",
                                    "args": [
                                        {"kind": "index", "target": {"kind": "var", "name": "a"}, "idx": [{"kind": "var", "name": "item"}]},
                                        {"kind": "index", "target": {"kind": "var", "name": "theta"}, "idx": [{"kind": "var", "name": "person"}]},
                                    ],
                                },
                                {"kind": "index", "target": {"kind": "var", "name": "b"}, "idx": [{"kind": "var", "name": "item"}]},
                            ],
                        }
                    ],
                }
            ],
        }
        N, Q, J = 15, 5, 4
        env = {
            "a": torch.tensor([1.0, 1.3, 0.8, 1.5], dtype=torch.float64),
            "b": torch.tensor([-0.5, 0.0, 0.4, 1.1], dtype=torch.float64),
            "item": torch.arange(1, J + 1, dtype=torch.long).view(1, 1, J).expand(N, 1, J),
        }
        l1 = {"theta": torch.linspace(-2.0, 2.0, N * Q, dtype=torch.float64).view(N, Q, 1)}
        fn = compile_ast_fn(ast_node, context="obs", plate_var="person", trusted_indices=True)
        ref = eval_ast(ast_node, env, context="obs", plate_var="person", l1_tensors=l1, n_units=N, r_max=J)
        out1 = fn(env, l1, N)
        out2 = fn(env, l1, N)
        self.assertLess(float((out1 - ref).abs().max().item()), 1e-13)
        self.assertLess(float((out2 - ref).abs().max().item()), 1e-13)

        # Out-of-range index still raises on first call
        bad_env = dict(env, item=torch.full((N, 1, J), J + 2, dtype=torch.long))
        fn_bad = compile_ast_fn(ast_node, context="obs", plate_var="person", trusted_indices=True)
        with self.assertRaises(IndexError):
            fn_bad(bad_env, l1, N)

    def test_pretrain_dtype_float32_and_chunked_naive_se(self):
        rng = np.random.default_rng(505)
        N, J = 120, 6
        b_t = np.linspace(-1.0, 1.0, J)
        th = rng.normal(0.0, 1.0, size=N)
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(th[:, None] - b_t[None, :])))).astype(float)
        code = """
            b     ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y     ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
        """
        g = pj.graph(code, pj.jaba_data(Y))
        r_amvi_64 = g.fit(method="iwvi", amortized=True, points=9, hidden=24, steps=60, batch=60, polish=15, S_draws=150, seed=1, pretrain_dtype="float64")
        r_amvi_32 = g.fit(method="iwvi", amortized=True, points=9, hidden=24, steps=60, batch=60, polish=15, S_draws=150, seed=1, pretrain_dtype="float32")
        self.assertTrue(r_amvi_32.converged)
        self.assertEqual(r_amvi_32.diagnostics["pretrain_dtype"], "float32")
        self.assertEqual(r_amvi_64.diagnostics["pretrain_dtype"], "float64")
        self.assertLess(float(np.max(np.abs(r_amvi_32.estimate - r_amvi_64.estimate))), 0.05)

        r_iwvi_32 = g.fit(method="iwvi", K=8, steps=80, batch=60, S_draws=150, seed=1, pretrain_dtype="float32")
        self.assertEqual(r_iwvi_32.diagnostics["pretrain_dtype"], "float32")
        self.assertTrue(np.all(np.isfinite(r_iwvi_32.estimate)))

        r_gvaq_naive = g.fit(method="iwvi", K=1, rule="gh", points=9, se="naive", S_draws=150, seed=1)
        self.assertTrue(r_gvaq_naive.converged)
        self.assertEqual(r_gvaq_naive.diagnostics["se_method"], "naive_hess")
        self.assertTrue(np.all(r_gvaq_naive.sd > 0))

    def test_sparse_louis_ggn_and_predict_curve_in_engine(self):
        rng = np.random.default_rng(606)
        N, J = 150, 8
        a_t = np.linspace(0.7, 1.4, J)
        b_t = np.linspace(-1.2, 1.2, J)
        th = rng.normal(0.0, 1.0, size=N)
        eta = a_t[None, :] * th[:, None] - b_t[None, :]
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
        code = """
            a     ~ lognormal(0, 0.5, dim = J)
            b     ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y     ~ bernoulli(logit = a[item] * theta[person] - b[item]) |> manifest()
        """
        g = pj.graph(code, pj.jaba_data(Y))
        r_dense = g.fit(method="cvb", points=9, curvature="louis_ggn", sparse_curvature="off", S_draws=200, seed=1)
        r_sparse = g.fit(method="cvb", points=9, curvature="louis_ggn", sparse_curvature="on", S_draws=200, seed=1)
        self.assertTrue(r_sparse.converged)
        self.assertTrue(r_sparse.diagnostics["sparse_curvature"])
        self.assertTrue(r_sparse.diagnostics["banded_cholesky"])
        self.assertFalse(r_dense.diagnostics["sparse_curvature"])
        self.assertAlmostEqual(r_dense.log_evidence, r_sparse.log_evidence, places=9)
        np.testing.assert_allclose(r_dense.estimate, r_sparse.estimate, atol=1e-10)
        np.testing.assert_allclose(r_dense.sd, r_sparse.sd, atol=1e-10)

        # predict_curve on in-sample units + custom theta grid (ICC with epistemic bands)
        p_in = r_sparse.predict_curve()
        p_in_d = r_dense.predict_curve()
        self.assertEqual(p_in["eta_mean"].shape, (N, J))
        self.assertEqual(p_in["prob_mean"].shape, (N, J))
        np.testing.assert_allclose(p_in["eta_mean"], p_in_d["eta_mean"], atol=1e-12)
        np.testing.assert_allclose(p_in["eta_sd"], p_in_d["eta_sd"], atol=1e-10)
        np.testing.assert_allclose(p_in["prob_mean"], p_in_d["prob_mean"], atol=1e-10)
        self.assertTrue(np.all(p_in["eta_sd"] > 0))
        self.assertTrue(np.all((p_in["prob_lower"] <= p_in["prob_mean"]) & (p_in["prob_mean"] <= p_in["prob_upper"])))

        grid = np.linspace(-2.5, 2.5, 11)
        p_grid = g.predict_curve(r_sparse, theta=grid, level=0.90)
        self.assertEqual(p_grid["prob_mean"].shape, (11, J))
        # Monotone ICC: higher theta -> higher prob_mean for every item
        self.assertTrue(np.all(np.diff(p_grid["prob_mean"], axis=0) > 0))

        # Also test sparse Fisher MC parity
        r_fmc_d = g.fit(method="cvb", points=7, curvature="fisher_mc", fisher_mc_draws=6, sparse_curvature="off", S_draws=100, seed=2)
        r_fmc_s = g.fit(method="cvb", points=7, curvature="fisher_mc", fisher_mc_draws=6, sparse_curvature="on", S_draws=100, seed=2)
        self.assertTrue(r_fmc_s.diagnostics["sparse_curvature"])
        self.assertAlmostEqual(r_fmc_d.log_evidence, r_fmc_s.log_evidence, places=9)


if __name__ == "__main__":
    unittest.main()
