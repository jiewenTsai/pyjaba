"""Tests for deepening features: A1 affine guard, A2 amortized iwvi, B1 neural operations, B2 QMC SE."""

import unittest

import numpy as np
import torch

import pyjaba as pj
from stored_graphs import load_graph


class TestDeepeningFeatures(unittest.TestCase):
    def test_a1_one_point_iwvi_refuses_a_nonlinear_predictor(self):
        g = load_graph("quadratic_predictor")
        for kw in (dict(K=1, rule="gh"), dict(amortized=True, max_iter=80)):
            with self.assertRaisesRegex(ValueError, "linear in the latent"):
                g.fit(method="iwvi", n_points=11, draws=100, seed=1, **kw)
        # (theta, b) and (-theta, -b) are the same model, so b = 0, the start, is a saddle. A search that has hardly
        # begun is still there and says so; Adam leaves it.
        stuck, r = g.fit(method="iwvi", K=8, max_iter=1, draws=100, seed=1), g.fit(method="iwvi", K=16, draws=400, seed=1)
        self.assertFalse(stuck.converged)
        self.assertTrue(r.converged)
        self.assertGreater(r.log_evidence, stuck.log_evidence + 20.0)

    def test_a2_iwvi_amortized_true_delegates_to_amvi(self):
        g = load_graph("rasch_100x6")
        res = g.fit(method="iwvi", amortized=True, n_points=11, hidden=32, max_iter=120, batch_size=50, polish=15, draws=150, seed=1)
        self.assertTrue(res.converged)
        self.assertTrue(res.diagnostics["amortized"])
        self.assertGreater(float(np.corrcoef(res.estimate, np.linspace(-1.0, 1.0, 6))[0, 1]), 0.90)

    def test_b1_nn_monotone_and_softplus_auto_louis_ggn(self):
        g = load_graph("nn_monotone")
        th = np.random.default_rng(103).normal(size=180)  # the abilities behind the stored responses
        res = g.fit(method="cvb", n_points=9, draws=150, seed=1)
        self.assertTrue(res.converged)
        self.assertEqual(res.diagnostics["curvature_used"], "louis_ggn")
        self.assertTrue(np.all(np.isfinite(res.estimate)))
        self.assertTrue(np.all(res.sd > 0.0))
        self.assertGreater(float(np.corrcoef(res.unit_mean[:, 0], th)[0, 1]), 0.70)

        # Also check nn_mlp + softplus
        res_mlp = load_graph("nn_mlp").fit(method="cvb", n_points=7, draws=100, seed=1)
        self.assertEqual(res_mlp.diagnostics["curvature_used"], "louis_ggn")
        self.assertTrue(np.all(np.isfinite(res_mlp.estimate)))

    def test_b2_iwvi_mc_qmc_marginal_hess_se_calibration(self):
        rng = np.random.default_rng(2026)
        N, J = 250, 8
        a_t = np.exp(np.linspace(-0.3, 0.3, J))
        b_t = np.linspace(-1.1, 1.1, J)
        th = rng.normal(0.0, 1.0, size=N)
        Y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(a_t[None, :] * (th[:, None] - b_t[None, :]))))).astype(float)
        m = pj.Model(n_units=N)
        m.param("a", pj.LogNormal(0.0, 0.5), shape=J).param("b", pj.Normal(0.0, 2.0), shape=J).latent("theta")
        m.predictor(lambda p, lat: p["a"] * (lat["theta"].unsqueeze(-1) - p["b"]), y=Y)
        r_cvb = m.fit(method="cvb", n_points=11, draws=400, seed=1)
        r_iw = m.fit(method="iwvi", K=16, rule="mc", batch_size=125, max_iter=350, draws=400, seed=1)
        self.assertTrue(r_iw.converged)
        self.assertEqual(r_iw.diagnostics["se_method"], "qmc_marginal_hess")
        self.assertGreaterEqual(r_iw.diagnostics["K_qmc"], 64)
        self.assertGreater(float(np.corrcoef(r_iw.estimate, r_cvb.estimate)[0, 1]), 0.995)
        se_ratio = float(np.mean(r_iw.sd) / np.mean(r_cvb.sd))
        self.assertGreater(se_ratio, 0.90)
        self.assertLess(se_ratio, 1.10)

    def test_unfolding_hcm_cosh_and_log_cosh(self):
        r_cvb = load_graph("unfolding_log_cosh").fit(method="cvb", n_points=11, draws=200, seed=1)
        self.assertTrue(r_cvb.converged)
        # Also verify log(cosh(...)) directly
        r_cosh = load_graph("unfolding_log_of_cosh").fit(method="cvb", n_points=11, draws=100, seed=1)
        self.assertTrue(r_cosh.converged)
        self.assertAlmostEqual(r_cvb.log_evidence, r_cosh.log_evidence, places=4)

    def test_pytorch2_torch_compile_parity(self):
        self.assertTrue(pj.torch_compile_available())
        g = load_graph("rasch_120x6")
        r_eager = g.fit(method="cvb", n_points=9, draws=200, seed=1, compile="off")
        r_comp = g.fit(method="cvb", n_points=9, draws=200, seed=1, compile=True)
        self.assertTrue(r_comp.converged)
        self.assertTrue(r_comp.diagnostics["torch_compile"])
        self.assertFalse(r_eager.diagnostics["torch_compile"])
        self.assertAlmostEqual(r_eager.log_evidence, r_comp.log_evidence, places=5)
        self.assertLess(float(np.max(np.abs(r_eager.estimate - r_comp.estimate))), 1e-4)

        r_amvi_c = g.fit(method="iwvi", amortized=True, n_points=9, hidden=24, max_iter=40, batch_size=60, polish=10, draws=100, seed=1, compile="on")
        self.assertTrue(r_amvi_c.converged)
        self.assertTrue(r_amvi_c.diagnostics["torch_compile"])

    def test_compile_ast_fn_parity_and_bounds(self):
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
        ref = eval_ast(ast_node, env, context="obs", plate_var="person", l1_tensors=l1, n_units=N)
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
        g = load_graph("rasch_120x6", y=Y.ravel())
        r_amvi_64 = g.fit(method="iwvi", amortized=True, n_points=9, hidden=24, max_iter=60, batch_size=60, polish=15, draws=150, seed=1, pretrain_dtype="float64")
        r_amvi_32 = g.fit(method="iwvi", amortized=True, n_points=9, hidden=24, max_iter=60, batch_size=60, polish=15, draws=150, seed=1, pretrain_dtype="float32")
        self.assertTrue(r_amvi_32.converged)
        self.assertEqual(r_amvi_32.diagnostics["pretrain_dtype"], "float32")
        self.assertEqual(r_amvi_64.diagnostics["pretrain_dtype"], "float64")
        self.assertLess(float(np.max(np.abs(r_amvi_32.estimate - r_amvi_64.estimate))), 0.05)

        r_iwvi_32 = g.fit(method="iwvi", K=8, max_iter=80, batch_size=60, draws=150, seed=1, pretrain_dtype="float32")
        self.assertEqual(r_iwvi_32.diagnostics["pretrain_dtype"], "float32")
        self.assertTrue(np.all(np.isfinite(r_iwvi_32.estimate)))

        r_gvaq_naive = g.fit(method="iwvi", K=1, rule="gh", n_points=9, se="cond", draws=150, seed=1)
        self.assertTrue(r_gvaq_naive.converged)
        self.assertEqual(r_gvaq_naive.diagnostics["se_method"], "naive_hess")
        self.assertTrue(np.all(r_gvaq_naive.sd > 0))

    def test_sparse_louis_ggn_and_predict_curve_in_engine(self):
        N, J = 150, 8
        g = load_graph("2pl_150x8")
        r_dense = g.fit(method="cvb", n_points=9, curvature="louis_ggn", sparse_curvature="off", draws=200, seed=1)
        r_sparse = g.fit(method="cvb", n_points=9, curvature="louis_ggn", sparse_curvature="on", draws=200, seed=1)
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
        r_fmc_d = g.fit(method="cvb", n_points=7, curvature="fisher_mc", fisher_draws=6, sparse_curvature="off", draws=100, seed=2)
        r_fmc_s = g.fit(method="cvb", n_points=7, curvature="fisher_mc", fisher_draws=6, sparse_curvature="on", draws=100, seed=2)
        self.assertTrue(r_fmc_s.diagnostics["sparse_curvature"])
        self.assertAlmostEqual(r_fmc_d.log_evidence, r_fmc_s.log_evidence, places=9)

    def test_iwvi_does_not_fit_the_error_of_its_nodes(self):
        """A last search on fixed nodes raised the reported bound by up to 300 and doubled the error of the loadings."""
        rng = np.random.default_rng(42)
        N, J, D = 300, 16, 4
        trait, a_t, b_t, theta = np.repeat(np.arange(D), 4), rng.uniform(0.8, 1.5, J), rng.normal(0.0, 0.8, J), rng.normal(size=(N, D))
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(a_t * theta[:, trait] - b_t)))).astype(float)

        def model(predictor, prior_a, shape_a):
            m = pj.Model(n_units=N).param("a", prior_a, shape=shape_a).param("b", pj.Normal(0.0, 2.0), shape=J)
            m.latent("theta", pj.Normal(0.0, 1.0), shape=D).predictor(predictor, y=y)
            return m

        known = model(lambda p, lat: p["a"] * lat["theta"][..., trait] - p["b"], pj.LogNormal(0.0, 0.5), J)
        fits = {K: known.fit(method="iwvi", K=K, max_iter=400, draws=400, seed=1) for K in (4, 64)}
        for r in fits.values():
            self.assertTrue(r.converged)
            self.assertLess(np.sqrt(np.mean((r.estimate[:J] - a_t) ** 2)), 0.3)
        self.assertLess(abs(fits[4].log_evidence - fits[64].log_evidence), 10.0)
        # loadings that can be rotated freely: the curvature is flat in those directions
        free = model(lambda p, lat: lat["theta"] @ p["a"].T - p["b"], pj.Normal(0.0, 1.5), (J, D))
        self.assertFalse(free.fit(method="iwvi", K=16, max_iter=400, draws=50, seed=1).converged)


if __name__ == "__main__":
    unittest.main()
