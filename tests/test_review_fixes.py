"""Regression tests for defects that converged silently to a wrong posterior."""

import unittest

import numpy as np
import torch

import pyjaba as pj
from stored_graphs import load_graph


def _responses(prob, rng):
    return (rng.uniform(size=prob.shape) < prob).astype(float)


def _additive_model(y):
    """y[i, j] = theta[i] + b[j] + error, with b ~ normal(mu, tau) and unknown mu, tau, sigma."""
    m = pj.Model(n_units=len(y)).hyper("mu", pj.Normal(0.0, 1.0)).hyper("tau", pj.HalfNormal(1.0)).hyper("sigma", pj.HalfNormal(1.0))
    m.param("b", pj.Normal("mu", "tau"), shape=y.shape[1]).latent("theta")
    m.predictor(lambda p, lat: lat["theta"].unsqueeze(-1) + p["b"], family="normal", y=y, sigma="sigma")
    return m


class TestReviewFixes(unittest.TestCase):
    def test_grid_rule_gives_continuous_hyperparameter_draws(self):
        """Quantiles match the exact posterior; the 5 quadrature nodes are not the draws."""
        rng = np.random.default_rng(3)
        G, n = 12, 5
        grp = np.repeat(np.arange(G), n)
        y = 0.5 + 0.6 * rng.normal(size=G)[grp] + 0.8 * rng.normal(size=G * n)
        g = pj.Model(n_units=G).hyper("sigma", pj.HalfNormal(1.0))
        g.param("b", pj.Normal(0.0, 5.0)).param("tau", pj.HalfNormal(1.0)).latent("theta")
        g.predictor(lambda p, lat: (p["b"] + p["tau"] * lat["theta"]).unsqueeze(-1).expand(-1, -1, n), family="normal", y=y.reshape(G, n), sigma="sigma")
        r = g.fit(method="cvb", S_draws=20000, seed=1)
        s = r.draws[:, r.par_names.index("sigma")]
        # exact quantiles from a 3-D grid over (b, log tau, log sigma)
        np.testing.assert_allclose(np.quantile(s, [0.025, 0.975]), [0.6895, 1.0364], atol=0.015)
        self.assertGreater(len(np.unique(s)), 5000)
        one = g.fit(method="cvb", outer_gh=1, S_draws=200, seed=1)  # one node: Laplace in Layer 3
        self.assertTrue(np.isfinite(one.estimate).all())

    def test_zero_mean_loadings_do_not_stop_at_the_saddle(self):
        N, J = 250, 6
        g = load_graph("2pl_zero_mean_slopes")
        for kw in ({"method": "cvb"}, {"method": "iwvi", "K": 1, "rule": "gh"}):
            r = g.fit(S_draws=500, seed=1, **kw)
            self.assertTrue(r.converged)
            self.assertLess(r.sd.max(), 1.0)
            self.assertGreater(r.estimate[:J].min(), 0.2)

        m = pj.Model(n_units=N)
        m.param("a", pj.Normal(0.0, 1.0), shape=(J,))
        m.param("b", pj.Normal(0.0, 1.5), shape=(J,))
        m.latent("theta", pj.Normal(0.0, 1.0))
        y_t = torch.tensor(g.to_spec()[1]["y"].reshape(N, 1, J))

        @m.log_likelihood
        def ll(p, lat, mod):
            return pj.bernoulli_logit_loglik(y_t, lat["theta"].unsqueeze(-1) * p["a"] - p["b"]).sum(-1)

        r_m = m.fit(method="cvb", S_draws=500, seed=1)
        self.assertTrue(r_m.converged)
        self.assertLess(r_m.sd.max(), 1.0)

    def test_indefinite_curvature_is_not_convergence(self):
        from pyjaba.engine import GLLVAMPyTorchEngine

        rng = np.random.default_rng(1)
        y = _responses(1 / (1 + np.exp(-np.outer(rng.normal(size=200), np.ones(6)))), rng)
        g = pj.Model(n_units=200).param("a", pj.Normal(0.0, 1.0), shape=6).latent("theta")
        g.predictor(lambda p, lat: p["a"] * lat["theta"].unsqueeze(-1), y=y)
        eng = GLLVAMPyTorchEngine(*g.to_spec())
        eng._smart_init = lambda: (np.zeros(eng.q_u), np.zeros(eng.dim_h))
        r = eng.fit(method="cvb", S_draws=50)
        self.assertFalse(r.converged)
        self.assertGreater(r.diagnostics["damping_added"], 1.0)

    def test_joint_mode_solvers_refuse_an_unknown_prior_scale(self):
        g = load_graph("rasch_unknown_scale")
        for kw in ({}, {"rule": "gh"}, {"K": 1, "rule": "gh"}, {"amortized": True}):
            with self.assertRaisesRegex(ValueError, "unknown scale"):
                g.fit(method="iwvi", **kw)
        self.assertTrue(np.isfinite(g.fit(method="cvb", S_draws=100).estimate).all())
        # an unknown mean alone keeps the joint density bounded
        ok = load_graph("rasch_known_scale").fit(method="iwvi", K=1, rule="gh", S_draws=100)
        self.assertTrue(np.isfinite(ok.estimate).all())

    def test_mean_of_a_data_column_ignores_padding(self):
        """Groups of 1 to 9 rows: the two graphs read `x - mean(x)` and `x - mx`, where the number mx is that mean."""
        fits = [
            load_graph(f"covariate_minus_{m}").fit(method="cvb", S_draws=200, seed=1) for m in ("its_mean", "a_number")
        ]
        np.testing.assert_allclose(fits[0].estimate, fits[1].estimate, atol=1e-6)

    def test_cvb_centres_layer_2_on_the_mean(self):
        """A coefficient with a skewed posterior: exact mean by quadrature, the mode is 0.3 sd away."""
        y = np.r_[np.zeros(12), 1.0, np.zeros(11)]
        g = pj.Model().param("b", pj.Normal(-2.0, 2.0))
        g.predictor(lambda p: p["b"].expand(24), y=y)
        b = np.linspace(-14, 4, 20001)
        lp = -0.5 * ((b + 2) / 2) ** 2 + y.sum() * b - len(y) * np.logaddexp(0, b)
        w = np.exp(lp - lp.max()) / np.exp(lp - lp.max()).sum()
        mean, mode = (w * b).sum(), b[lp.argmax()]
        sd = np.sqrt((w * (b - mean) ** 2).sum())
        est = g.fit(method="cvb", S_draws=20000, seed=1).estimate[0]
        self.assertGreater(abs(mode - mean) / sd, 0.15)
        self.assertLess(abs(est - mean) / sd, 0.08)

    def test_cvb_keeps_the_mode_when_the_mean_steps_do_not_converge(self):
        """A weakly identified 3PL: the correction must not leave the region where the curvature is positive."""
        for seed in range(4):
            rng = np.random.default_rng(seed)
            N, J = 150, 5
            y = _responses(0.22 + 0.78 / (1 + np.exp(-(1.4 * rng.normal(size=(N, 1)) - np.linspace(-1, 1, J)))), rng)
            r = load_graph("3pl_150x5", y=y.ravel()).fit(method="cvb", S_draws=1000, seed=1)
            self.assertIn("mean_corrected", r.diagnostics)
            self.assertLess(r.sd.max(), 3.0)

    def test_cvb_keeps_the_mode_when_the_bound_is_not_higher_at_the_mean(self):
        """3PL data for which the mean steps shrink and the curvature is positive, but almost flat (slopes near 200)."""
        f = load_graph("3pl_400x10").fit(method="cvb", S_draws=2000, seed=1)
        self.assertLess(f.estimate[:10].max(), 10.0)

    def test_predict_curve_with_two_latent_variables(self):
        g = load_graph("two_latents_known_slopes")
        d = g.to_spec()[1]
        A = np.column_stack([d["A1"], d["A2"]])
        r = g.fit(method="cvb", n_gh=7, S_draws=100, seed=1)
        eta = r.unit_mean @ A.T - r._laplace_state["u_hat"]
        np.testing.assert_allclose(r.predict_curve()["eta_mean"], eta, atol=1e-10)

    def test_three_hyperparameters_use_the_requested_grid(self):
        """Three points per dimension gave 90% coverage of tau for a nominal 95%."""
        rng = np.random.default_rng(3)
        N, J = 25, 5
        g = _additive_model(rng.normal(size=(N, 1)) + 0.7 * rng.normal(size=J) + 0.5 * rng.normal(size=(N, J)))
        self.assertEqual(g.fit(method="cvb", S_draws=100, seed=1).diagnostics["outer_nodes"], 125)
        self.assertEqual(g.fit(method="cvb", outer_gh=3, S_draws=100, seed=1).diagnostics["outer_nodes"], 27)

    def test_hyperparameter_curvature_with_much_data(self):
        """Second differences over h need precise inner modes: the se of mu was 0.10 where NUTS gives 0.32."""
        r = load_graph("2pl_hierarchical_500x20").fit(method="cvb", S_draws=2000, seed=1)
        est, sd = dict(zip(r.par_names, r.estimate)), dict(zip(r.par_names, r.sd))
        self.assertTrue(r.converged)
        self.assertAlmostEqual(sd["mu"], est["tau"] / np.sqrt(20), delta=0.06)

    def test_grouped_hessian_equals_finite_differences(self):
        from pyjaba.sparse_hess import eval_colored_hessian

        st = load_graph("2pl_latent_regression").fit(method="cvb", n_gh=21, S_draws=10, seed=1)._laplace_state
        eng, u, h = st["engine"], st["u_hat"], st["h_hat"]
        z_ref = eng.eval_neg_log_post(u, h, None, False, 30)[3]
        new = eng._louis_hessian(u, h, z_ref)
        old = eval_colored_hessian(lambda q: eng.eval_neg_log_post(q, h, z_cache=z_ref)[1], u, eng.coloring)
        np.testing.assert_allclose(new, old, atol=1e-4 * np.abs(old).max())
        owner, (groups, hub), _ = eng._groups_cache
        self.assertLessEqual(len(owner), 4)  # not one per item
        self.assertTrue(hub.any())
        np.testing.assert_allclose(eng._hessian_u(u, h, z_ref), old, atol=1e-4 * np.abs(old).max())

    def test_one_quadrature_point_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least 3 quadrature points"):
            load_graph("rasch_30x5").fit(method="cvb", n_gh=1)

    def test_psis_reaches_a_long_left_tail(self):
        """log tau has a long left tail when tau may be zero: k was 1.28 with a symmetric proposal."""
        rng = np.random.default_rng([7, 208])
        N, J = 50, 8
        mu, tau, sigma = rng.normal(), abs(rng.normal()), abs(rng.normal())
        b = mu + tau * rng.normal(size=J)
        y = rng.normal(size=(N, 1)) + b + sigma * rng.normal(size=(N, J))
        r = _additive_model(y).fit(method="cvb", outer_method="psis", M_psis=128, S_draws=200, seed=208)
        self.assertLess(r.diagnostics["pareto_k_h"], 0.7)

    def test_every_latent_interaction_is_seen(self):
        from pyjaba.engine import GLLVAMPyTorchEngine
        from pyjaba.solvers_vi import _is_eta_affine_in_theta

        def of_person(name):
            return {"kind": "index", "target": {"kind": "var", "name": name}, "idx": [{"kind": "var", "name": "person"}]}

        for pair in (None, ("t1", "t3"), ("t2", "t3")):
            spec, data = load_graph("three_latents").to_spec()  # eta = b[item] + t1[person] + t2[person] + t3[person]
            if pair:
                product = {"kind": "call", "fn": "*", "args": [of_person(t) for t in pair]}
                spec["outcomes"][0]["eta_ast"] = {"kind": "call", "fn": "+", "args": [spec["outcomes"][0]["eta_ast"], product]}
            self.assertEqual(_is_eta_affine_in_theta(GLLVAMPyTorchEngine(spec, data)), pair is None)


if __name__ == "__main__":
    unittest.main()
