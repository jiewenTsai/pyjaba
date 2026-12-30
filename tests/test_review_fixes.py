"""Regression tests for defects that converged silently to a wrong posterior."""

import unittest

import numpy as np
import torch

import pyjaba as pj

RASCH_HIER = """
mu_b ~ normal(0, 2)
tau_b ~ half_normal(1)
b ~ normal(mu_b, {scale}, dim = J)
theta ~ normal(0, 1, dim = N) |> latent()
y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
"""


def _long(prob, rng):
    N, J = prob.shape
    y = (rng.uniform(size=(N, J)) < prob).astype(float)
    return y, dict(N=N, J=J, person=np.repeat(np.arange(N), J) + 1, item=np.tile(np.arange(J), N) + 1, y=y.ravel())


class TestReviewFixes(unittest.TestCase):
    def test_grid_rule_gives_continuous_hyperparameter_draws(self):
        """Quantiles match the exact posterior; the 5 quadrature nodes are not the draws."""
        rng = np.random.default_rng(3)
        G, n = 12, 5
        grp = np.repeat(np.arange(G), n)
        y = 0.5 + 0.6 * rng.normal(size=G)[grp] + 0.8 * rng.normal(size=G * n)
        g = pj.graph(
            """
            b ~ normal(0, 5)
            tau ~ half_normal(1)
            sigma ~ half_normal(1)
            theta ~ normal(0, 1, dim = G) |> latent()
            y ~ normal(b + tau * theta[grp], sigma) |> manifest()
            """,
            dict(G=G, grp=grp + 1, y=y),
        )
        r = g.fit(method="cvb", S_draws=20000, seed=1)
        s = r.draws[:, r.par_names.index("sigma")]
        # exact quantiles from a 3-D grid over (b, log tau, log sigma)
        np.testing.assert_allclose(np.quantile(s, [0.025, 0.975]), [0.6895, 1.0364], atol=0.015)
        self.assertGreater(len(np.unique(s)), 5000)
        one = g.fit(method="cvb", outer_gh=1, S_draws=200, seed=1)  # one node: Laplace in Layer 3
        self.assertTrue(np.isfinite(one.estimate).all())

    def test_zero_mean_loadings_do_not_stop_at_the_saddle(self):
        rng = np.random.default_rng(1)
        N, J = 250, 6
        a = np.exp(0.3 * rng.normal(size=J))
        y, d = _long(1 / (1 + np.exp(-np.outer(rng.normal(size=N), a))), rng)
        g = pj.graph(
            """
            a ~ normal(0, 1, dim = J)
            b ~ normal(0, 1.5, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = a[item] * theta[person] - b[item]) |> manifest()
            """,
            d,
        )
        for kw in ({"method": "cvb"}, {"method": "iwvi", "K": 1, "rule": "gh"}):
            r = g.fit(S_draws=500, seed=1, **kw)
            self.assertTrue(r.converged)
            self.assertLess(r.sd.max(), 1.0)
            self.assertGreater(r.estimate[:J].min(), 0.2)

        m = pj.Model(n_units=N)
        m.param("a", pj.Normal(0.0, 1.0), shape=(J,))
        m.param("b", pj.Normal(0.0, 1.5), shape=(J,))
        m.latent("theta", pj.Normal(0.0, 1.0))
        y_t = torch.tensor(y).unsqueeze(1)

        @m.log_likelihood
        def ll(p, lat, mod):
            return pj.bernoulli_logit_loglik(y_t, lat["theta"].unsqueeze(-1) * p["a"] - p["b"]).sum(-1)

        r_m = m.fit(method="cvb", S_draws=500, seed=1)
        self.assertTrue(r_m.converged)
        self.assertLess(r_m.sd.max(), 1.0)

    def test_indefinite_curvature_is_not_convergence(self):
        from pyjaba.engine import GLLVAMPyTorchEngine

        rng = np.random.default_rng(1)
        _, d = _long(1 / (1 + np.exp(-np.outer(rng.normal(size=200), np.ones(6)))), rng)
        g = pj.graph(
            """
            a ~ normal(0, 1, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = a[item] * theta[person]) |> manifest()
            """,
            d,
        )
        eng = GLLVAMPyTorchEngine(*g.to_spec())
        eng._smart_init = lambda: (np.zeros(eng.q_u), np.zeros(eng.dim_h))
        r = eng.fit(method="cvb", S_draws=50)
        self.assertFalse(r.converged)
        self.assertGreater(r.diagnostics["damping_added"], 1.0)

    def test_joint_mode_solvers_refuse_an_unknown_prior_scale(self):
        rng = np.random.default_rng(5)
        _, d = _long(1 / (1 + np.exp(-(rng.normal(size=(100, 1)) - 0.15 * rng.normal(size=10)))), rng)
        g = pj.graph(RASCH_HIER.format(scale="tau_b"), d)
        for kw in ({}, {"rule": "gh"}, {"K": 1, "rule": "gh"}, {"amortized": True}):
            with self.assertRaisesRegex(ValueError, "unknown scale"):
                g.fit(method="iwvi", **kw)
        self.assertTrue(np.isfinite(g.fit(method="cvb", S_draws=100).estimate).all())
        # an unknown mean alone keeps the joint density bounded
        ok = pj.graph(RASCH_HIER.format(scale="0.5"), d).fit(method="iwvi", K=1, rule="gh", S_draws=100)
        self.assertTrue(np.isfinite(ok.estimate).all())

    def test_mean_of_a_data_column_ignores_padding(self):
        rng = np.random.default_rng(2)
        G = 40
        grp = np.repeat(np.arange(G), rng.integers(1, 10, size=G))
        x = rng.normal(5.0, 1.0, size=len(grp))
        y = 1 + 0.8 * (x - x.mean()) + 0.5 * rng.normal(size=G)[grp] + 0.4 * rng.normal(size=len(grp))
        src = """
            b0 ~ normal(0, 5)
            b1 ~ normal(0, 5)
            s ~ half_normal(1)
            t0 ~ half_normal(1)
            u ~ normal(0, 1, dim = G) |> latent()
            y ~ normal(b0 + b1 * (x - {m}) + t0 * u[grp], s) |> manifest()
        """
        d = dict(G=G, grp=grp + 1, x=x, y=y, mx=x.mean())
        fits = [pj.graph(src.format(m=m), d).fit(method="cvb", S_draws=200, seed=1) for m in ("mean(x)", "mx")]
        np.testing.assert_allclose(fits[0].estimate, fits[1].estimate, atol=1e-6)

    def test_cvb_centres_layer_2_on_the_mean(self):
        """A coefficient with a skewed posterior: exact mean by quadrature, the mode is 0.3 sd away."""
        x = np.repeat([0.0, 1.0], 12)
        y = np.r_[np.zeros(12), 1.0, np.zeros(11)]
        g = pj.graph("b ~ normal(-2, 2)\ny ~ bernoulli(logit = b) |> manifest()", dict(y=y, x=x))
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
            _, d = _long(0.22 + 0.78 / (1 + np.exp(-(1.4 * rng.normal(size=(N, 1)) - np.linspace(-1, 1, J)))), rng)
            r = pj.graph(
                """
                a ~ lognormal(0, 0.5, dim = J)
                d ~ normal(0, 2, dim = J)
                g ~ beta(5, 17, dim = J)
                theta ~ normal(0, 1, dim = N) |> latent()
                y ~ bernoulli(g[item] + (1 - g[item]) * plogis(a[item] * theta[person] - d[item])) |> manifest()
                """,
                d,
            ).fit(method="cvb", S_draws=1000, seed=1)
            self.assertIn("mean_corrected", r.diagnostics)
            self.assertLess(r.sd.max(), 3.0)

    def test_cvb_keeps_the_mode_when_the_bound_is_not_higher_at_the_mean(self):
        """3PL data for which the mean steps shrink and the curvature is positive, but almost flat (slopes near 200)."""
        r = np.random.default_rng([44, 400, 10])
        N, J = 400, 10
        a, b, th = np.exp(0.5 * r.normal(size=J)), 1.5 * r.normal(size=J), r.normal(size=N)
        g = r.beta(5, 17, size=J)
        _, d = _long(g + (1 - g) / (1 + np.exp(-(a * th[:, None] - b))), r)
        f = pj.graph(
            """
            a ~ lognormal(0, 0.5, dim = J)
            d ~ normal(0, 1.5, dim = J)
            g ~ beta(5, 17, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(g[item] + (1 - g[item]) * plogis(a[item] * theta[person] - d[item])) |> manifest()
            """,
            d,
        ).fit(method="cvb", S_draws=2000, seed=1)
        self.assertLess(f.estimate[:J].max(), 10.0)

    def test_predict_curve_with_two_latent_variables(self):
        rng = np.random.default_rng(2)
        N, J = 60, 6
        A = rng.uniform(0.5, 1.5, size=(J, 2))
        _, d = _long(1 / (1 + np.exp(-(rng.normal(size=(N, 2)) @ A.T))), rng)
        g = pj.graph(
            """
            b ~ normal(0, 1, dim = J)
            t1 ~ normal(0, 1, dim = N) |> latent()
            t2 ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = A1[item] * t1[person] + A2[item] * t2[person] - b[item]) |> manifest()
            """,
            dict(d, A1=A[:, 0], A2=A[:, 1]),
        )
        r = g.fit(method="cvb", n_gh=7, S_draws=100, seed=1)
        eta = r.unit_mean @ A.T - r._laplace_state["u_hat"]
        np.testing.assert_allclose(r.predict_curve()["eta_mean"], eta, atol=1e-10)

    def test_three_hyperparameters_use_the_requested_grid(self):
        """Three points per dimension gave 90% coverage of tau for a nominal 95%."""
        rng = np.random.default_rng(3)
        N, J = 25, 5
        d = dict(N=N, J=J, person=np.repeat(np.arange(N), J) + 1, item=np.tile(np.arange(J), N) + 1)
        d["y"] = (rng.normal(size=(N, 1)) + 0.7 * rng.normal(size=J) + 0.5 * rng.normal(size=(N, J))).ravel()
        g = pj.graph(
            """
            mu ~ normal(0, 1)
            tau ~ half_normal(1)
            sigma ~ half_normal(1)
            b ~ normal(mu, tau, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ normal(theta[person] + b[item], sigma) |> manifest()
            """,
            d,
        )
        self.assertEqual(g.fit(method="cvb", S_draws=100, seed=1).diagnostics["outer_nodes"], 125)
        self.assertEqual(g.fit(method="cvb", outer_gh=3, S_draws=100, seed=1).diagnostics["outer_nodes"], 27)

    def _hierarchical(self, N, J, seed):
        rng = np.random.default_rng(seed)
        a, b, theta = np.exp(0.3 * rng.normal(size=J)), rng.normal(size=J), rng.normal(size=N)
        _, d = _long(1 / (1 + np.exp(-a * (theta[:, None] - b))), rng)
        return pj.graph(
            """
            mu ~ normal(0, 2)
            tau ~ half_normal(1)
            a ~ lognormal(0, 0.5, dim = J)
            b ~ normal(mu, tau, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = a[item] * (theta[person] - b[item])) |> manifest()
            """,
            d,
        )

    def test_hyperparameter_curvature_with_much_data(self):
        """Second differences over h need precise inner modes: the se of mu was 0.10 where NUTS gives 0.32."""
        r = self._hierarchical(500, 20, 1).fit(method="cvb", S_draws=2000, seed=1)
        est, sd = dict(zip(r.par_names, r.estimate)), dict(zip(r.par_names, r.sd))
        self.assertTrue(r.converged)
        self.assertAlmostEqual(sd["mu"], est["tau"] / np.sqrt(20), delta=0.06)

    def test_grouped_hessian_equals_finite_differences(self):
        from pyjaba.sparse_hess import eval_colored_hessian

        rng = np.random.default_rng(5)
        N, J = 80, 10
        x, z, theta = rng.normal(size=N * J), rng.normal(size=N), rng.normal(size=N)
        _, d = _long(1 / (1 + np.exp(-(theta[:, None] + 0.5 * x.reshape(N, J)))), rng)
        g = pj.graph(
            """
            b ~ normal(0, 1.5, dim = J)
            a ~ lognormal(0, 0.5, dim = J)
            w ~ normal(0, 1)
            v ~ normal(0, 1)
            theta ~ normal(v * z, 1, dim = N) |> latent()
            y ~ bernoulli(logit = a[item] * theta[person] - b[item] + w * x) |> manifest()
            """,
            dict(d, x=x, z=z),
        )
        st = g.fit(method="cvb", n_gh=21, S_draws=10, seed=1)._laplace_state
        eng, u, h = st["engine"], st["u_hat"], st["h_hat"]
        z_ref = eng.eval_neg_log_post(u, h, None, False, 30)[3]
        new = eng._louis_hessian(u, h, z_ref)
        old = eval_colored_hessian(
            lambda q: eng.eval_neg_log_post(q, h, z_cache=z_ref)[1], u, eng.hess_rows, eng.hess_cols, eng.color_groups
        )
        np.testing.assert_allclose(new, old, atol=1e-4 * np.abs(old).max())
        owner, (groups, hub), _ = eng._groups_cache
        self.assertLessEqual(len(owner), 4)  # not one per item
        self.assertTrue(hub.any())
        # wrong groups are noticed and the finite differences take over
        eng._groups_cache = ([o.roll(1, dims=1) for o in owner], (groups, hub), eng._groups_cache[2])
        self.assertIsNone(eng._louis_hessian(u, h, z_ref))
        np.testing.assert_allclose(eng._hessian_u(u, h, z_ref), old, atol=1e-4 * np.abs(old).max())

    def test_one_quadrature_point_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least 3 quadrature points"):
            self._hierarchical(30, 4, 1).fit(method="cvb", n_gh=1)

    def test_psis_reaches_a_long_left_tail(self):
        """log tau has a long left tail when tau may be zero: k was 1.28 with a symmetric proposal."""
        rng = np.random.default_rng([7, 208])
        N, J = 50, 8
        mu, tau, sigma = rng.normal(), abs(rng.normal()), abs(rng.normal())
        b = mu + tau * rng.normal(size=J)
        y = rng.normal(size=(N, 1)) + b + sigma * rng.normal(size=(N, J))
        g = pj.graph(
            """
            mu ~ normal(0, 1)
            tau ~ half_normal(1)
            sigma ~ half_normal(1)
            b ~ normal(mu, tau, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ normal(theta[person] + b[item], sigma) |> manifest()
            """,
            dict(N=N, J=J, person=np.repeat(np.arange(N), J) + 1, item=np.tile(np.arange(J), N) + 1, y=y.ravel()),
        )
        r = g.fit(method="cvb", outer_method="psis", M_psis=128, S_draws=200, seed=208)
        self.assertLess(r.diagnostics["pareto_k_h"], 0.7)

    def test_every_latent_interaction_is_seen(self):
        from pyjaba.engine import GLLVAMPyTorchEngine
        from pyjaba.solvers_vi import _is_eta_affine_in_theta

        N, J = 30, 4
        d = dict(N=N, J=J, person=np.repeat(np.arange(N), J) + 1, item=np.tile(np.arange(J), N) + 1, y=np.random.default_rng(1).normal(size=N * J))
        src = "b ~ normal(0, 1, dim = J)\n" + "".join(f"t{k} ~ normal(0, 1, dim = N) |> latent()\n" for k in (1, 2, 3))
        for extra, affine in (("", True), (" + t1[person]*t3[person]", False), (" + t2[person]*t3[person]", False)):
            g = pj.graph(src + f"y ~ normal(b[item] + t1[person] + t2[person] + t3[person]{extra}, 1) |> manifest()", d)
            self.assertEqual(_is_eta_affine_in_theta(GLLVAMPyTorchEngine(*g.to_spec())), affine)


if __name__ == "__main__":
    unittest.main()
