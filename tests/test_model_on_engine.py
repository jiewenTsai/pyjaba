"""`pj.Model` only declares; these tests check that the one engine gives it the right answer."""

from __future__ import annotations

import itertools
import unittest

import numpy as np
import torch

import pyjaba as pj
from pyjaba.engine import GLLVAMPyTorchEngine


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def _engine(m: pj.Model, n_gh: int = 11) -> GLLVAMPyTorchEngine:
    return GLLVAMPyTorchEngine(*m.to_spec(), n_gh=n_gh)


def _simulate_2pl(n: int, j: int, seed: int):
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=n)
    y = rng.binomial(1, _expit(theta[:, None] * np.linspace(0.8, 1.6, j) - np.linspace(-1.0, 1.0, j)))
    return y.astype(float), theta


def _model_2pl(y, prior_a=pj.Normal(1.0, 1.0)) -> pj.Model:
    n, j = y.shape
    m = pj.Model(n_units=n, name="2pl")
    m.param("a", prior_a, shape=j).param("b", pj.Normal(0.0, 1.5), shape=j).latent("theta")
    m.predictor(lambda p, lat: p["a"] * lat["theta"].unsqueeze(-1) - p["b"], y=y)
    return m


def _model_cdm(y, states, q, shared: bool) -> pj.Model:
    n, j = y.shape
    q_t, need = _t(q), _t(q.sum(axis=1))
    m = pj.Model(n_units=n, name="dina")
    m.param("pi", pj.Dirichlet(torch.full((len(states),), 2.0)), shape=len(states))
    m.param("b0", pj.Normal(-1.0, 2.0), shape=j).param("delta", pj.LogNormal(0.5, 0.7), shape=j)
    m.discrete_latent("alpha", states, log_prior_fn=lambda p: torch.log(p["pi"].clamp(min=1e-12)))

    @m.predictor(y=y)
    def eta(p, lat):
        alpha = lat["alpha"][:1] if shared else lat["alpha"]  # [1 or N, C, K]
        return p["b0"] + p["delta"] * ((alpha @ q_t.T) >= need - 1e-8).double()

    return m


class TestModelEqualsDSL(unittest.TestCase):
    def test_same_answer_as_the_dsl(self):
        y, _ = _simulate_2pl(200, 5, seed=3)
        n, j = y.shape
        g = pj.graph(
            """
            a ~ {a}
            b ~ normal(0, 1.5, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = a[item] * theta[person] - b[item]) |> manifest()
            """.format(a="student_t(4, 0, 1, dim = J)"),
            dict(N=n, J=j, y=y.ravel(), person=np.repeat(np.arange(n), j) + 1, item=np.tile(np.arange(j), n) + 1),
        )
        m = _model_2pl(y, pj.StudentT(4.0, 0.0, 1.0))
        for kw in (dict(method="cvb"), dict(method="iwvi", K=8, rule="gh")):
            r_g, r_m = g.fit(S_draws=300, seed=1, **kw), m.fit(S_draws=300, seed=1, **kw)
            self.assertEqual(r_g.par_names, r_m.par_names)
            self.assertAlmostEqual(r_g.log_evidence, r_m.log_evidence, places=3)
            np.testing.assert_allclose(r_g.estimate, r_m.estimate, atol=1e-3)
            np.testing.assert_allclose(r_g.sd, r_m.sd, atol=1e-3)
            np.testing.assert_allclose(r_g.unit_mean, r_m.unit_mean, atol=1e-3)
            self.assertGreater(r_m.estimate[:j].min(), 0.2)  # zero-mean loadings left the saddle

    def test_large_information_in_a_hyperparameter_is_convergence(self):
        y = 1.0 + 0.5 * np.random.default_rng(1).normal(size=2000)
        r = pj.graph("s ~ half_normal(1)\nmu ~ normal(0, 5)\ny ~ normal(mu, s) |> manifest()", dict(y=y)).fit(S_draws=100)
        self.assertTrue(r.converged)

    def test_a_subset_of_units_matches_the_full_evaluation(self):
        y, _ = _simulate_2pl(30, 4, seed=4)
        eng = _engine(_model_2pl(y))
        env, _, _ = eng._unpack_env(_t(np.linspace(-0.5, 0.5, eng.q_u)), _t([]))
        z = _t(np.random.default_rng(0).normal(size=(30, 3, 1)))
        idx = torch.tensor([7, 2, 19])
        full = eng._unit_log_joint_cont(z, env)
        torch.testing.assert_close(eng._unit_log_joint_cont(z[idx], env, unit_idx=idx), full[idx])


class TestDeclarations(unittest.TestCase):
    def test_what_cannot_be_fitted_is_refused(self):
        y, _ = _simulate_2pl(60, 4, seed=5)
        yt = _t(y).unsqueeze(1)

        def declare(scale):
            m = pj.Model(n_units=60)
            m.hyper("tau", pj.HalfNormal(1.0)).latent("theta")
            m.add_module("net", torch.nn.Linear(1, 4), prior_sd=scale)
            return m

        m = declare("tau")
        with self.assertRaisesRegex(RuntimeError, "No outcome"):
            m.fit()

        @m.log_likelihood
        def ll(p, lat, mod):
            return pj.bernoulli_logit_loglik(yt, mod["net"](lat["theta"].unsqueeze(-1))).sum(-1)

        with self.assertRaisesRegex(ValueError, "one outcome"):
            m.predictor(lambda p: p["tau"], y=y)
        with self.assertRaisesRegex(ValueError, "linear predictor"):
            m.fit(curvature="ggn")
        with self.assertRaisesRegex(ValueError, "unknown scale"):  # network weights with an unknown prior sd
            m.fit(method="iwvi")

        # a hyperparameter inside an opaque prior factor may be a scale too
        m = declare(1.0)
        m.log_likelihood(ll)
        m.log_prior(lambda p, mod: -0.5 * (p["tau"] - 1.0) ** 2)
        with self.assertRaisesRegex(ValueError, "unknown scale"):
            m.fit(method="iwvi")

    def test_inspection(self):
        m = _model_2pl(_simulate_2pl(20, 3, seed=1)[0])
        m.add_module("net", torch.nn.Linear(1, 2))
        self.assertIn("nn.Module(4w)", m.summary())
        self.assertIn("n_net", m.mermaid())
        self.assertTrue(m.to_svg().startswith("<svg"))
        self.assertEqual(m._spec["layer2_u"][-1]["var"], "net.bias")


class TestCurvature(unittest.TestCase):
    def test_ggn_equals_hessian_when_the_predictor_is_linear(self):
        rng = np.random.default_rng(42)
        x = np.column_stack([np.ones(120), rng.normal(size=(120, 3))])
        y = rng.binomial(1, _expit(x @ [-0.3, 0.9, -0.7, 0.5])).astype(float)
        m = pj.Model(n_units=120).param("beta", pj.Normal(0.0, 2.0), shape=4)
        m.predictor(lambda p: _t(x) @ p["beta"], y=y)
        fits = [m.fit(curvature=c, S_draws=100, seed=1) for c in ("hessian", "ggn", "louis_ggn")]
        for r in fits:
            self.assertTrue(r.converged)
            self.assertAlmostEqual(r.log_evidence, fits[0].log_evidence, places=5)
        u = fits[0].diagnostics["u_hat"]
        p = _expit(x @ u)
        exact = x.T @ (x * (p * (1 - p))[:, None]) + np.eye(4) / 4.0
        np.testing.assert_allclose(_engine(m)._curvature_u(u, np.zeros(0), curvature="ggn")[0], exact, atol=1e-8)

    def test_ggn_is_positive_where_a_network_hessian_is_not(self):
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.5, size=(100, 2))
        y = (np.sin(x[:, 0]) * np.cos(x[:, 1]) + 0.2 * rng.normal(size=100) > 0).astype(float)
        m = pj.Model(n_units=100)
        m.add_module("mlp", torch.nn.Sequential(torch.nn.Linear(2, 6), torch.nn.Tanh(), torch.nn.Linear(6, 1)), prior_sd=3.0)
        m.predictor(lambda p, lat, mod: mod["mlp"](_t(x)).squeeze(-1), y=y)
        eng, u = _engine(m), rng.normal(0.0, 0.8, size=m.q_u)
        low = {c: np.linalg.eigvalsh(eng._curvature_u(u, np.zeros(0), curvature=c)[0])[0] for c in ("ggn", "hessian")}
        self.assertGreaterEqual(low["ggn"], 1.0 / 9.0 - 1e-10)  # at least the prior precision
        self.assertLess(low["hessian"], 0.0)

    def test_louis_identity_and_fisher_mc(self):
        y, _ = _simulate_2pl(200, 6, seed=31)
        m = _model_2pl(y)
        r = m.fit(S_draws=50, seed=1)
        u, h, eng = r.diagnostics["u_hat"], np.zeros(0), _engine(m)
        # canonical link and eta linear in u: complete minus missing information is the observed Hessian
        louis = eng._curvature_u(u, h, curvature="louis_ggn")[0]

        def neg_log_post(u_v):
            return -(eng._eval_unit_mll_vector(u_v, _t(h), {}).sum() + eng._unpack_env(u_v, _t(h))[1])

        np.testing.assert_allclose(louis, torch.autograd.functional.hessian(neg_log_post, _t(u)).numpy(), atol=1e-9)

        patterns = np.array(list(itertools.product([0.0, 1.0], repeat=6)))
        e_pat = _engine(_model_2pl(patterns))

        def log_p(u_v):
            return e_pat._eval_unit_mll_vector(u_v, _t([]), {})

        p = np.exp(log_p(_t(u)).detach().numpy())
        self.assertAlmostEqual(p.sum(), 1.0, places=5)
        score = torch.autograd.functional.jacobian(log_p, _t(u)).numpy()
        exact = 200 * (score.T * p) @ score
        fisher = eng._fisher_mc_u(u, h, fisher_mc_draws=32, seed=3) - eng._prior_hessian_u(u, h)
        self.assertLess(np.linalg.norm(fisher - exact) / np.linalg.norm(exact), 0.15)

    def test_sparse_and_dense_curvature_agree_with_a_prior_factor(self):
        rng = np.random.default_rng(77)
        g, j, n = 4, 4, 96
        grp = torch.as_tensor(np.repeat(np.arange(g), n // g))
        a, b = rng.uniform(0.9, 1.5, size=(g, j)), np.linspace(-0.8, 0.8, j) + np.linspace(-0.3, 0.3, g)[:, None]
        y = rng.binomial(1, _expit(a[grp] * rng.normal(size=(n, 1)) - b[grp])).astype(float)
        m = pj.Model(n_units=n)
        m.param("a", pj.Normal(1.0, 1.0), shape=(g, j)).param("b", pj.Normal(0.0, 1.5), shape=(g, j)).latent("theta")
        m.log_prior(lambda p: -0.5 * ((p["b"][1:] - p["b"][:-1]) ** 2).sum() / 0.64)
        m.predictor(lambda p, lat: p["a"][grp].unsqueeze(1) * lat["theta"].unsqueeze(-1) - p["b"][grp].unsqueeze(1), y=y)
        self.assertLess(_engine(m).n_colors, m.q_u)
        for curv in ("louis_ggn", "fisher_mc"):
            ev = [
                m.fit(curvature=curv, sparse_curvature=s, fisher_mc_draws=6, n_gh=7, S_draws=40).log_evidence
                for s in ("on", "off")
            ]
            self.assertAlmostEqual(ev[0], ev[1], places=8)

    def test_auto_curvature(self):
        torch.manual_seed(17)
        y, _ = _simulate_2pl(120, 5, seed=17)
        r = _model_2pl(y).fit(n_gh=7, S_draws=40)
        self.assertEqual(r.diagnostics["curvature_used"], "hessian")

        def network():
            m = pj.Model(n_units=120).latent("theta")
            return m.add_module("net", torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, 5)))

        m = network()
        m.predictor(lambda p, lat, mod: mod["net"](lat["theta"].unsqueeze(-1)), y=y)
        self.assertEqual(m.fit(n_gh=7, S_draws=40).diagnostics["curvature_used"], "louis_ggn")
        r = m.fit(curvature="louis_ggn", louis_gamma=0.8, n_gh=7, S_draws=40)
        self.assertEqual((r.diagnostics["curvature_used"], r.diagnostics["louis_gamma"]), ("louis_ggn", 0.8))

        m = network()  # an opaque log-likelihood has no predictor space
        m.log_likelihood(lambda p, lat, mod: pj.bernoulli_logit_loglik(_t(y).unsqueeze(1), mod["net"](lat["theta"].unsqueeze(-1))).sum(-1))
        self.assertEqual(m.fit(n_gh=7, S_draws=40).diagnostics["curvature_used"], "hessian")


class TestDiscreteLatent(unittest.TestCase):
    STATES = np.array(list(itertools.product([0.0, 1.0], repeat=2)))

    def _data(self, n, q, prob, seed):
        rng = np.random.default_rng(seed)
        alpha = self.STATES[rng.choice(4, size=n, p=prob)]
        has_all = (alpha @ q.T >= q.sum(axis=1) - 1e-8).astype(float)
        return rng.binomial(1, _expit(-1.6 + 3.0 * has_all)).astype(float), alpha

    def test_cdm_recovery(self):
        q = np.array([[1, 0]] * 4 + [[0, 1]] * 4 + [[1, 1]] * 2, dtype=float)
        prob = np.array([0.2, 0.3, 0.2, 0.3])
        y, alpha = self._data(360, q, prob, seed=2026)
        m = _model_cdm(y, self.STATES, q, shared=False)
        chk = m.check()
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["n_states"], 4)
        r = m.fit(curvature="ggn", S_draws=300, seed=1)
        self.assertTrue(r.converged)
        self.assertEqual(r.unit_probs.shape, (360, 4))
        np.testing.assert_allclose(r.unit_probs.sum(axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(r.unit_mean, r.unit_probs @ self.STATES, atol=1e-12)
        self.assertGreater(np.mean((r.unit_mean >= 0.5) == alpha), 0.85)
        self.assertLess(np.max(np.abs(r.estimate[:4] - prob)), 0.12)

    def test_a_predictor_shared_by_all_units_gives_the_same_fit(self):
        """`latent["alpha"][:1]` is a legal shortcut, also when fisher_mc draws one state per unit."""
        q = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [1, 1]], dtype=float)
        y, _ = self._data(160, q, [0.25] * 4, seed=2027)
        for kw in (dict(curvature="louis_ggn", sparse_curvature="on"), dict(curvature="louis_ggn"),
                   dict(curvature="fisher_mc", fisher_mc_draws=8)):
            ev = [_model_cdm(y, self.STATES, q, shared=s).fit(S_draws=40, seed=1, **kw).log_evidence for s in (True, False)]
            self.assertAlmostEqual(ev[0], ev[1], places=8)


class TestPredictLinearized(unittest.TestCase):
    def test_bernoulli_and_normal(self):
        rng = np.random.default_rng(123)
        x = np.column_stack([np.ones(100), rng.normal(size=(100, 2))])
        x_new = np.array([[1.0, -1.5, 0.5], [1.0, 0.0, 0.0], [1.0, 1.8, -1.2]])
        beta = np.array([-0.4, 1.1, -0.8])

        def new_eta(p):
            return _t(x_new) @ p["beta"]

        y = rng.binomial(1, _expit(x @ beta)).astype(float)
        m = pj.Model(n_units=100).param("beta", pj.Normal(0.0, 2.0), shape=3)
        m.predictor(lambda p: _t(x) @ p["beta"], y=y)
        r = m.fit(S_draws=100, seed=1)
        out = m.predict_curve(r, new_eta)
        u = r.diagnostics["u_hat"]
        p = _expit(x @ u)
        cov = np.linalg.inv(x.T @ (x * (p * (1 - p))[:, None]) + np.eye(3) / 4.0)
        var = np.diag(x_new @ cov @ x_new.T)
        np.testing.assert_allclose(out["eta_sd"], np.sqrt(var), atol=1e-6)
        np.testing.assert_allclose(out["prob_mean"], _expit(x_new @ u / np.sqrt(1 + np.pi / 8 * var)), atol=1e-6)
        self.assertTrue(np.all((out["prob_lower"] < out["prob_mean"]) & (out["prob_mean"] < out["prob_upper"])))

        y = x @ beta + 0.5 * rng.normal(size=100)
        m = pj.Model(n_units=100).param("beta", pj.Normal(0.0, 2.0), shape=3)
        m.predictor(lambda p: _t(x) @ p["beta"], family="normal", y=y, sigma=0.5)
        out = m.predict_curve(m.fit(S_draws=100, seed=1), new_eta, family="normal", level=0.90)
        self.assertNotIn("prob_mean", out)
        cov = np.linalg.inv(x.T @ x / 0.25 + np.eye(3) / 4.0)
        np.testing.assert_allclose(out["eta_sd"], np.sqrt(np.diag(x_new @ cov @ x_new.T)), atol=1e-6)
        np.testing.assert_allclose(out["eta_upper"] - out["eta_mean"], 1.6448536269514722 * out["eta_sd"], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
