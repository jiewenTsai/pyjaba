"""The teaching plugins in examples/plugins give the answers of the built-in iwvi()."""

import runpy
import unittest
from pathlib import Path

import numpy as np

import pyjaba as pj
from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.plugin import VariationalProblem

PLUGINS = Path(__file__).resolve().parents[1] / "examples" / "plugins"


class TestTeachingPlugins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("gvaq", "gva", "amvi"):
            runpy.run_path(str(PLUGINS / f"{name}.py"))
        rng = np.random.default_rng(7)
        N, J = 200, 6
        y = (rng.uniform(size=(N, J)) < 1 / (1 + np.exp(-(rng.normal(size=(N, 1)) - np.linspace(-1, 1, J))))).astype(float)
        code = """
            a ~ lognormal(0, 0.5, dim = J)
            b ~ normal(0, 2, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = a[item] * theta[person] - b[item]) |> manifest()
        """
        cls.g = pj.graph(code, pj.jaba_data(y))
        cls.ref = cls.g.fit(method="iwvi", K=1, rule="gh", points=15, S_draws=4000, seed=1)

    def test_gvaq_is_iwvi_with_one_point_and_quadrature(self):
        r = self.g.fit(method="gvaq", points=15, S_draws=4000, seed=1)
        self.assertAlmostEqual(r.log_evidence, self.ref.log_evidence, places=4)
        np.testing.assert_allclose(r.estimate, self.ref.estimate, atol=1e-3)
        np.testing.assert_allclose(r.sd, self.ref.sd, rtol=0.02)

    def test_gva_agrees_up_to_monte_carlo_error(self):
        r = self.g.fit(method="gva", K=64, S_draws=1000, seed=1)
        self.assertTrue(r.converged)
        self.assertLess(np.abs((r.estimate - self.ref.estimate) / self.ref.sd).max(), 0.5)

    def test_amvi_reaches_the_same_bound(self):
        r = self.g.fit(method="amvi", steps=200, hidden=32, polish=200, S_draws=1000, seed=1)
        self.assertAlmostEqual(r.log_evidence, self.ref.log_evidence, places=1)
        self.assertGreaterEqual(r.diagnostics["amortization_gap"], 0.0)

    def test_eta_moments_are_those_of_the_linear_predictor(self):
        prob = VariationalProblem(GLLVAMPyTorchEngine(*self.g.to_spec()))
        ctx = prob.eval_context(*prob.init_tensors(requires_grad=False))  # q(z) = N(0, exp(-0.35)^2) for every person
        m = ctx.eta_moments()[0]
        a, b = ctx.params["a"].numpy(), ctx.params["b"].numpy()
        np.testing.assert_allclose(m["eta_mean"][0, 0].numpy(), -b, atol=1e-12)
        np.testing.assert_allclose(m["eta_var"][0, 0].numpy(), (a * np.exp(-0.35)) ** 2, rtol=1e-12)

    def test_a_plugin_stops_when_the_joint_density_has_no_mode(self):
        g = pj.graph(
            """
            m ~ normal(0, 1)
            s ~ half_normal(1)
            b ~ normal(m, s, dim = J)
            theta ~ normal(0, 1, dim = N) |> latent()
            y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
            """,
            pj.jaba_data(np.random.default_rng(1).integers(0, 2, size=(20, 4)).astype(float)),
        )
        with self.assertRaisesRegex(ValueError, "unknown scale"):
            g.fit(method="gvaq")


if __name__ == "__main__":
    unittest.main()
