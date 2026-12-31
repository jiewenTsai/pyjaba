"""The pure core and the rows of a model: value, gradient and curvature by automatic differentiation only."""

import shutil
import unittest

import numpy as np
import torch

from pyjaba.core import Core, export_core
from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.marginal import Units
from stored_graphs import load_graph

COVERED = ["2pl_150x8", "graded", "graded_first_slope_fixed", "2pl_zero_mean_slopes", "rasch_known_scale", "structure_hierarchical"]
OTHER = ["2pl_latent_regression", "3pl_150x5", "latent_classes", "quadratic_predictor", "nn_monotone"]


def example(dist: str, n_units: int = 40, n_rows: int = 4):
    rng = np.random.default_rng(1)
    cats = 2 if dist == "bernoulli" else 4
    a, theta = np.exp(0.3 * rng.normal(size=n_rows)), rng.normal(size=n_units)
    cut = np.sort(rng.normal(size=(n_rows, cats - 1)), axis=1)
    p = 1.0 / (1.0 + np.exp(-(cut[None] - (theta[:, None] * a)[..., None])))
    answer = (rng.random((n_units, n_rows, 1)) > p).sum(axis=2)
    y, row = np.repeat(np.arange(cats) + (cats > 2), n_rows).astype(float), np.tile(np.arange(n_rows), cats)
    W = np.zeros((n_units, len(y)))
    np.put_along_axis(W, np.arange(n_rows) + n_rows * answer, 1.0, axis=1)
    W[0, :: n_rows] = 0.0  # a missing response
    weight = np.ones(n_units)
    weight[1] = 3.0  # three units with these responses
    z = np.linspace(-6.0, 6.0, 31)
    log_w = -0.5 * z ** 2
    x = cut if cats > 2 else np.zeros((n_rows, 0))
    use = np.r_[: 2 * n_rows] if cats == 2 else np.r_[:n_rows, 2 * n_rows : (1 + cats) * n_rows]
    parts = [a[:, None], np.zeros(n_rows), x, y, row, W, weight, use, z[:, None], log_w - np.log(np.exp(log_w).sum())]
    core = Core(dist, "logit", () if cats == 2 else (("cut", cats - 1),))
    return core, [torch.as_tensor(v) for v in parts]


class TestCore(unittest.TestCase):
    def test_gradient_and_curvature(self):
        for dist in ("bernoulli", "ordered_logistic"):
            with self.subTest(dist):
                core, (c, o, x, y, row, W, weight, use, z, log_w) = example(dist)
                n = torch.cat([c.T, o[None], x.T])
                value = lambda v: core(v.reshape(n.shape)[:1].T, v.reshape(n.shape)[1], v.reshape(n.shape)[2:].T, y, row, W, weight, use, z, log_w)[0]
                _, g, H = core(c, o, x, y, row, W, weight, use, z, log_w)
                torch.testing.assert_close(g, torch.autograd.functional.jacobian(value, n.reshape(-1))[use])
                torch.testing.assert_close(H, torch.autograd.functional.hessian(value, n.reshape(-1))[use][:, use])

    @unittest.skipIf(shutil.which("g++") is None, "needs a C++ compiler")
    def test_an_exported_core_takes_other_sizes(self):
        import tempfile

        core, small = example("ordered_logistic")
        with tempfile.TemporaryDirectory() as folder:
            run = torch._inductor.aoti_load_package(export_core(core, small, f"{folder}/graded.pt2"))
            _, large = example("ordered_logistic", 90, 7)
            for a, b in zip(run(*large), core(*large)):
                torch.testing.assert_close(a, b)


class TestRows(unittest.TestCase):
    def test_which_models_have_a_table(self):
        for names, form in ((COVERED, "Rows"), (OTHER, "Units")):
            for name in names:
                with self.subTest(name):
                    g = load_graph(name)
                    eng = GLLVAMPyTorchEngine(g._spec, g._clean_data)
                    self.assertEqual(type(eng.marginal(np.zeros(eng.q_u), np.zeros(eng.dim_h))).__name__, form)

    def test_missing_and_repeated_responses(self):
        g = load_graph("graded")
        d = {k: np.asarray(v).copy() for k, v in g._clean_data.items()}
        d["y"] = d["y"].astype(float)
        d["y"][::6] = np.nan
        d["item"][1] = d["item"][int(np.flatnonzero(d["person"] == d["person"][1])[-1])]  # one item twice
        eng = GLLVAMPyTorchEngine(g._spec, d)
        u, h = 0.1 * np.arange(eng.q_u) / eng.q_u, np.zeros(eng.dim_h)
        np.testing.assert_allclose(eng.marginal(u, h).curvature(u), Units(eng).curvature(u), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
