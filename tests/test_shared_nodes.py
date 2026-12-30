"""One set of nodes for all units gives the integral that nodes of its own for each unit give."""

import unittest
import warnings

import numpy as np

import pyjaba as pj  # noqa: F401
from pyjaba.engine import GLLVAMPyTorchEngine
from stored_graphs import load_graph

SHARED = ["2pl_150x8", "graded", "3pl_150x5", "structure_hierarchical", "structure_classes", "latent_classes", "nn_monotone"]
OWN = ["2pl_latent_regression", "rasch_person_covariates", "structure_group_mean"]
COSTLY = ["poisson_glmm", "structure_normal_with_sd"]  # a cell for almost every response


def engine(name: str, n_points: int = 11, **data) -> GLLVAMPyTorchEngine:
    g = load_graph(name, **data)
    return GLLVAMPyTorchEngine(g._spec, g._clean_data, n_points=n_points)


def point(eng: GLLVAMPyTorchEngine, seed: int = 1):
    rng = np.random.default_rng(seed)
    return 0.3 * rng.normal(size=eng.q_u), 0.3 * rng.normal(size=eng.dim_h)


def own(eng: GLLVAMPyTorchEngine) -> GLLVAMPyTorchEngine:
    eng._shared = None
    return eng


class TestSharedNodes(unittest.TestCase):
    def same(self, a: GLLVAMPyTorchEngine, b: GLLVAMPyTorchEngine) -> None:
        u, h = point(a)
        a.refine_nodes(u, h)
        (va, ga, ha, za), (vb, gb, hb, zb) = a.eval_neg_log_post(u, h), b.eval_neg_log_post(u, h)
        self.assertLess(abs(va - vb), 1e-3)
        np.testing.assert_allclose(np.concatenate([ga, ha]), np.concatenate([gb, hb]), atol=2e-3)
        np.testing.assert_allclose(a._hessian_u(u, h, za), b._hessian_u(u, h, zb), atol=1e-2)
        (ma, sa), (mb, sb) = a._compute_unit_scores(u, h, za), b._compute_unit_scores(u, h, zb)
        if ma is not None:
            np.testing.assert_allclose(np.hstack([ma, sa]), np.hstack([mb, sb]), atol=1e-3)

    def test_same_value_gradient_hessian_and_scores(self):
        for name in SHARED:
            with self.subTest(name):
                a = engine(name, 15)
                self.assertIsNotNone(a._shared)
                self.same(a, own(engine(name, 31)))
                self.assertIsNotNone(a._shared)

    def test_missing_responses_and_units_without_any(self):
        y = load_graph("graded")._clean_data["y"].astype(float).copy()
        y[::7] = np.nan
        person = load_graph("graded")._clean_data["person"]
        y[person == 3] = np.nan
        self.same(engine("graded", 15, y=y), own(engine("graded", 31, y=y)))

    def test_sparse_counts(self):
        a, b = engine("2pl_150x8"), engine("2pl_150x8")
        b._shared._full = False
        u, h = point(a)
        (va, ga, _, _), (vb, gb, _, _) = a.eval_neg_log_post(u, h), b.eval_neg_log_post(u, h)
        self.assertTrue(b._shared.parts[0][1].is_sparse)
        self.assertAlmostEqual(va, vb, places=8)
        np.testing.assert_allclose(ga, gb, atol=1e-8)
        np.testing.assert_allclose(a._hessian_u(u, h, None), b._hessian_u(u, h, None), atol=1e-8)

    def test_values_of_the_unit_itself_need_its_own_nodes(self):
        for name in OWN:
            with self.subTest(name):
                self.assertIsNone(engine(name)._shared)
        for name in COSTLY:
            with self.subTest(name):
                eng = engine(name)
                eng.eval_neg_log_post(*point(eng))
                self.assertIsNone(eng._shared)

    def test_a_posterior_with_two_modes(self):
        # theta and -theta fit equally well; nodes around one mode miss the other half
        a = engine("quadratic_predictor")
        u = 0.5 * np.ones(a.q_u)
        a.refine_nodes(u, np.zeros(0))
        value = a.eval_neg_log_post(u, np.zeros(0))[0]
        a._shared._place(a._shared.spacing / 4)
        self.assertLess(abs(value - a.eval_neg_log_post(u, np.zeros(0))[0]), 1e-2)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    unittest.main()
