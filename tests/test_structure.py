"""The structure read from the expressions covers every derivative that is not zero, and the Hessian built on it is exact."""

import unittest

import numpy as np
import torch

import pyjaba as pj
from pyjaba.engine import GLLVAMPyTorchEngine

N, J, G = 12, 6, 3
R = np.random.default_rng(5)
BASE = dict(N=N, J=J, G=G, K1=2, C=3, person=np.repeat(np.arange(N), J) + 1, item=np.tile(np.arange(J), N) + 1,
            grp=np.repeat(R.integers(1, G + 1, N), J), g=R.integers(1, G + 1, N), x=R.normal(size=N * J), w=R.normal(size=N))
YB, YK, YN = R.integers(0, 2, N * J), R.integers(1, 4, N * J), R.normal(size=N * J)
TH = "theta ~ normal(0, 1, dim = N) |> latent()\n"
MODELS = {
    "2pl": (TH + "a ~ lognormal(0, 1, dim = J)\nb ~ normal(0, 1, dim = J)\ny ~ bernoulli(logit = a[item] * (theta[person] - b[item])) |> manifest()", YB),
    "shared slope": (TH + "k ~ lognormal(0, 1)\nb ~ normal(0, 1, dim = J)\nbeta ~ normal(0, 1)\ny ~ bernoulli(logit = k * theta[person] - b[item] + beta * x) |> manifest()", YB),
    "hierarchical": (TH + "mu ~ normal(0, 1)\ntau ~ half_normal(1)\nb ~ normal(mu, tau, dim = J)\ny ~ bernoulli(logit = theta[person] - b[item]) |> manifest()", YB),
    "graded": (TH + "a ~ lognormal(0, 1, dim = J)\ncut ~ normal(0, 1, dim = c(J, K1)) |> ordered(axis = 2)\ny ~ ordered_logistic(a[item] * theta[person], cut[item, ]) |> manifest()", YK),
    "group mean": ("m ~ normal(0, 1, dim = G)\ntheta ~ normal(m[g], 1, dim = N) |> latent()\nb ~ normal(0, 1, dim = J)\ny ~ bernoulli(logit = theta[person] - b[item]) |> manifest()", YB),
    "normal with sd": (TH + "s ~ half_normal(1, dim = J)\nb ~ normal(0, 1, dim = J)\ny ~ normal(theta[person] + b[item], s[item]) |> manifest()", YN),
    "two latents": ("t1 ~ normal(0, 1, dim = N) |> latent()\nt2 ~ normal(0, 1, dim = N) |> latent()\na ~ normal(0, 1, dim = J)\nb ~ normal(0, 1, dim = J)\ny ~ normal(a[item] * t1[person] + x * t2[person] - b[item], 1) |> manifest()", YN),
    "group by item": (TH + "d ~ normal(0, 1, dim = c(G, J))\ny ~ bernoulli(logit = theta[person] - d[grp, item]) |> manifest()", YB),
    "classes": ("p ~ dirichlet(c(2, 2, 2))\nk ~ categorical(p, dim = N) |> latent()\nal ~ normal(0, 1, dim = c(J, C))\ny ~ bernoulli(logit = al[item, k[person]]) |> manifest()", YB),
    "classes first": ("p ~ dirichlet(c(2, 2, 2))\nk ~ categorical(p, dim = N) |> latent()\nal ~ normal(0, 1, dim = c(C, J))\ny ~ bernoulli(logit = al[k[person], item]) |> manifest()", YB),
}


def engine(name):
    src, y = MODELS[name]
    return GLLVAMPyTorchEngine(*pj.graph(src, dict(BASE, y=y)).to_spec())


class TestStructure(unittest.TestCase):
    def test_the_reads_and_links_cover_every_nonzero_derivative(self):
        for name in MODELS:
            with self.subTest(name):
                eng = engine(name)
                reads, link = eng._response_reads(), eng._response_groups()[2]
                for seed in range(3):
                    rng = np.random.default_rng(seed)
                    h = torch.as_tensor(rng.normal(0, 0.3, eng.dim_h))
                    u = torch.as_tensor(rng.normal(0, 0.5, eng.q_u))

                    for grid, _, kw in eng._layer1_grids(eng._freeze_layer1_posterior(u.numpy(), h.numpy())):  # one for each class
                        z = torch.as_tensor(rng.normal(size=(eng.n_units, 1, grid.shape[2])))

                        def terms(v):
                            return torch.cat(eng._unit_elements(z, eng._unpack_env(v, h)[0], **kw), dim=2)[:, 0]

                        jac = torch.autograd.functional.jacobian(terms, u).permute(2, 0, 1)
                        self.assertFalse(bool(((jac != 0) & ~reads).any()))
                        hess = torch.autograd.functional.hessian(lambda v: terms(v).sum() + eng._unpack_env(v, h)[1], u).numpy()
                        self.assertFalse(bool(((np.abs(hess) > 1e-12) & ~link).any()))

    def test_items_share_a_derivative(self):
        self.assertEqual(len(engine("2pl")._response_groups()[0]), 2)
        self.assertEqual(len(engine("graded")._response_groups()[0]), 3)
        self.assertEqual(len(engine("group by item")._response_groups()[0]), 1)

    def test_louis_hessian_is_the_second_derivative_of_the_marginal(self):
        for name in MODELS:
            with self.subTest(name):
                eng = engine(name)
                u, h = np.random.default_rng(1).normal(0, 0.2, eng.q_u), np.zeros(eng.dim_h)
                zc = eng.eval_neg_log_post(u, h, need_grad=False, newton_steps=25)[3]
                H = eng._louis_hessian(u, h, zc)
                step = 1e-4 * np.random.default_rng(2).normal(size=eng.q_u)
                g = [eng.eval_neg_log_post(u + s * step, h, z_cache=zc, need_grad=True, newton_steps=0)[1] for s in (1, -1)]
                np.testing.assert_allclose(H @ step, 0.5 * (g[0] - g[1]), rtol=2e-3, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
