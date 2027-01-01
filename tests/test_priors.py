"""Every prior density against SciPy."""

import numpy as np
import pytest
import torch
from scipy import stats

import pyjaba as pj
from pyjaba.engine import GLLVAMPyTorchEngine
from pyjaba.ast_eval import OP_REGISTRY
from pyjaba.ops import PRIOR_FACTS, PRIOR_REGISTRY, log_prior_block, outcome_loglik_safe, prior_facts

X = torch.tensor([0.3, 0.9, 1.7], dtype=torch.float64)


@pytest.mark.parametrize(
    "name, args, ref",
    [
        ("normal", (0.4, 0.6), stats.norm(0.4, 0.6)),
        ("lognormal", (0.4, 0.6), stats.lognorm(0.6, scale=torch.tensor(0.4).exp().item())),
        ("half_normal", (0.6,), stats.halfnorm(scale=0.6)),
        ("gamma", (2, 3), stats.gamma(2, scale=1 / 3)),
        ("inv_gamma", (2, 1.5), stats.invgamma(2, scale=1.5)),
        ("exponential", (3,), stats.expon(scale=1 / 3)),
        ("student_t", (4, 0.2, 0.7), stats.t(4, 0.2, 0.7)),
        ("weibull", (1.7, 0.8), stats.weibull_min(1.7, scale=0.8)),
        ("logistic", (0.4, 0.6), stats.logistic(0.4, 0.6)),
        ("half_t_var", (4, 0.7), stats.f(1, 4, scale=0.49)),  # (sd / 0.7)^2 is F(1, 4)
        ("normal_above_0", (0.5, 0.7), stats.truncnorm(-0.5 / 0.7, float("inf"), 0.5, 0.7)),
        ("random_walk", (0.7, 1.2), stats.multivariate_normal([0] * 3, [[1.44] * 3, [1.44, 1.93, 1.93], [1.44, 1.93, 2.42]])),
        ("ar1", (0.5, 0.8), stats.multivariate_normal([0] * 3, [[0.64 / 0.75 * 0.5 ** abs(i - j) for i in range(3)] for j in range(3)])),
    ],
)
def test_density(name, args, ref):
    args = [torch.tensor(float(v), dtype=torch.float64) for v in args]
    value = PRIOR_REGISTRY[name](X, X, torch.tensor(0.0, dtype=torch.float64), args, None)
    assert float(value) == pytest.approx(float(ref.logpdf(X.numpy()).sum()), abs=1e-6)


def test_probabilities_are_divided_by_their_sum():
    y, seen = torch.tensor([1.0, 3.0, 2.0], dtype=torch.float64), torch.ones(3, dtype=torch.bool)
    p = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    one, ten = (outcome_loglik_safe(y, k * p, seen, "categorical", "prob", {}) for k in (1.0, 10.0))
    assert torch.allclose(one, torch.log(p / 6.0)[y.long() - 1]) and torch.allclose(one, ten)


def test_an_unknown_link_stops():
    y = torch.ones(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="no link 'probbit'"):
        outcome_loglik_safe(y, y, torch.ones(1, dtype=torch.bool), "bernoulli", "probbit", {})


def _engine(prior, dist=None, args=None, hyper=()):
    """A Rasch model whose six difficulties have this prior; `dist` and `args` put a prior that has no class in its place."""
    g = pj.Model(n_units=20)
    for name, above in hyper:
        g.hyper(name, above)
    g.param("b", prior, shape=6).latent("theta")
    g.predictor(lambda p, lat: lat["theta"].unsqueeze(-1) - p["b"], y=np.zeros((20, 6)))
    spec, data = g.to_spec()
    if dist is not None:
        spec["layer2_u"][0].update(dist=dist, arg_asts=[{"kind": "var", "name": a} if isinstance(a, str) else {"kind": "const", "val": a} for a in args])
    return GLLVAMPyTorchEngine(spec, data)


def test_an_unknown_location_is_not_an_unknown_scale():
    mu, tau = ("mu", pj.Normal(0.0, 2.0)), ("tau", pj.HalfNormal(1.0))
    assert _engine(pj.StudentT(4.0, "mu", 1.0), hyper=[mu]).unknown_scale_vars == []
    assert _engine(pj.StudentT(4.0, 0.0, "tau"), hyper=[tau]).unknown_scale_vars == ["b"]
    assert _engine(pj.Normal(), "logistic", ["mu", 1.0], hyper=[mu]).unknown_scale_vars == []
    assert _engine(pj.Normal(), "logistic", [0.0, "tau"], hyper=[tau]).unknown_scale_vars == ["b"]


def test_a_prior_states_that_its_elements_are_independent():
    half = _engine(pj.HalfNormal(1.0))._prior_links()
    assert half.sum() == 6  # each element meets itself only
    for dist, args in (("normal_above_0", [0.0, 1.0]), ("half_t_var", [3.0, 1.0])):
        assert (_engine(pj.HalfNormal(1.0), dist, args)._prior_links() == half).all()
    try:
        pj.register_prior("_test_together")(lambda x, nat, log_jac, args, aux_chol: log_jac - x.sum() / args[0])
        assert _engine(pj.HalfNormal(1.0), "_test_together", [1.0])._prior_links().all()  # not stated: taken as dependent
    finally:
        PRIOR_REGISTRY.pop("_test_together", None), PRIOR_FACTS.pop("_test_together", None)


def test_an_unknown_name_says_what_to_write():
    x, seen = torch.ones(1, dtype=torch.float64), torch.ones(1, dtype=torch.bool)
    with pytest.raises(ValueError, match=r'@register_prior\("gumbel"\)'):
        log_prior_block(x, x.sum() * 0.0, "gumbel", [])
    with pytest.raises(ValueError, match=r'@register_prior\("gumbel"\)'):
        _engine(pj.Normal(), "gumbel", [0.0, 1.0])
    for nm in ("t", "lkj", "lkj_corr_cholesky"):  # not words of the language: a prior that a user registers in R under this name
        with pytest.raises(ValueError, match=rf'@register_prior\("{nm}"\)'):  # is another one
            _engine(pj.Normal(), nm, [3.0, 0.0, 1.0])
    with pytest.raises(ValueError, match=r'@register_outcome\("gumbel"\)'):
        outcome_loglik_safe(x, x, seen, "gumbel", "identity", {})


class _Density:
    def log_prob(self, x, nat, log_jac, args, aux_chol):
        return log_jac - (x / args[0]).sum()


def test_any_callable_can_be_a_prior_and_each_name_keeps_its_own_facts():
    density = _Density().log_prob  # a bound method takes no attributes
    try:
        pj.register_prior("_test_a", location=0, elementwise=True)(density)
        pj.register_prior("_test_b")(density)
        PRIOR_REGISTRY["_test_c"] = density
        assert [prior_facts(f"_test_{k}") for k in "abc"] == [(0, True), (None, False), (None, False)]
        assert _engine(pj.HalfNormal(1.0), "_test_c", [1.0])._prior_links().all()
    finally:
        for k in "abc":
            PRIOR_REGISTRY.pop(f"_test_{k}", None), PRIOR_FACTS.pop(f"_test_{k}", None)


@pytest.mark.parametrize("name", ["softplus", "mean", "exp"])
def test_a_function_of_one_argument_refuses_a_second(name):
    with pytest.raises(TypeError):
        OP_REGISTRY[name](X, 2)
