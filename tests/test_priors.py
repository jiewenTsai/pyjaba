"""Every prior density against SciPy."""

import pytest
import torch
from scipy import stats

from pyjaba.ops import PRIOR_REGISTRY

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
    from pyjaba.ops import outcome_loglik_safe

    y, seen = torch.tensor([1.0, 3.0, 2.0], dtype=torch.float64), torch.ones(3, dtype=torch.bool)
    p = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    one, ten = (outcome_loglik_safe(y, k * p, seen, "categorical", "prob", {}) for k in (1.0, 10.0))
    assert torch.allclose(one, torch.log(p / 6.0)[y.long() - 1]) and torch.allclose(one, ten)


def test_an_unknown_link_stops():
    from pyjaba.ops import outcome_loglik_safe

    y = torch.ones(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="no link 'probbit'"):
        outcome_loglik_safe(y, y, torch.ones(1, dtype=torch.bool), "bernoulli", "probbit", {})
