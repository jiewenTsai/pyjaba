"""
pyjaba: High-precision classical statistical inference on PyTorch + SciPy.

Implements deterministic and semi-deterministic 3-layer inference (AGHQ + sparse
colored Laplace + Vehtari PSIS) alongside GVA and IWVI variational solvers in
float64 PyTorch, sharing the exact model syntax of the R `jaba` ecosystem while
also supporting native PyTorch callables and `torch.nn.Module` components.

PEP 562 lazy imports ensure `python -m pyjaba.worker` isolates OS fd-1 and sets
Linux PR_SET_PDEATHSIG *before* torch/numpy/scipy are loaded.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.2.0"
SCHEMA_VERSION = "1.0"

_LAZY_EXPORTS = {
    # High-level DSL & Graph entry points (pystan / pyjags style, identical to jaba.graph)
    "graph": (".dsl", "graph"),
    "compile_model": (".dsl", "compile_model"),
    "check": (".dsl", "check"),
    "fit": (".dsl", "fit"),
    "jaba_data": (".dsl", "jaba_data"),
    "align_loadings": (".dsl", "align_loadings"),
    "align_classes": (".dsl", "align_classes"),
    "JabaGraph": (".dsl", "JabaGraph"),
    "JabaDSLError": (".dsl", "JabaDSLError"),
    # Native Pythonic / PyTorch nn.Module API
    "Model": (".model", "Model"),
    "Normal": (".model", "Normal"),
    "LogNormal": (".model", "LogNormal"),
    "HalfNormal": (".model", "HalfNormal"),
    "HalfT": (".model", "HalfT"),
    "StudentT": (".model", "StudentT"),
    "Gamma": (".model", "Gamma"),
    "Exponential": (".model", "Exponential"),
    "Beta": (".model", "Beta"),
    "Uniform": (".model", "Uniform"),
    "Dirichlet": (".model", "Dirichlet"),
    "LKJCorr": (".model", "LKJCorr"),
    "InvWishart": (".model", "InvWishart"),
    "ggn_bernoulli_logit": (".model", "ggn_bernoulli_logit"),
    "ggn_marginal_score": (".model", "ggn_marginal_score"),
    "linearized_probit_prob": (".model", "linearized_probit_prob"),
    # Core engine & spec adapter
    "FitResult": (".engine", "FitResult"),
    "GLLVAMPyTorchEngine": (".engine", "GLLVAMPyTorchEngine"),
    "load_data_bin": (".engine", "load_data_bin"),
    "validate_spec": (".engine", "validate_spec"),
    # 5 Extension Registries (for adding solvers, priors, outcomes, bijectors, ops)
    "SOLVER_REGISTRY": (".engine", "SOLVER_REGISTRY"),
    "register_solver": (".engine", "register_solver"),
    "PRIOR_REGISTRY": (".ops", "PRIOR_REGISTRY"),
    "register_prior": (".ops", "register_prior"),
    "OUTCOME_REGISTRY": (".ops", "OUTCOME_REGISTRY"),
    "register_outcome": (".ops", "register_outcome"),
    "BIJECTOR_REGISTRY": (".ops", "BIJECTOR_REGISTRY"),
    "register_bijector": (".ops", "register_bijector"),
    "OP_REGISTRY": (".ast_eval", "OP_REGISTRY"),
    "register_op": (".ast_eval", "register_op"),
    "compile_ast_fn": (".ast_eval", "compile_ast_fn"),
    "louis_auto_gamma": (".sparse_hess", "louis_auto_gamma"),
    # Plugin SDK (Tier 1 & Tier 2 custom PyTorch solvers)
    "solver": (".plugin", "solver"),
    "variational_objective": (".plugin", "variational_objective"),
    "VariationalProblem": (".plugin", "VariationalProblem"),
    "VariationalContext": (".plugin", "VariationalContext"),
    # Public math & log-likelihood helpers
    "bernoulli_logit_loglik": (".ops", "bernoulli_logit_loglik"),
    "normal_loglik": (".ops", "normal_loglik"),
    "poisson_log_loglik": (".ops", "poisson_log_loglik"),
    "neg_binomial_log_loglik": (".ops", "neg_binomial_log_loglik"),
    "ordered_logistic_loglik": (".ops", "ordered_logistic_loglik"),
    "partial_credit_loglik": (".ops", "partial_credit_loglik"),
    "psis_smooth_log_weights": (".ops", "psis_smooth_log_weights"),
    "gh_rule_standard_normal": (".ops", "gh_rule_standard_normal"),
    "gh_grid_nd": (".ops", "gh_grid_nd"),
    "torch_compile_available": (".ops", "torch_compile_available"),
    "maybe_compile": (".ops", "maybe_compile"),
}

__all__ = ["__version__", "SCHEMA_VERSION", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
