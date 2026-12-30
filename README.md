# pyjaba

High-precision 3-layer Bayesian and latent-variable statistical inference on **PyTorch (float64) + SciPy**.

`pyjaba` brings the deterministic and semi-deterministic 3-layer GLLVAM inference engine of the R `jaba` ecosystem to standalone Python — positioned alongside `pyjags` and `pystan`, while also offering a native Pythonic MADL API that composes directly with `torch.distributions` and `torch.nn.Module`.

## 3-Layer MADL Architecture

`pyjaba` partitions hierarchical and latent-variable models into three layers so every layer uses the sharpest integration rule for its geometry:

1. **Layer 1 (Unit-level latents $\theta_i, c_i$):** Marginalized per unit via Adaptive Gauss-Hermite Quadrature (**AGHQ**) for continuous latents ($d_\theta \le 3$) or exact discrete enumeration for latent classes/attributes in `cvb`, with unified **Importance-Weighted Variational Inference (`iwvi`, Domke & Sheldon 2018)** supporting `rule="mc"` for high dimensions ($d_\theta > 3$, `K=1` recovers MC-GVA) and `rule="gh"` for deterministic Gauss-Hermite VI ($d_\theta \le 3$, L-BFGS-B).
2. **Layer 2 (High-dimensional parameters & neural modules $u$):** Mode found via float64 PyTorch autograd + SciPy L-BFGS-B, moved to the variational mean (expected gradient zero, Khan & Rue 2023), with the exact Hessian from **Louis' identity** (one derivative per group of parameters that no response shares) or another curvature (`hessian`, `ggn`, chunked/sparse `louis_ggn`, or CRN `fisher_mc`) and single-pass **Reverse Cuthill-McKee (RCM) Cholesky** Laplace approximation plus response curves with intervals (`predict_curve()`, recommended for neural predictors).
3. **Layer 3 (Low-dimensional hyperparameters $h$):** Marginalized via product **AGHQ** ($\dim(h) \le 3$) or importance sampling from a split Student-$t$ proposal at mirrored Sobol points, with **Vehtari et al. (2024) PSIS** and Pareto-$\hat{k}$ diagnostics ($\dim(h) > 3$).

## Installation

```bash
# With pip
pip install git+https://github.com/jiewenTsai/pyjaba.git

# Or with uv
uv pip install git+https://github.com/jiewenTsai/pyjaba.git

# Local editable install for development
pip install -e .
```

Requirements: Python >= 3.10, `torch >= 2.1`, `numpy >= 1.24`, `scipy >= 1.11`.

## Quickstart 1: `jaba.graph`-Compatible String DSL

Write clean psychometric models using the exact `jaba.graph` pipe syntax (`|> latent()`, `|> manifest()`, `|> ordered()`, `|> fix()`), or declare integrated latents via `.integrate_out(...)`:

```python
import numpy as np
import pyjaba as pj

model_code = """
a     ~ lognormal(0, 0.5, dim = J)
b     ~ normal(0, 1.5, dim = J)
theta ~ normal(0, 1, dim = N) |> latent()
eta   <- a[item] * (theta[person] - b[item])
y     ~ bernoulli(logit = eta) |> manifest()
"""

g = pj.graph(model_code, data)
print(g)                  # Clean ASCII layer table
g.check()                 # Dry-run compilation + PyTorch autograd gradient check
g.plot("model_dag.svg")   # Zero-dependency pure-Python SVG DAG
print(g.mermaid())        # Mermaid flowchart TD diagram

res = g.fit(method="cvb", n_gh=11, S_draws=1000, curvature="auto", seed=1)
print(res.summary())
```

Both `|> manifest()` and legacy `observed = TRUE`, as well as inline wrappers (`quadrature(...)`, `enumerate(...)`, `laplace(...)`, `ordered(..., axis=...)`, `fix(..., values)`), are supported for 100% compatibility with existing `jaba.graph` scripts.

## Quickstart 2: Native Pythonic + `torch.nn.Module` API

Combine classical statistical priors with arbitrary PyTorch neural modules evaluated functionally via `torch.func.functional_call`:

```python
import torch
import pyjaba as pj

net = torch.nn.Sequential(
    torch.nn.Linear(1, 6),
    torch.nn.Tanh(),
    torch.nn.Linear(6, J),
)

m = pj.Model(n_units=N, name="neural_irt")
m.param("b", pj.Normal(0.0, 1.5), shape=(J,))
m.latent("theta", pj.Normal(0.0, 1.0))
m.add_module("net", net, prior_sd=1.0)

@m.log_likelihood
def log_lik(params, latent, modules):
    # latent["theta"] has shape [N, Q]
    eta = modules["net"](latent["theta"].unsqueeze(-1)) - params["b"]  # [N, Q, J]
    return pj.bernoulli_logit_loglik(y_mat.unsqueeze(1), eta).sum(dim=-1)

m.check()
res = m.fit(method="cvb", n_gh=9, S_draws=500, seed=1)
print(res.summary())
```

`Model` only declares: it adds the network weights and your function to the same graph the DSL builds, and the same engine fits it. For Bernoulli or normal data, return the linear predictor with `@m.predictor(family="bernoulli_logit", y=y_mat)` instead of the log-likelihood. The engine can then use the Gauss-Newton curvature, which stays positive definite where the Hessian of a network may not, and `NaN` in `y` is treated as missing.

## Visualization & Debugging

Both `JabaGraph` and `Model` provide zero-dependency inspection tools:

- `g.check()` / `pj.check(g)`: dry-run compilation + single float64 PyTorch forward & backward autograd pass checking finite log-posterior, finite gradients, shapes, and sparse Hessian color counts.
- `print(g)` / `g.summary()`: clean ASCII table of nodes, layers, distributions, shapes, and parents.
- `g.to_svg()` / `g.plot(path)`: pure-Python layered DAG SVG renderer (renders inline automatically in Jupyter via `_repr_svg_()` without requiring Graphviz).
- `g.mermaid()` and `g.dot()`: Mermaid `flowchart TD` and Graphviz DOT exports.
- `JabaDSLError`: reports exact `(line, col)` with a caret pointer (`^`) and spelling suggestions via `difflib`.

## Examples

Run any of the cross-domain examples from the repository root:

```bash
python examples/01_irt_2pl.py              # 2PL IRT via jaba.graph string DSL (cvb + SVG export)
python examples/02_glmm_poisson.py         # Poisson GLMM with random intercepts (cvb)
python examples/03_pspline_gam.py          # Penalized B-spline GAM via pj.Model (Layer 3 smoothness)
python examples/04_neural_irt.py           # Neural-link IRT with torch.nn.Sequential via functional_call
python examples/05_monotonic_neural_irt.py # Monotone neural IRT with GGN-Laplace vs HMC
python examples/06_neural_qmatrix_cdm.py   # Neural Q-matrix CDM with discrete 2^K Layer 1 & Louis-GGN
```

## The `jaba` Big 5 Ecosystem & Extensibility

`pyjaba` is the standalone Python core and single source of truth for the persistent Python PyTorch worker bundled inside [`jaba.torch`](https://github.com/jiewenTsai/jaba.torch) (synced via `scripts/sync_pyjaba.sh`). See [EXTENDING.md](EXTENDING.md) for copy-pasteable recipes covering all 5 extension registries (`@register_solver`, `@register_prior`, `@register_outcome`, `@register_bijector`, `@register_op`).

| Package | Language | Role |
|---|---|---|
| **[jaba.graph](https://github.com/jiewenTsai/jaba.graph)** | R | Shared model DSL, `jaba_graph()`, 5-slot GLLVAM view/spec exporter, and post-processing generics. |
| **[pyjaba](https://github.com/jiewenTsai/pyjaba)** | Python | **This package.** Standalone float64 PyTorch + SciPy 3-layer GLLVAM & MADL inference engine (`cvb`, `iwvi`), `jaba.graph`-compatible DSL, native `torch.nn.Module` API, and 5 extension registries. |
| **[jaba.torch](https://github.com/jiewenTsai/jaba.torch)** | R | Thin R bridge (`cmdstanr`-style) running a fork-safe persistent Python worker synced from `pyjaba` (`cvb()`, `iwvi()`). |
| **[jaba.nuts](https://github.com/jiewenTsai/jaba.nuts)** | R | Lightweight direct `jaba_graph()` → `RTMB` → `tmbstan` HMC/NUTS backend (`laplace = FALSE/TRUE`) covering both GLLVAM and general models. |
| **[jaba](https://github.com/jiewenTsai/jaba)** | R / Rcpp | Self-contained C++ `gibbs()` (universal MCMC fallback) and `ecm()` (MAP/ML/CML) engine plus psychometric scoring, SE, and diagnostic tools. |

## License

Copyright (C) 2026 Jie-Wen Tsai. Released under the GNU General Public License, version 3 or later (`GPL-3.0-or-later`). See [LICENSE](LICENSE).
