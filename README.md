# pyjaba

High-precision 3-layer Bayesian and latent-variable statistical inference on **PyTorch (float64) + SciPy**.

`pyjaba` brings the deterministic and semi-deterministic 3-layer GLLVAM inference engine of the R `jaba` ecosystem to standalone Python. A model is declared with `pj.Model`, from priors, PyTorch functions and `torch.nn.Module` networks.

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

## Quickstart 1: A 2PL Model

`y` is a matrix `[N, J]` of 0 and 1, with `NaN` for a missing response:

```python
import pyjaba as pj

m = pj.Model(n_units=N, name="2pl")
m.param("a", pj.LogNormal(0.0, 0.5), shape=J)
m.param("b", pj.Normal(0.0, 1.5), shape=J)
m.latent("theta", pj.Normal(0.0, 1.0))

@m.predictor(family="bernoulli_logit", y=y)
def eta(params, latent):
    return params["a"] * (latent["theta"].unsqueeze(-1) - params["b"])  # [N, nodes, J]

print(m)                  # ASCII layer table
m.check()                 # Dry-run compilation + PyTorch autograd gradient check
m.plot("model_dag.svg")   # Zero-dependency pure-Python SVG DAG

res = m.fit(method="cvb", n_points=11, draws=1000, seed=1)
print(res.summary())
```

`predictor()` knows the families `bernoulli_logit` and `normal`. For any other outcome (counts, ordered categories, response times), return the log density with `@m.log_likelihood`. Hyperparameters are declared with `m.hyper()` and named in a prior: `pj.Normal(0.0, "sigma_u")`. Latent classes are declared with `m.discrete_latent()`.

In R, write the model in the language of [`jaba.graph`](https://github.com/jiewenTsai/jaba.graph) and fit it with [`jaba.torch`](https://github.com/jiewenTsai/jaba.torch), which runs the same engine.

## Quickstart 2: Networks from `torch.nn`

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
res = m.fit(method="cvb", n_points=9, draws=500, seed=1)
print(res.summary())
```

`Model` only declares: it adds the network weights and your function to a graph, and the engine fits it. For Bernoulli or normal data, return the linear predictor with `@m.predictor(family="bernoulli_logit", y=y_mat)` instead of the log-likelihood. The engine can then use the Gauss-Newton curvature, which stays positive definite where the Hessian of a network may not, and `NaN` in `y` is treated as missing.

`iwvi(K=1, rule="gh")` and `iwvi(amortized=True)` need a predictor that the engine can read and prove linear in the latent variables. A Python function cannot be read, so these two stop with an error for a `Model`; use `cvb`, or `iwvi` with `K=16`.

## Compiled Graphs

`pj.SpecGraph(spec, data)` takes a graph as `jaba.graph::graph_gllvam_spec()` writes it, and has the same methods as a `Model`:

```python
spec = json.load(open("spec.json"))
g = pj.SpecGraph(spec, pj.load_data_bin("data.bin", spec["data_manifest"]))
res = g.fit(method="iwvi", K=1, rule="gh")
```

## Visualization & Debugging

`Model` and `SpecGraph` provide zero-dependency inspection tools:

- `m.check()`: dry-run compilation + single float64 PyTorch forward & backward autograd pass checking finite log-posterior, finite gradients, shapes, and sparse Hessian color counts.
- `print(m)` / `m.summary()`: clean ASCII table of nodes, layers, distributions, shapes, and parents.
- `m.to_svg()` / `m.plot(path)`: pure-Python layered DAG SVG renderer (renders inline automatically in Jupyter via `_repr_svg_()` without requiring Graphviz).
- `m.mermaid()` and `m.dot()`: Mermaid `flowchart TD` and Graphviz DOT exports.

## Examples

Run any of the cross-domain examples from the repository root:

```bash
python examples/01_irt_2pl.py              # 2PL IRT with missing responses (cvb, iwvi, SVG drawing)
python examples/02_glmm_poisson.py         # Poisson GLMM with random intercepts (cvb)
python examples/03_pspline_gam.py          # Penalized B-spline GAM (Layer 3 smoothness)
python examples/04_neural_irt.py           # Neural-link IRT with torch.nn.Sequential via functional_call
python examples/05_monotonic_neural_irt.py # Monotone neural IRT with GGN-Laplace vs HMC
python examples/06_neural_qmatrix_cdm.py   # Neural Q-matrix CDM with discrete 2^K Layer 1 & Louis-GGN
python examples/07_mirt.py                 # IRT with four latent traits (iwvi)
```

## The `jaba` Big 5 Ecosystem & Extensibility

`pyjaba` is the standalone Python core and single source of truth for the persistent Python PyTorch worker bundled inside [`jaba.torch`](https://github.com/jiewenTsai/jaba.torch) (synced via `scripts/sync_pyjaba.sh`). See [EXTENDING.md](EXTENDING.md) for copy-pasteable recipes covering all 5 extension registries (`@register_solver`, `@register_prior`, `@register_outcome`, `@register_bijector`, `@register_op`).

| Package | Language | Role |
|---|---|---|
| **[jaba.graph](https://github.com/jiewenTsai/jaba.graph)** | R | The model language, `jaba_graph()`, 5-slot GLLVAM view/spec exporter, and post-processing generics. |
| **[pyjaba](https://github.com/jiewenTsai/pyjaba)** | Python | **This package.** Standalone float64 PyTorch + SciPy 3-layer GLLVAM & MADL inference engine (`cvb`, `iwvi`), models declared with `pj.Model` and `torch.nn.Module`, and 5 extension registries. |
| **[jaba.torch](https://github.com/jiewenTsai/jaba.torch)** | R | Thin R bridge (`cmdstanr`-style) running a fork-safe persistent Python worker synced from `pyjaba` (`cvb()`, `iwvi()`). |
| **[jaba.nuts](https://github.com/jiewenTsai/jaba.nuts)** | R | Lightweight direct `jaba_graph()` → `RTMB` → `tmbstan` HMC/NUTS backend (`laplace = FALSE/TRUE`) covering both GLLVAM and general models. |
| **[jaba](https://github.com/jiewenTsai/jaba)** | R / Rcpp | Self-contained C++ `gibbs()` (universal MCMC fallback) and `ecm()` (MAP/ML/CML) engine plus psychometric scoring, SE, and diagnostic tools. |

## License

Copyright (C) 2026 Jie-Wen Tsai. Released under the GNU General Public License, version 3 or later (`GPL-3.0-or-later`). See [LICENSE](LICENSE).
