"""Compiled graphs for the tests of the engine's expression path.

Each file in `graphs/` holds `model` (the text, for the reader), `spec` (the compiled graph, in the format of
`jaba.graph::graph_gllvam_spec()`) and `data` (dtype, shape and values in C order).
"""

import json
from pathlib import Path

import numpy as np

import pyjaba as pj


def load_graph(name: str, **data) -> pj.SpecGraph:
    """The graph `graphs/<name>.json`; keyword arguments replace data columns."""
    stored = json.loads((Path(__file__).parent / "graphs" / f"{name}.json").read_text())
    columns = {k: np.array(c["values"], dtype=c["dtype"]).reshape(c["shape"]) for k, c in stored["data"].items()}
    return pj.SpecGraph(stored["spec"], {**columns, **data})


def differences(f, x, step=1e-4):
    """The Jacobian of f at x by central differences: a reference for derivatives, never used by the package."""
    return np.array([(np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * step) for e in step * np.eye(len(x))]).T
