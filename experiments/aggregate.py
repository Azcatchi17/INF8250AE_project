"""Load the records written by ``experiments.sweep``."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FINAL_FRACTION = 1.0 / 3.0   # "final" value = mean over the evaluations of the last third of training


@lru_cache(maxsize=None)
def load_experiment(name: str) -> tuple:
    """All records of an experiment, sorted by setting and seed."""
    records = [json.loads(path.read_text()) for path in sorted((RESULTS / name).glob("*/seed_*.json"))]
    if not records:
        raise FileNotFoundError(f"no results for experiment {name!r}")
    return tuple(sorted(records, key=lambda r: (r["setting"], r["config"]["seed"])))


def matches(record: dict, where: dict) -> bool:
    """True if the record's configuration agrees with ``where`` (dotted keys)."""
    for dotted, wanted in where.items():
        value = record["config"]
        for key in dotted.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if value != wanted:
            return False
    return True


def select(name: str, **where) -> list:
    """Records of ``name`` whose configuration matches, sorted by seed.

    Keyword names use ``__`` in place of the dot, e.g. ``env__noise=0.05``.
    """
    where = {key.replace("__", "."): value for key, value in where.items()}
    return [r for r in load_experiment(name) if matches(r, where)]


def final_value(record: dict, metric: str, fraction: float = FINAL_FRACTION) -> float:
    """Mean of a diagnostic over the evaluations of the last ``fraction`` of training."""
    steps = np.asarray(record["steps"])
    series = np.asarray(record["metrics"][metric])
    return float(series[steps > (1.0 - fraction) * steps[-1]].mean())


def finals(records: list, metric: str) -> np.ndarray:
    """Final value of a diagnostic for each record (one entry per seed)."""
    return np.array([final_value(r, metric) for r in records])
