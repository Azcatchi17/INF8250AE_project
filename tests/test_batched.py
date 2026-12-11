"""The batched trainer reproduces the single-seed trainer."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.batched import run_square_batch  # noqa: E402
from experiments.run import run_one  # noqa: E402


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("env", [
    {"id": "square", "noise": 0.05},
    {"id": "square", "noise": 0.0, "n_actions": 8, "target": "multimodal"},
    {"id": "square", "noise": 0.1, "n_actions": 4, "copies": 2},
])
def test_batched_training_matches_single_seed_training(double, env):
    cfg = {
        "env": env,
        "agent": {"kind": "dqn", "double": double, "hidden": [32, 32], "lr": 1e-3,
                  "batch_size": 16, "buffer_size": 300, "learning_starts": 40,
                  "target_update_every": 50, "eps_decay_steps": 200},
        "train": {"steps": 450, "eval_every": 150},
    }
    seeds = [3, 11]
    batched = run_square_batch(cfg, seeds)
    for record, seed in zip(batched, seeds):
        single = run_one(dict(cfg, seed=seed))
        assert record["steps"] == single["steps"]
        assert set(record["metrics"]) == set(single["metrics"])
        for name, values in single["metrics"].items():
            assert np.allclose(record["metrics"][name], values, rtol=2e-3, atol=2e-5), name
