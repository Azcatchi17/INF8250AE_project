"""Run every (setting, seed) pair of an experiment file, in parallel and resumably.

Usage:  python -m experiments.sweep configs/e1_noise_dqn.yaml [--workers 9]

An experiment file has the form

    name: e1_noise_dqn
    base:                      # configuration shared by all settings
      env: {...}
      agent: {...}
      train: {...}
    axes:                      # settings = Cartesian product of the axes
      - [{env.noise: 0.0}, {env.noise: 0.05}]
      - [{agent.double: false}, {agent.double: true}]
    seeds: {first: 0, count: 20}

Each run is written to ``results/<name>/<setting>/seed_<k>.json``.  Runs whose
file already exists are skipped, so an interrupted sweep can be restarted.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def set_path(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for key in keys[:-1]:
        cfg = cfg.setdefault(key, {})
    cfg[keys[-1]] = value


def setting_tag(overrides: dict) -> str:
    if not overrides:
        return "default"
    parts = []
    for dotted, value in overrides.items():
        text = str(value).lower() if isinstance(value, bool) else str(value)
        parts.append(f"{dotted.split('.')[-1]}={text}")
    return "__".join(parts)


def expand(experiment: dict) -> list[tuple[str, dict, dict]]:
    """List the settings of an experiment as (tag, overrides, configuration)."""
    settings = []
    for combination in itertools.product(*experiment.get("axes", [[{}]])):
        overrides = {}
        for part in combination:
            overrides.update(part)
        cfg = copy.deepcopy(experiment["base"])
        for dotted, value in overrides.items():
            set_path(cfg, dotted, value)
        settings.append((setting_tag(overrides), overrides, cfg))
    return settings


def seeds_of(experiment: dict) -> list[int]:
    spec = experiment["seeds"]
    return list(range(spec["first"], spec["first"] + spec["count"]))


def output_path(name: str, tag: str, seed: int) -> Path:
    return RESULTS / name / tag / f"seed_{seed}.json"


def _write(name: str, tag: str, overrides: dict, result: dict) -> None:
    result["experiment"], result["setting"], result["overrides"] = name, tag, overrides
    path = output_path(name, tag, result["config"]["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result))
    temporary.replace(path)


def _worker(job) -> int:
    """Run one job: a single seed, or all the missing seeds of a setting of the square."""
    name, tag, overrides, cfg, seeds = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if is_batched(cfg):
        from experiments.batched import run_square_batch

        results = run_square_batch(cfg, seeds)
    else:
        from experiments.run import run_one

        results = [run_one(dict(cfg, seed=seed)) for seed in seeds]
    for result in results:
        _write(name, tag, overrides, result)
    return len(results)


def is_batched(cfg: dict) -> bool:
    """DQN on the square trains all the seeds of a setting in one process."""
    return cfg["env"]["id"] == "square" and cfg["agent"]["kind"] == "dqn"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    experiment = yaml.safe_load(args.config.read_text())
    name = experiment["name"]
    jobs, total = [], 0
    for tag, overrides, cfg in expand(experiment):
        seeds = seeds_of(experiment)
        total += len(seeds)
        missing = [seed for seed in seeds if not output_path(name, tag, seed).exists()]
        if missing and is_batched(cfg):
            jobs.append((name, tag, overrides, cfg, missing))
        else:
            jobs.extend((name, tag, overrides, cfg, [seed]) for seed in missing)
    todo = sum(len(job[4]) for job in jobs)
    print(f"[{name}] {todo} runs to do ({total - todo} already done), {args.workers} workers",
          flush=True)
    start, done = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(_worker, job) for job in jobs]):
            previous, done = done, done + future.result()
            if done // 20 > previous // 20 or done == todo:
                print(f"[{name}] {done}/{todo} runs, {time.perf_counter() - start:.0f} s elapsed",
                      flush=True)


if __name__ == "__main__":
    main()
