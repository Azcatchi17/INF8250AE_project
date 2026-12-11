"""Print the hyperparameter sweep: final regret of every configuration on the tuning seeds.

Usage:  python -m experiments.tuning

The table gives the sum, over DQN and Double DQN, of the mean final regret. The configuration of
the report (2.5e-4, 100) has the lowest final regret for DQN; a period of 500 gives a lower sum,
because it did better for Double DQN.
"""

from __future__ import annotations

from experiments.aggregate import finals, load_experiment


def main() -> None:
    totals = {}
    for record in load_experiment("e0_tune_dqn"):
        agent = record["config"]["agent"]
        key = (agent["lr"], agent["target_update_every"])
        totals.setdefault(key, []).append(record)
    print("learning rate  target period  summed mean final regret")
    for (lr, period), records in sorted(totals.items()):
        by_algorithm = [[r for r in records if r["config"]["agent"]["double"] == double]
                        for double in (False, True)]
        total = sum(finals(group, "regret").mean() for group in by_algorithm)
        print(f"{lr:<13g}  {period:<13d}  {total:.4f}")


if __name__ == "__main__":
    main()
