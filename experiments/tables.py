"""Numbers quoted in the report, Tables 1 and 2 and the paired comparison, from the result files.

Usage:  python -m experiments.tables

Writes ``report/generated/numbers.tex`` (one macro per number, used as ``\\res{key}``),
``report/generated/table_baselines.tex``, ``report/generated/table_paired.tex`` and
``results/paired_square.csv``.
Only the numbers that the report quotes are written, and a quoted number that cannot be
computed is an error, so the text cannot drift from the data.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

from experiments.aggregate import finals, select
from experiments.figures import NOISES, RATIOS, reference, reference_for
from experiments.stats import bootstrap_ci, paired_difference_ci

ROOT = Path(__file__).resolve().parent.parent
GENERATED = ROOT / "report" / "generated"


# ---------------------------------------------------------------------------- formatting
def decimals_for(value: float, digits: int = 2) -> int:
    """Number of decimals that shows ``digits`` significant digits of ``value``."""
    if value == 0 or not math.isfinite(value):
        return 1
    magnitude = math.floor(math.log10(abs(value)))
    if magnitude >= 0:
        return 2
    return min(digits - 1 - magnitude, 6)


def scientific(value: float) -> str:
    """Two significant digits in scientific notation, for magnitudes below 1e-4."""
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / 10**exponent
    if abs(round(mantissa, 1)) >= 10:
        mantissa, exponent = mantissa / 10, exponent + 1
    return f"{mantissa:.1f}\\times10^{{{exponent}}}"


def number(value: float, decimals: int | None = None, signed: bool = False) -> str:
    if value == 0:
        return "0"
    if abs(value) < 1e-4:
        return "$" + ("+" if signed and value > 0 else "") + scientific(value) + "$"
    decimals = decimals_for(value) if decimals is None else decimals
    if round(abs(value), decimals) == 0:
        return "0"
    text = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
    return text.replace("-", "$-$") if not signed else "$" + text + "$"


def with_interval(stats, signed: bool = False) -> tuple[str, str]:
    """Mean and its 95% interval, formatted with a common number of decimals."""
    mean, low, high = (float(v) for v in stats)
    if mean == 0 and low == 0 and high == 0:
        return "0", ""
    if abs(mean) < 1e-4:
        sign = lambda v: "+" if signed and v > 0 else ""
        bound = lambda v: "0" if v == 0 else sign(v) + scientific(v)
        return number(mean, signed=signed), f"[${bound(low)}$, ${bound(high)}$]"
    decimals = max(decimals_for(mean), decimals_for(high - low, digits=1))
    decimals = min(decimals, 6)
    sign = "+" if signed else ""
    interval = f"[${low:{sign}.{decimals}f}$, ${high:{sign}.{decimals}f}$]"
    return number(mean, decimals, signed), interval


def percent(value: float) -> str:
    if value >= 10:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.1f}"
    return number(value)


def g(value) -> str:
    return f"{value:g}"


# ---------------------------------------------------------------------------- numbers
def group(prefix: str, records: list, random_regret: float) -> dict:
    """Final diagnostics of one setting: value error, bias, centred error and regret."""
    regret = finals(records, "regret")
    stats = {"rmse": (np.sqrt(finals(records, "mse")), False),
             "bias": (finals(records, "bias"), True),
             "centred": (np.sqrt(finals(records, "adv_mse")), False),
             "regret": (regret, False)}
    out = {f"{prefix}.{name}": with_interval(bootstrap_ci(values), signed)[0]
           for name, (values, signed) in stats.items()}
    out[f"{prefix}.regretpct"] = percent(100.0 * regret.mean() / random_regret)
    return out


def dqn_records(double: bool, n_actions: int = 4, copies: int = 1, noise: float = 0.05) -> list:
    """Runs of DQN or Double DQN on the square for one action set and one noise level."""
    if (n_actions, copies) == (4, 1):
        return select("e1_noise_dqn", env__noise=noise, agent__double=double)
    return select("e3_actions_dqn", env__n_actions=n_actions, env__copies=copies,
                  env__noise=noise, agent__double=double)


def paired_settings() -> list:
    """Every setting of the square as (label, DQN records, Double DQN records)."""
    both = lambda getter: [getter(double) for double in (False, True)]
    settings = []
    for (n, c), label in (((2, 1), "2"), ((4, 1), "4"), ((8, 1), "8"), ((4, 2), "4+4")):
        settings += [(f"{label} actions, sigma={g(s)}", *both(lambda d: dqn_records(d, n, c, s)))
                     for s in NOISES if (n, c) == (4, 1) or s != 0.025]
    settings += [(f"gap ratio {g(r)}",
                  *both(lambda d: select("e2_gaps_dqn", env__gap_ratio=r, agent__double=d)))
                 for r in RATIOS if r != 0.5]
    settings += [("multimodal, sigma=0.05",
                  *both(lambda d: select("e4_multimodal_dqn", env__noise=0.05, agent__double=d)))]
    return settings


def numbers() -> dict:
    out = {}
    random = lambda kind, **setting: reference_for(kind, **setting)["regret_random"]

    # reference policies, reward scale and the conventional noise knob
    defaults = [reference_for("grid"), reference_for("grid", target="multimodal"),
                reference_for("square"), reference_for("square", target="multimodal")]
    ratios = [100 * entry["regret_myopic"] / entry["regret_random"] for entry in defaults]
    out["ref.myopic.minpct"], out["ref.myopic.maxpct"] = percent(min(ratios)), percent(max(ratios))
    car, energy = reference_for("mountain_car"), reference_for("mountain_car", target="energy")
    out["car.myopicratio"] = f"{car['regret_myopic'] / car['regret_random']:.1f}"
    # mean discounted gap met by the random policy, (1 - gamma) * regret: square over MountainCar
    out["car.gapratio"] = percent((1 - 0.95) * defaults[2]["regret_random"]
                                  / ((1 - 0.99) * car["regret_random"]))
    out["ref.car.energy.random"] = number(energy["regret_random"])
    out["ref.car.energy.myopic"] = number(energy["regret_myopic"])
    for key, entry in (("grid.p0", reference_for("grid", slip=0.0)),
                       ("grid.p0.3", reference_for("grid", slip=0.3)),
                       ("square.s0", reference_for("square", noise=0.0)),
                       ("square.s0.025", reference_for("square", noise=0.025)),
                       ("square.s0.1", reference_for("square", noise=0.1))):
        out[f"ref.{key}.rabs"] = number(entry["reward_abs_mean"])
        out[f"ref.{key}.rvar"] = number(entry["reward_var"])
    knob = reference()["conventional_knob"][-1]            # slip probability 0.3
    out["knob.unimodal.p0.3.policy"] = percent(100 * knob["policy_change"])
    out["knob.unimodal.p0.3.vshift"] = percent(100 * knob["v_change_relative"])

    # Q-learning on the grid
    for p in (0.1, 0.3):
        out |= group(f"tab.p{g(p)}.a0.1", select("e1_noise_tab", env__slip=p, agent__step_size=0.1),
                     random("grid", slip=p))
    for ratio in (0.125, 2.0):
        out |= group(f"tab.gap{g(ratio)}.p0.1", select("e2_gaps_tab", env__slip=0.1, env__gap_ratio=ratio),
                     random("grid", gap_ratio=ratio))

    out |= group("tab.multimodal", select("e4_multimodal_tab"), random("grid", target="multimodal"))

    # DQN and Double DQN on the square, on MountainCar (regret only) and in the hyperparameter sweep
    for name, double in (("dqn", False), ("ddqn", True)):
        out |= group(f"{name}.multimodal", select("e4_multimodal_dqn", env__noise=0.05, agent__double=double),
                     random("square", target="multimodal"))
        out[f"{name}.car.regretpct"] = percent(
            100 * finals(select("e4_mountaincar_dqn", env__gap_ratio=0.5, agent__double=double),
                         "regret").mean() / car["regret_random"])
        for period in (100, 500):
            out[f"{name}.tune.period{period}.regret"] = f"""{finals(select(
                "e0_tune_dqn", agent__double=double, agent__lr=2.5e-4,
                agent__target_update_every=period), "regret").mean():.4f}"""
        for s in (0.0, 0.025, 0.05, 0.1):
            out |= group(f"{name}.s{g(s)}", dqn_records(double, noise=s), random("square", noise=s))
        for ratio in (0.125, 2.0):
            out |= group(f"{name}.gap{g(ratio)}",
                         select("e2_gaps_dqn", env__gap_ratio=ratio, agent__double=double),
                         random("square", gap_ratio=ratio))
        for (n, c), label in (((2, 1), "2"), ((4, 1), "4"), ((8, 1), "8"), ((4, 2), "4x2")):
            for s in (0.05, 0.1):
                out |= group(f"{name}.A{label}.s{g(s)}", dqn_records(double, n, c, s),
                             random("square", noise=s, n_actions=n, copies=c))

    # paired comparison on every setting; sizes are in % of the regret of DQN in the same setting
    regrets = [(finals(a, "regret"), finals(b, "regret")) for _, a, b in paired_settings()]
    intervals = [(a.mean(), *paired_difference_ci(a, b)) for a, b in regrets]
    assert not any(low > 0 for _, _, low, _ in intervals), "the report says no interval favours Double DQN"
    losses = [-100.0 * mean / base for base, mean, _, high in intervals if high < 0]
    out["pairs.total"] = f"{len(intervals)}"
    out["pairs.dqnbetter"] = f"{len(losses)}"
    out["pairs.minlosspct"], out["pairs.maxlosspct"] = percent(min(losses)), percent(max(losses))
    out["pairs.maxgainpct"] = percent(max(100.0 * high / base for base, _, _, high in intervals))

    # centred error, DQN minus Double DQN paired by seed, for the two settings discussed in the text
    for key, runs in (("A4x2.s0.1", lambda double: dqn_records(double, 4, 2, 0.1)),
                      ("gap0.125", lambda double: select("e2_gaps_dqn", env__gap_ratio=0.125,
                                                         agent__double=double))):
        centred = [np.sqrt(finals(runs(double), "adv_mse")) for double in (False, True)]
        mean, low, high = (1e3 * v for v in paired_difference_ci(*centred))
        out[f"pairs.{key}.centred"] = f"${mean:.2f}\\;[{low:.2f},\\,{high:.2f}]\\times10^{{-3}}$"
    assert out["dqn.A4x2.s0.1.centred"] == out["ddqn.A4x2.s0.1.centred"], "the report gives one value for both"
    assert low > 0, "the report says that the centred error of DQN is no smaller at gap ratio 1/8"

    return out


def write_numbers() -> None:
    """Write the macros that the report uses; fail if one of them is not computed."""
    computed = numbers()
    text = "".join(path.read_text() for path in sorted((ROOT / "report" / "sections").glob("*.tex")))
    used = sorted(set(re.findall(r"\\res\{([^}]+)\}", text)))
    missing = [key for key in used if key not in computed]
    if missing:
        raise KeyError(f"numbers quoted in the report but not computed: {missing}")
    lines = ["% Generated by experiments/tables.py from the result files. Do not edit."]
    lines += [f"\\expandafter\\def\\csname res@{key}\\endcsname{{{computed[key]}}}" for key in used]
    (GENERATED / "numbers.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------- Table 1
def table_baselines() -> str:
    def cell(records: list) -> str:
        return " ".join(with_interval(bootstrap_ci(finals(records, "regret"))))

    def row(setting: str, entry: dict, single: list, double: list | None) -> str:
        myopic = entry["regret_myopic"]
        myopic = 0.0 if myopic < 1e-4 else myopic     # shown as 0 below the resolution of the table
        return (f"{setting} & {number(entry['regret_random'])} & {number(myopic)} & "
                f"{cell(single)} & {cell(double) if double else '--'} \\\\")

    rows = [
        row("Grid, unimodal, $p=0.1$", reference_for("grid"),
            select("e1_noise_tab", env__slip=0.1, agent__step_size=0.1), None),
        row("Grid, multimodal, $p=0.1$", reference_for("grid", target="multimodal"),
            select("e4_multimodal_tab"), None),
        row("Square, unimodal, $\\sigma=0.05$", reference_for("square"),
            dqn_records(False), dqn_records(True)),
        row("Square, multimodal, $\\sigma=0.05$", reference_for("square", target="multimodal"),
            select("e4_multimodal_dqn", env__noise=0.05, agent__double=False),
            select("e4_multimodal_dqn", env__noise=0.05, agent__double=True)),
    ]
    rows.append(row("MountainCar, $\\ct=1/2$", reference_for("mountain_car", gap_ratio=0.5),
                    select("e4_mountaincar_dqn", env__gap_ratio=0.5, agent__double=False),
                    select("e4_mountaincar_dqn", env__gap_ratio=0.5, agent__double=True)))
    caption = ("Regret of the reference policies and of the learned greedy policies (Q-learning with "
               "$\\alpha=0.1$ on the grid). Learned policies: mean over 20 seeds and 95\\% bootstrap "
               "interval.")
    return ("\\begin{table}[h]\n\\caption{" + caption + "}\n\\label{tab:baselines}\n\\centering\n"
            "\\small\n\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
            "Setting & Random & Myopic & Q-learning or DQN & Double DQN \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ---------------------------------------------------------------------------- Table 2
def table_paired() -> str:
    """Paired difference of regret, DQN minus Double DQN, on the 18 settings of the square."""
    def two_digits(value: float) -> str:
        if value == 0:
            return "0"
        return f"{value:.{max(0, 1 - math.floor(math.log10(abs(float(f'{value:.1e}')))))}f}"

    differences = {label: [1e3 * v for v in paired_difference_ci(finals(a, "regret"), finals(b, "regret"))]
                   for label, a, b in paired_settings()}
    shown = []

    def cell(label: str) -> str:
        if label not in differences:
            return "--"
        shown.append(label)
        mean, low, high = differences[label]
        text = f"{two_digits(mean)}\\;[{two_digits(low)},\\,{two_digits(high)}]"
        return f"$\\mathbf{{{text}}}$" if low > 0 or high < 0 else f"${text}$"

    def row(name: str, labels: list) -> str:
        return " & ".join([name] + [cell(label) for label in labels]) + " \\\\"

    rows = [row(f"{n} actions", [f"{n} actions, sigma={g(s)}" for s in NOISES]) for n in ("2", "4", "8", "4+4")]
    rows.append(row("4, multimodal", [f"multimodal, sigma={g(s)}" for s in NOISES]))
    gap_row = row("4 actions", [f"gap ratio {g(r)}" for r in RATIOS if r != 0.5])
    assert sorted(shown) == sorted(differences), "a setting is missing from the table"
    caption = (f"Regret of DQN minus regret of Double DQN, paired by seed, in units of $10^{{-3}}$ (mean over "
               "20 seeds, 95\\% bootstrap interval). Negative values favour DQN. Bold: interval without zero.")
    return ("\\begin{table}[t]\n\\caption{" + caption + "}\n\\label{tab:paired}\n\\centering\n"
            "\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
            "$\\ct=1/2$ & " + " & ".join(f"$\\sigma={g(s)}$" for s in NOISES) + " \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\midrule\n"
            "$\\sigma=0.05$ & $\\ct=1/8$ & $\\ct=1/4$ & $\\ct=1$ & $\\ct=2$ \\\\\n\\midrule\n"
            + gap_row + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ---------------------------------------------------------------------------- paired comparison
def write_paired_summary() -> None:
    """DQN against Double DQN on every setting of the square.

    One row per setting: mean final bias and regret of each algorithm over the seeds, and the
    paired difference of regret (DQN minus Double DQN) with its 95% bootstrap interval.
    Unless the label says otherwise: four actions, sigma=0.05, gap ratio 0.5, unimodal landscape.
    """
    with open(ROOT / "results" / "paired_square.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "bias_dqn", "bias_double_dqn", "regret_dqn", "regret_double_dqn",
                         "regret_difference", "difference_low", "difference_high"])
        for label, single, double in paired_settings():
            difference = paired_difference_ci(finals(single, "regret"), finals(double, "regret"))
            writer.writerow([label] + [f"{value:.6g}" for value in (
                finals(single, "bias").mean(), finals(double, "bias").mean(),
                finals(single, "regret").mean(), finals(double, "regret").mean(), *difference)])


def main() -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    write_numbers()
    (GENERATED / "table_baselines.tex").write_text(table_baselines())
    (GENERATED / "table_paired.tex").write_text(table_paired())
    write_paired_summary()


if __name__ == "__main__":
    main()
