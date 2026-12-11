"""Figures of the report.

Usage:  python -m experiments.figures [name ...]     (writes report/figures/<name>.pdf)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from experiments import style
from experiments.aggregate import finals, select
from experiments.stats import bootstrap_ci
from experiments.style import BLUE, INK, INK_SECONDARY, MUTED, ORANGE, ORDINAL, SEQUENTIAL, TEXT_WIDTH, plt
from knownq import SquareKnownQEnv, direction_vectors

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "report" / "figures"


ENV_DEFAULTS = {
    "grid": {"slip": 0.1, "target": "unimodal", "gap_ratio": 0.5, "gamma": 0.95},
    "square": {"n_actions": 4, "copies": 1, "target": "unimodal", "gap_ratio": 0.5, "noise": 0.05,
               "step_size": 0.05, "gamma": 0.95},
    "mountain_car": {"target": "rest", "gap_ratio": 0.5, "gamma": 0.99},
}


def reference() -> dict:
    return json.loads((ROOT / "results" / "reference.json").read_text())


def reference_for(kind: str, **overrides) -> dict:
    """Reference quantities of one environment setting (regret of the random and myopic policies)."""
    wanted = dict(ENV_DEFAULTS[kind], **overrides)
    for key, entry in reference()["settings"].items():
        cfg = json.loads(key)
        if cfg.pop("id") == kind and dict(ENV_DEFAULTS[kind], **cfg) == wanted:
            return entry
    raise KeyError(f"no reference entry for {kind} {overrides}")


def summary(records, metric: str, transform=None, scale: float = 1.0):
    """Mean and 95% bootstrap interval of the final value of a diagnostic."""
    values = finals(records, metric)
    if transform is not None:
        values = transform(values)
    return bootstrap_ci(scale * values)


def series(groups, metric: str, transform=None, scales=None):
    """Summaries for a list of record groups, as arrays (mean, low, high)."""
    scales = scales if scales is not None else [1.0] * len(groups)
    stats = [summary(g, metric, transform, scale) for g, scale in zip(groups, scales)]
    return tuple(np.array(column) for column in zip(*stats))


def errorbar(ax, x, stats, color, label=None, marker="o", line=True, **kwargs):
    """Points with 95% intervals, joined by a line."""
    mean, low, high = stats
    ax.errorbar(x, mean, yerr=[mean - low, high - mean], color=color, marker=marker,
                linestyle="-" if line else "none", label=label, capsize=0, elinewidth=1.0,
                **kwargs)


def save(fig, name: str, png: bool = False) -> None:
    """Write the figure as PDF for the report, and as PNG when the README shows it."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    if png:
        fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------- Figure 1
def _landscape(ax, target: str, title: str) -> None:
    env = SquareKnownQEnv(target=target)
    axis = np.linspace(0.0, 1.0, 121)
    xx, yy = np.meshgrid(axis, axis)
    values = env.v_star(np.stack([xx, yy], axis=-1))
    ax.imshow(values, origin="lower", extent=(0, 1, 0, 1), cmap=SEQUENTIAL, vmin=0.0, vmax=1.05,
              interpolation="bilinear")
    coarse = (np.arange(8) + 0.5) / 8
    gx, gy = np.meshgrid(coarse, coarse)
    points = np.stack([gx.ravel(), gy.ravel()], axis=1)
    arrows = direction_vectors(4)[env.optimal_action(points)]
    ax.quiver(points[:, 0], points[:, 1], arrows[:, 0], arrows[:, 1], color=INK, scale=17,
              width=0.008, headwidth=4.5, headlength=5, pivot="mid")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("$x_1$", labelpad=-6)
    ax.set_ylabel("$x_2$", labelpad=-4)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
    style.panel_label(ax, title)


def construction() -> None:
    """Targets, the reward under several noise levels, and the conventional noise knob."""
    style.apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 1.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [0.78, 0.78, 1.12, 1.4]})
    _landscape(axes[0], "unimodal", "(a) unimodal")
    _landscape(axes[1], "multimodal", "(b) multimodal")
    for ax in axes[:2]:
        ax.set_anchor("N")          # square maps: top edge level with the other panels

    ax = axes[2]
    line = np.stack([np.linspace(0, 1, 201), np.full(201, 0.7)], axis=1)
    levels = [0.0, 0.05, 0.1]
    # one hue from light to dark, plus a line style, so the levels also differ in grey
    for level, color, dashes in zip(levels, ORDINAL, ("-", (0, (4, 1.5)), (0, (1, 1.2)))):
        env = SquareKnownQEnv(noise=level)
        reward = env.reward_function(line)
        optimal = env.optimal_action(line)
        ax.plot(line[:, 0], reward[np.arange(len(line)), optimal], color=color, linestyle=dashes,
                label=f"$\\sigma={level:g}$")
    ax.set_xlabel("$x_1$  (at $x_2=0.7$)")
    ax.set_ylabel("reward of $\\pi^*$")
    ax.set_xticks([0, 0.5, 1])
    ax.set_ylim(-0.065, 0.135)
    ax.legend(loc="upper left", handlelength=1.9, labelspacing=0.2, borderaxespad=0.2)
    style.panel_label(ax, "(c) same $Q^*$, three rewards")

    ax = axes[3]
    rows = reference()["conventional_knob"]
    slips = [row["slip"] for row in rows]
    ax.plot(slips, [100 * row["v_change_relative"] for row in rows], color=BLUE, marker="o",
            label="$V^*$, % of mean $|V^*|$")
    ax.plot(slips, [100 * row["policy_change"] for row in rows], color=ORANGE, marker="s",
            label="$\\pi^*$, % of states")
    ax.plot(slips, [0, 0, 0, 0], color=MUTED, marker="D", markersize=3.5)
    ax.annotate("our reward: both stay at 0", xy=(0.15, 0), xytext=(0.15, -27), ha="center",
                va="center", fontsize=6.5, color=style.INK_SECONDARY)
    ax.set_xlabel("slip probability $p$")
    ax.set_ylabel("change (%)")
    ax.set_xticks(slips)
    ax.set_yticks([0, 50, 100])
    ax.set_ylim(-42, 250)
    ax.legend(loc="upper left", handlelength=1.4, labelspacing=0.25, borderaxespad=0.2,
              title="reward fixed at $p=0$", title_fontsize=6.5, alignment="left")
    style.panel_label(ax, "(d) effect of slip on the grid")
    save(fig, "construction", png=True)


# ---------------------------------------------------------------------------- Figure 2
STEP_SIZES = [0.05, 0.1, 0.2]
SLIPS = [0.0, 0.1, 0.2, 0.3]
NOISES = [0.0, 0.025, 0.05, 0.1]
RMSE = dict(metric="mse", transform=np.sqrt)


def noise() -> None:
    """Figure 2: value error, bias and regret against transition noise, at fixed Q*."""
    style.apply_style()
    fig = plt.figure(figsize=(TEXT_WIDTH, 2.4), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1)
    axes = np.array([top.subplots(1, 3), bottom.subplots(1, 3)])
    grid_random = [reference_for("grid", slip=p)["regret_random"] for p in SLIPS]
    square_random = [reference_for("square", noise=s)["regret_random"] for s in NOISES]
    panels = [("value error  $\\sqrt{L_Q}$", RMSE, None, None),
              ("bias  $B_Q$", dict(metric="bias"), None, None),
              ("regret (%)", dict(metric="regret"), grid_random, square_random)]
    for column, (ylabel, spec, grid_scale, square_scale) in enumerate(panels):
        ax = axes[0, column]
        for alpha, color in zip(STEP_SIZES, ORDINAL):
            groups = [select("e1_noise_tab", env__slip=p, agent__step_size=alpha) for p in SLIPS]
            scales = None if grid_scale is None else [100.0 / r for r in grid_scale]
            errorbar(ax, SLIPS, series(groups, scales=scales, **spec), color,
                     label=f"$\\alpha={alpha:g}$")
        ax.set_xticks(SLIPS)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("slip probability $p$")

        ax = axes[1, column]
        for double, color, name in ((False, BLUE, "DQN"), (True, ORANGE, "Double DQN")):
            groups = [select("e1_noise_dqn", env__noise=s, agent__double=double) for s in NOISES]
            scales = None if square_scale is None else [100.0 / r for r in square_scale]
            errorbar(ax, NOISES, series(groups, scales=scales, **spec), color, label=name,
                     marker="o" if not double else "s")
        ax.set_xticks(NOISES)
        ax.set_xticklabels(["0", "0.025", "0.05", "0.1"])
        ax.set_ylabel(ylabel)
        ax.set_xlabel("noise scale $\\sigma$")
    for ax in axes[:, 1]:
        ax.axhline(0.0, color=style.AXIS, linewidth=0.6, zorder=0)
    for subfigure, ax, title in ((top, axes[0, 0], "(a) grid, Q-learning"),
                                 (bottom, axes[1, 0], "(b) square")):
        handles, labels = ax.get_legend_handles_labels()
        subfigure.legend(handles, labels, loc="outside upper right", ncols=len(labels), handlelength=1.4,
                         columnspacing=1.2, borderaxespad=0.0)
        subfigure.text(0.012, 0.985, title, ha="left", va="top", fontsize=7.5, color=INK)
    save(fig, "noise")


# ---------------------------------------------------------------------------- Figure 3
RATIOS = [0.125, 0.25, 0.5, 1.0, 2.0]


def _gap_groups(kind: str, double: bool = False, slip: float = 0.1):
    """Record groups over the gap ratios (the default ratio is part of the noise experiments)."""
    groups = []
    for ratio in RATIOS:
        if kind == "grid":
            groups.append(select("e1_noise_tab", env__slip=slip, agent__step_size=0.1)
                          if ratio == 0.5 else
                          select("e2_gaps_tab", env__slip=slip, env__gap_ratio=ratio))
        else:
            groups.append(select("e1_noise_dqn", env__noise=0.05, agent__double=double)
                          if ratio == 0.5 else
                          select("e2_gaps_dqn", env__gap_ratio=ratio, agent__double=double))
    return groups


def gaps() -> None:
    """Figure 3: errors and regret against the gap scale, at fixed V* and optimal policy."""
    style.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 1.6), constrained_layout=True)
    centred = dict(metric="adv_mse", transform=np.sqrt)
    for ax, kind, title in ((axes[0], "grid", "(a) grid, Q-learning"),
                            (axes[1], "square", "(b) square, DQN")):
        groups = _gap_groups(kind)
        errorbar(ax, RATIOS, series(groups, metric="bias"), BLUE, label="bias $B_Q$")
        errorbar(ax, RATIOS, series(groups, **centred), INK_SECONDARY, marker="^",
                 label="centred error")
        ax.set_xscale("log", base=2)
        ax.set_xticks(RATIOS)
        ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2"])
        ax.set_xlabel("gap ratio $\\tilde c$")
        ax.axhline(0.0, color=style.AXIS, linewidth=0.6, zorder=0)
        style.panel_label(ax, title)
    axes[0].set_ylabel("error")
    axes[0].legend(loc="upper right", labelspacing=0.2, handlelength=1.4)

    ax = axes[2]
    for kind, double, color, marker, name in (("grid", False, INK_SECONDARY, "^", "Q-learning"),
                                              ("square", False, BLUE, "o", "DQN"),
                                              ("square", True, ORANGE, "s", "Double DQN")):
        groups = _gap_groups(kind, double)
        randoms = [reference_for(kind, gap_ratio=r)["regret_random"] for r in RATIOS]
        errorbar(ax, RATIOS, series(groups, metric="regret", scales=[100.0 / r for r in randoms]),
                 color, marker=marker, label=name)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(RATIOS)
    ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2"])
    ax.set_xlabel("gap ratio $\\tilde c$")
    ax.set_ylabel("regret (% of random)")
    ax.set_ylim(3e-4, 60)
    ax.legend(loc="lower left", labelspacing=0.15, handlelength=1.2, fontsize=6)
    style.panel_label(ax, "(c) regret")
    save(fig, "gaps")


# ---------------------------------------------------------------------------- Figure 4
NARROW_WIDTH = 0.62 * TEXT_WIDTH   # width of the two-panel figures
ACTION_SETS = [("2", dict(n_actions=2, copies=1)), ("4", dict(n_actions=4, copies=1)),
               ("8", dict(n_actions=8, copies=1)), ("4+4", dict(n_actions=4, copies=2))]


def _action_group(spec: dict, noise: float, double: bool):
    if spec == dict(n_actions=4, copies=1):
        return select("e1_noise_dqn", env__noise=noise, agent__double=double)
    return select("e3_actions_dqn", env__n_actions=spec["n_actions"], env__copies=spec["copies"],
                  env__noise=noise, agent__double=double)


def _legend(fig, entries) -> None:
    handles = [plt.Line2D([], [], color=color, marker=marker, markersize=size)
               for _, color, marker, size in entries]
    fig.legend(handles, [name for name, *_ in entries], loc="outside upper center",
               ncols=len(entries), handlelength=1.6, columnspacing=1.2)


def overestimation() -> None:
    """Figure 4: bias and regret of DQN and Double DQN against the number of actions."""
    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(NARROW_WIDTH, 1.4), constrained_layout=True)
    positions = np.arange(len(ACTION_SETS))
    noise_level = 0.1
    for ax, spec, ylabel in ((axes[0], dict(metric="bias"), "bias  $B_Q$"),
                             (axes[1], dict(metric="regret"), "regret (%)")):
        for is_double, color, marker, shift in ((False, BLUE, "o", -0.1), (True, ORANGE, "s", 0.1)):
            groups = [_action_group(s, noise_level, is_double) for _, s in ACTION_SETS]
            scales = None
            if spec["metric"] == "regret":
                scales = [100.0 / reference_for("square", noise=noise_level, **s)["regret_random"]
                          for _, s in ACTION_SETS]
            errorbar(ax, positions + shift, series(groups, scales=scales, **spec), color,
                     marker=marker, line=False)
        ax.set_xticks(positions)
        ax.set_xticklabels([name for name, _ in ACTION_SETS])
        ax.set_xlim(-0.5, len(ACTION_SETS) - 0.5)
        ax.set_xlabel("number of actions")
        ax.set_ylabel(ylabel)
    axes[0].axhline(0.0, color=style.AXIS, linewidth=0.6, zorder=0)
    _legend(fig, [("DQN", BLUE, "o", style.MARKER_SIZE), ("Double DQN", ORANGE, "s", style.MARKER_SIZE)])
    save(fig, "overestimation")


FIGURE_FUNCTIONS = {"construction": construction, "noise": noise, "gaps": gaps,
                    "overestimation": overestimation}


def main() -> None:
    names = sys.argv[1:] or list(FIGURE_FUNCTIONS)
    for name in names:
        FIGURE_FUNCTIONS[name]()
        print(f"wrote report/figures/{name}.pdf")


if __name__ == "__main__":
    main()
