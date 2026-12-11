"""Exploratory plots only; nothing here exports into the manuscript directory."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np


NOTICE = "Exploratory • AI-assisted • Not approved for submission"


def _vector_label(vector):
    """Display only: three significant digits, with ≈ supplied by the caller."""
    return "[" + ", ".join(f"{float(value):.3g}" for value in vector) + "]"


def _save(fig, path, note=None):
    fig.text(0.5, 0.015, NOTICE, ha="center", fontsize=8, color="#42535d")
    if note:
        fig.text(0.02, 0.055, note, fontsize=7, color="0.35", va="bottom")
    # Reserve physical space for every footer line; a long legend must not
    # push tick labels into the notes. Tight bounding boxes also preserve
    # external legends when exporting an unfamiliar, larger configuration.
    footer_margin = 0.055 + (note.count("\n") + 1) * 9 / (72 * fig.get_figheight()) + 0.025 if note else 0.045
    fig.tight_layout(rect=(0, footer_margin, 1, 1))
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.15,
                metadata={"Software": "network_models exploratory workflow"})
    plt.close(fig)
    return path


def _save_magnitude_plot(rows, path, note=None):
    """Render the convergence scatterplot in the same style as Figure 4."""
    magnitudes = [row["eigenvalue_magnitude"] for row in rows]
    times = [row["convergence_time"] for row in rows]
    # Use Figure 4's bounds for the paper runs and expand for custom cases.
    x_min = min(0.146, min(magnitudes, default=1.0) - 0.05)
    y_max = max(385, max(times, default=0) * 1.1)
    x_ticks = [tick for tick in (0, 0.2, 0.4, 0.6, 0.8, 1) if tick >= x_min]

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12}):
        fig = plt.figure(figsize=(8, 4.4), dpi=180, facecolor="white")
        ax = fig.add_axes([0.1335, 0.18, 0.8215, 0.75])
        ax.set(
            xlabel="Eigenvalue magnitude |λ|",
            ylabel="Convergence time (steps)",
            xlim=(x_min, 1.027),
            ylim=(-y_max / 38.5, y_max),
            xticks=x_ticks,
        )
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        if y_max == 385:
            ax.set_yticks(range(0, 351, 50))
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax.xaxis.label.set_fontsize(13.5)
        ax.yaxis.label.set_fontsize(13.5)
        ax.set_axisbelow(True)
        ax.grid(color="#dce4eb", linewidth=0.8)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#7d8d98")
            ax.spines[side].set_linewidth(1.05)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(pad=5, length=4.5, width=1, color="#7d8d98")
        ax.scatter(magnitudes, times, s=68, color="#205779", linewidths=0)
        for magnitude, steps in zip(magnitudes, times):
            ax.annotate(
                str(steps), (magnitude, steps), xytext=(0, 9), textcoords="offset points",
                ha="center", va="bottom", color="#1a3040", fontsize=12,
            )
        if note:
            ax.set_title(note, loc="left", fontsize=8, color="0.35")
        fig.savefig(path, dpi=180, metadata={"Software": "network_models exploratory workflow"})
        plt.close(fig)
    return path


def render_figures(rows, traces, output_dir, selected_trace_ids=None):
    """Render consistent metrics with an explicitly labeled logarithmic floor.

    Summary tables retain zero values and convergence at t=0. Starts already
    below threshold at t=0 are listed in the legend without plotting their
    floating-point residuals. Other values below one tenth of the smallest
    selected epsilon are displayed at the floor with downward triangles.
    Raw distances are never modified by this plotting convention.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    valid = [r for r in rows if r["status"] == "converged"]
    limited_count = sum(r["status"] == "iteration_limit" for r in rows)
    nonergodic_count = sum(r["status"] == "diagnostic_nonergodic" for r in rows)
    omitted_note = (f"Summary plots omit {limited_count} iteration-limit and {nonergodic_count} nonergodic rows; see summary.csv."
                    if limited_count or nonergodic_count else None)

    ordered = sorted(valid, key=lambda r: r["parameters"]["c"])
    paths.append(_save_magnitude_plot(ordered, output_dir / "magnitude_vs_convergence.png", omitted_note))

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    selected = set(selected_trace_ids or traces)
    thresholds = {trace["epsilon"] for trace_id, trace in traces.items() if trace_id in selected}
    display_floor = min(thresholds) / 10 if thresholds else None
    if display_floor == 0:
        # Only relevant for subnormal custom epsilons whose division underflows.
        display_floor = min(thresholds)
    for trace_id, trace in traces.items():
        if trace_id not in selected:
            continue
        distances = np.asarray(trace["distances"], dtype=float)
        label = f"{trace_id}\np₀≈{_vector_label(trace['p0'])}"
        if trace["convergence_time"] == 0:
            label += "\n(below threshold at t=0)"
            ax.semilogy([], [], marker="o", linestyle="none", label=label)
        else:
            displayed = np.maximum(distances, display_floor)
            line, = ax.semilogy(np.arange(len(distances)), displayed, marker="." if len(distances) < 5 else None, label=label)
            below_floor = distances < display_floor
            if np.any(below_floor):
                ax.scatter(np.flatnonzero(below_floor), displayed[below_floor], marker="v",
                           color=line.get_color(), s=35, zorder=3)
    for threshold in sorted(thresholds):
        ax.axhline(threshold, linestyle="--", color="0.4", linewidth=0.8, label=f"ε={threshold:g}")
    ax.set(xlabel="Iteration t (initial distribution at t=0)", ylabel="L1 distance", title="Distance from the stationary distribution")
    if display_floor is not None:
        ax.set_ylim(bottom=display_floor / 1.5 if display_floor / 1.5 > 0 else display_floor)
    ax.grid(alpha=0.2, which="both")
    if traces:
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    trace_note = (f"Values below display floor {display_floor:g} are shown at the floor with ▼, not at their actual values."
                  if display_floor is not None else "No selected simulated traces.")
    trace_note += "\nStarts below threshold at t=0 are legend-only; all raw values remain in traces.csv."
    trace_note += "\nLegend vectors are rounded to three significant digits (≈); full vectors remain in the data."
    if limited_count or nonergodic_count:
        trace_note += f"\n{nonergodic_count} nonergodic rows have no simulated trace; {limited_count} iteration-limit traces end at their configured cap."
    paths.append(_save(fig, output_dir / "distance_traces.png", trace_note))
    return paths
