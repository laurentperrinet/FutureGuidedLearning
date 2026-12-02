"""
Figures of the Mackey-Glass reproduction: Fig. 4 (predictions) and Fig. 2 (MSE by horizon).

Sizes are given in centimetres and follow the golden ratio, so that the same
proportions and label sizes are seen on screen and on paper. Figures are
exported as transparent pdf, png and svg.
"""
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils.fgl import bin_centres, to_reference_bins

CM = 1 / 2.54                       # inches per centimetre; matplotlib takes figsize in inches
GOLDEN_RATIO = (1 + 5 ** 0.5) / 2
WIDTH_CM = 18.0                     # full text width of a two-column journal page
HEIGHT_CM = WIDTH_CM / GOLDEN_RATIO
RASTER_THRESHOLD = 5000             # more points than this in a line: rasterise it to keep pdf/svg light

TRUTH_COLOUR = "tab:blue"           # same colours as the original plotting code
PREDICTION_COLOUR = "tab:red"
BIN_COLOUR = "tab:green"
MODEL_COLOURS = {"Baseline": "dimgrey", "FGL α = 0.0": "tab:blue",
                 "FGL α = 0.5": "tab:orange", "Teacher": "tab:green"}

STYLE = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def _line(ax, y, x=None, **kwargs):
    """Plots a line, rasterised when it holds many points."""
    x = np.arange(len(y)) if x is None else x
    ax.plot(x, y, rasterized=len(y) > RASTER_THRESHOLD, **kwargs)


def _prediction_panel(ax, truth, prediction, title):
    _line(ax, truth, color=TRUTH_COLOUR, label="Truth")
    _line(ax, prediction, color=PREDICTION_COLOUR, alpha=0.8, label="Prediction")
    ax.set_title(title)
    ax.set_xlabel("Test step")
    ax.set_ylabel("Amplitude (dimensionless)")


def plot_fig4(result, n_show=200, n_train_show=300):
    """Four panels as in the article's Fig. 4, on the Mackey-Glass series.

    (a) Discretisation: the training series (left axis) and its bin labels (right axis).
    (b) Teacher, (c) baseline and (d) FGL student: predictions against the truth.

    Args:
        result (dict): output of fgl.run_horizon for one horizon, with one alpha.
        n_show (int): test steps drawn in panels (b) to (d) (steps).
        n_train_show (int): training steps drawn in panel (a) (steps).

    Returns:
        matplotlib.figure.Figure: the figure, not yet saved.
    """
    alpha = result["alphas"][0]
    student = result["student"][alpha]
    edges_S = result["edges"]["student"]
    edges_T = result["edges"]["teacher"]
    centres_T = bin_centres(edges_T)
    centres_S = bin_centres(edges_S)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(WIDTH_CM * CM, HEIGHT_CM * CM),
                                 constrained_layout=True)

        # (a) discretisation
        ax_a = axes[0]
        y_tr = result["y_train"][:n_train_show]
        steps = np.arange(len(y_tr))
        _line(ax_a, y_tr, color=TRUTH_COLOUR, alpha=0.8, label="Amplitude")
        ax_a.set_xlabel("Training step")
        ax_a.set_ylabel("Amplitude (dimensionless)")
        ax_a.set_title("(a) Discretisation")
        ax_bins = ax_a.twinx()
        ax_bins.spines["right"].set_visible(True)
        ax_bins.step(steps, np.digitize(y_tr, edges_S), where="mid",
                     color=BIN_COLOUR, alpha=0.6, linewidth=0.8, label="Bin label")
        ax_bins.set_ylabel("Bin label (dimensionless)")
        ax_bins.set_ylim(-0.5, result["num_bins"] - 0.5)

        # (b) teacher, (c) baseline, (d) student
        b = result["teacher"]
        _prediction_panel(axes[1], b["truth"][:n_show], centres_T[b["pred"]][:n_show],
                          f"(b) Teacher\nMSE = {b['mse']:.2f}")
        b = result["baseline"]
        _prediction_panel(axes[2], b["truth"][:n_show], centres_S[b["pred"]][:n_show],
                          f"(c) Baseline\nMSE = {b['mse']:.2f}")
        _prediction_panel(axes[3], student["truth"][:n_show],
                          centres_S[student["pred"]][:n_show],
                          f"(d) Student (FGL)\nMSE = {student['mse']:.2f}")

        # One shared legend below the panels, so that it is not repeated three times
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    return fig


def plot_fig2(table, omit=(), rescale=True):
    """MSE against forecast horizon, one panel per number of bins (article's Fig. 2).

    With rescale=True, the MSE of each panel is expressed in 25-bin units (see
    fgl.to_reference_bins), so that the two panels share one y-axis and can be
    compared directly. With rescale=False, the raw bin-index MSE is drawn, and the
    panels have their own y-axis.

    Args:
        table (pd.DataFrame): columns horizon (steps), num_bins (dimensionless),
            model (label) and mse (bin index squared), as made by fgl.mse_table.
        omit (iterable of tuple): (num_bins, model, horizon) points left out of the
            plot, for example an outlier that is discussed in the text.
        rescale (bool): if True, express both panels in 25-bin units and share the y-axis.

    Returns:
        matplotlib.figure.Figure: the figure, not yet saved.
    """
    omitted = set(omit)
    if rescale:
        ylabel = "MSE in 25-bin units (bin index squared)"
    else:
        ylabel = "MSE (bin index squared)"
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_CM * CM, HEIGHT_CM * CM),
                                 sharey=rescale, constrained_layout=True)
        for ax, letter, bins in zip(axes, ("A", "B"), (25, 50)):
            sub = table[table["num_bins"] == bins]
            for model, group in sub.groupby("model", sort=False):
                group = group.sort_values("horizon")
                keep = [(bins, model, h) not in omitted for h in group["horizon"]]
                group = group[keep]
                values = to_reference_bins(group["mse"], bins) if rescale else group["mse"]
                ax.plot(group["horizon"], values, marker="o", markersize=3,
                        alpha=0.8, color=MODEL_COLOURS.get(model), label=model)
            ax.set_title(f"({letter}) {bins} bins")
            ax.set_xlabel("Forecast horizon (steps)")
            ax.set_ylabel(ylabel)
            ax.legend(frameon=False)
    return fig


def save_figure(fig, stem, folder):
    """Saves the figure as transparent pdf, png and svg, with the date in the name.

    Args:
        fig (matplotlib.figure.Figure): figure to save.
        stem (str): base name, without date or extension.
        folder (Path): output folder, created if missing.

    Returns:
        list of Path: the three files written.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    paths = []
    for ext in ("pdf", "png", "svg"):
        path = folder / f"{stamp}_{stem}.{ext}"
        fig.savefig(path, transparent=True, dpi=300)
        paths.append(path)
    return paths
