"""Generate a report from the results of the optimization runs.

For this we need the run logs, which are stored in a CSV or parquet file.

To generate this file, call `python -m carps.analysis.gather_results <rundir>`.
Of course, you can concatenate multiple result files.
Keep in mind that the results are grouped by task_type and subset_id.
"""

from __future__ import annotations

import ast
import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fire
import matplotlib
from autorank import autorank

matplotlib.use("Agg")  # Set non-interactive backend

import warnings

import matplotlib as mpl
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm
from rich.progress import track
from seaborn.utils import (
    relative_luminance,
)

from carps.analysis.gather_data_utils import (
    get_interpolated_performance_df,
    normalize_logs,
)
from carps.analysis.run_autorank import (
    calc_critical_difference,
    cd_evaluation,
    get_df_crit,
    get_sorted_rank_groups,
)
from carps.analysis.utils import (
    determine_filename_id,
    filter_only_final_performance,
    get_color_palette,
    get_figure_title,
    get_marker_palette,
    percent_budget_used,
    savefig,
    setup_seaborn,
)
from carps.utils.loggingutils import get_logger, setup_logging

if TYPE_CHECKING:
    from autorank._util import RankResult

setup_logging()
logger = get_logger(__file__)


def _annotate_heatmap(
    ax: matplotlib.axes.Axes, mesh: matplotlib.collections.QuadMesh, annot_kws: dict, fmt: str, annot_data: np.ndarray
) -> None:
    """Add textual labels with the value in each cell.

    Takes care of the color contrast between the text and the cell.

    Args:
        ax (matplotlib.axes.Axes): The axes to annotate.
        mesh (matplotlib.collections.QuadMesh): The mesh of the heatmap.
        annot_kws (dict): Keyword arguments for the annotation.
        fmt (str): The format string.
        annot_data (np.ndarray): The data to annotate.
    """
    mesh.update_scalarmappable()
    height, width = annot_data.shape
    xpos, ypos = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    for x, y, m, color, val in zip(
        xpos.flat, ypos.flat, mesh.get_array().flat, mesh.get_facecolors(), annot_data.flat, strict=False
    ):
        if m is not np.ma.masked:
            lum = relative_luminance(color)
            text_color = ".15" if lum > 0.408 else "w"  # noqa: PLR2004
            annotation = ("{:" + fmt + "}").format(val)
            text_kwargs = {"color": text_color, "ha": "center", "va": "center"}
            text_kwargs.update(annot_kws)
            ax.text(x, y, annotation, **text_kwargs)


def plot_ranks_over_time(  # noqa: PLR0915
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the ranks of the optimizers over time.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.3)
    lineplot_kwargs = {"linewidth": 4}

    key_performance = "trial_value__cost_inc"
    x_column = "n_trials_norm"

    perf = get_interpolated_performance_df(df)

    df_rank_list = []
    for gid, gdf in perf.groupby(list(groupers)):
        logger.info(gid)
        budgets = gdf[x_column].unique()
        logger.info(f"Budgets: {budgets}")
        for max_fidelity in track(budgets, "Calc critical difference per step..."):
            df_crit = get_df_crit(gdf, max_fidelity=max_fidelity, perf_col=key_performance, budget_var=x_column)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # Ignore all warnings
                n_optimizers = df_crit.shape[1]
                if n_optimizers == 2:  # noqa: PLR2004
                    rank_result = autorank(df_crit, alpha=0.05, verbose=False)
                else:
                    rank_result = cd_evaluation(
                        df_crit,
                        maximize_metric=False,
                        ignore_non_significance=True,
                        plot_diagram=False,
                    )
            df_rank_cd = rank_result.rankdf
            for k, v in zip(groupers, gid, strict=True):
                df_rank_cd[k] = v
            df_rank_cd["n_trials_norm"] = max_fidelity
            df_rank_cd["critical_difference"] = rank_result.cd
            df_rank_cd["is_significant"] = rank_result.pvalue < rank_result.alpha
            df_rank_cd.index.name = "optimizer_id"
            df_rank_cd = df_rank_cd.reset_index()
            # logger.info(f"df_rank_cd: {df_rank_cd}")
            # logger.info(f"rank_result: {rank_result}")
            df_rank_list.append(df_rank_cd)
    df_rank: pd.DataFrame = pd.concat(df_rank_list).reset_index(drop=True)

    # df_rank.to_parquet("df_rank.parquet", index=False)
    # df_rank = pd.read_parquet("df_rank.parquet")

    key_rank = "meanrank"

    resulting_files = []
    for gid, gdf in df_rank.groupby(list(groupers)):
        palette = get_color_palette(gdf)
        filename_id = determine_filename_id(groupers, gid)
        figure_filename = f"{output_dir}/{filename_id}_rank"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename,
                "plot_type": "rank_over_time",
                "plot_type_pretty": "Rank over Time",
                "explanation": "The rank of each optimizer over time compares which optimizer "
                "performs better, the lower "
                "the rank the better. For each optimizer and task, the performance is averaged over seeds to obtain"
                " an estimate of the performance. The rank is then calculated per step and task with the same "
                "approach as for the critical difference diagram. The grey area marks the area where the "
                "test results are insignificant.",
                **grouper_info,
            }
        )
        if not replot:
            continue

        palette = get_color_palette(gdf)
        figure_class = plt.figure if show_figure else plt.Figure
        fig = figure_class(figsize=(6, 4))
        ax = fig.add_subplot(111)

        # Plot significance change
        df_is_significant = gdf[[x_column, "is_significant"]].drop_duplicates()
        is_sign = df_is_significant["is_significant"].to_numpy()
        is_sign_change = np.diff(is_sign, prepend=False)
        sign_change_idxs = np.where(is_sign_change != 0)[0]
        # If significance never changes across the whole budget range (e.g. always or never
        # significant), there is no transition point to shade/mark, so skip it instead of
        # crashing with an IndexError on an empty array.
        if len(sign_change_idxs) > 0:
            where_sign_change = sign_change_idxs[0]
            # Shade grey area from start to where the significance changes
            ax.axvspan(0, df_is_significant[x_column].iloc[where_sign_change], color="grey", alpha=0.3)
            # Add vertical line at where the significance changes
            ax.axvline(df_is_significant[x_column].iloc[where_sign_change], color="grey", linestyle="--")

        # Plot the rank over time
        ax = sns.lineplot(
            data=gdf, x=x_column, y=key_rank, hue="optimizer_id", ax=ax, palette=palette, **lineplot_kwargs
        )
        ax.set_xlabel("Number of Trials (normalized)")
        ax.set_ylabel("Rank (lower is better)")
        ax.set_xlim(0, 1)

        final_rank = gdf[gdf[x_column] == df_rank[x_column].max()]
        final_rank = final_rank.set_index("optimizer_id")
        final_rank = final_rank.sort_values(by=key_rank, ascending=True)
        handles, labels = ax.get_legend_handles_labels()
        sorted_handles_labels = sorted(zip(handles, labels, strict=False), key=lambda x: final_rank.loc[x[1], key_rank])
        sorted_handles, sorted_labels = zip(*sorted_handles_labels, strict=False)
        sorted_labels = tuple([f"{label} ({final_rank.loc[label, 'meanrank']:.1f})" for label in sorted_labels])
        legend_title = "Optimizer (Final Rank)"
        ax.legend(sorted_handles, sorted_labels, loc="center left", bbox_to_anchor=(1.05, 0.5), title=legend_title)
        title = get_figure_title(groupers, gid)
        ax.set_title(title)
        savefig(fig, figure_filename)
        if show_figure:
            logger.info(gid)
            plt.show()
        plt.close(fig)

    return resulting_files


def plot_performance_over_time(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    per_task: bool = False,  # noqa: FBT001, FBT002
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the performance of the optimizers over time.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        per_task (bool, False): Whether to plot per task. In this case, the performance is not normalized.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.2)
    lineplot_kwargs = {"linewidth": 2}

    key_performance = "trial_value__cost_inc_norm" if not per_task else "trial_value__cost_inc"
    x_column = "n_trials_norm" if not per_task else "n_trials"

    perf = get_interpolated_performance_df(df) if not per_task else df

    resulting_files = []
    for gid, gdf in perf.groupby(list(groupers)):
        palette = get_color_palette(gdf)
        marker_palette = get_marker_palette(gdf)
        pertaskid = "_pertask" if per_task else ""
        filename_id = determine_filename_id(groupers, gid)
        figure_filename = f"{output_dir}/{filename_id}_perfovertime{pertaskid}"
        grouper_info = dict(zip(groupers, gid, strict=True))
        plot_type = "performance_over_time" if not per_task else "performance_over_time_per_task"
        plot_type_pretty = "Performance over Time" if not per_task else "Performance over Time (Per Task)"
        if per_task:
            explanation = (
                "The performance of each optimizer over time shows how the incumbent cost evolves "
                "as the number of trials increases. For each optimizer, the performance is averaged over seeds. "
                "The performance is shown per task without normalization."
            )
        else:
            explanation = (
                "The performance of each optimizer over time shows how the normalized incumbent cost evolves "
                "as the number of trials increases. For each optimizer and task, the performance is averaged over "
                "seeds to obtain an estimate of the performance. The performance is then normalized and interpolated "
                "across tasks."
            )
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename,
                "plot_type": plot_type,
                "plot_type_pretty": plot_type_pretty,
                "explanation": explanation,
                **grouper_info,
            }
        )
        if not replot:
            continue

        palette = get_color_palette(gdf)

        if not per_task:
            figure_class = plt.figure if show_figure else plt.Figure
            fig = figure_class(figsize=(6, 4))
            ax = fig.add_subplot(111)
            ax = sns.lineplot(
                data=gdf,
                x=x_column,
                y=key_performance,
                hue="optimizer_id",
                style="optimizer_id",
                dashes=False,
                markers=marker_palette,
                markevery=4,
                ax=ax,
                palette=palette,
                **lineplot_kwargs,
            )
            for ln in ax.get_lines():
                ln.set_zorder(9999)  # Markers on top
                ln.set_clip_on(False)  # Markers not clipped
            ax.set_xlabel("Number of Trials (normalized)")
            ax.set_ylabel(f"{key_performance} (lower is better)")
            ax.set_xlim(0, 1)
            title = get_figure_title(groupers, gid)
            ax.set_title(title)
            ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title=None)
        else:
            grid = sns.FacetGrid(
                gdf,
                col="task_id",
                # hue="optimizer_id",
                col_wrap=4,
                height=4,
                sharex=False,
                sharey=False,
                # palette=palette,
            )
            grid.map_dataframe(
                sns.lineplot,
                x=x_column,
                y=key_performance,
                hue="optimizer_id",
                style="optimizer_id",
                dashes=False,
                markers=marker_palette,
                markevery=0.1,
                palette=palette,
                **lineplot_kwargs,
            )
            grid.set_titles(col_template="{col_name}", row_template="{row_name}")
            grid.add_legend(bbox_to_anchor=(1.05, 1), loc="upper left", title=None)
            fig = grid.figure

        savefig(fig, figure_filename)
        if show_figure:
            logger.info(gid)
            plt.show()
        plt.close(fig)

    return resulting_files


def plot_budget_used(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the used budget. Useful for debugging.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.3)
    resulting_files = []
    for gid, gdf in df.groupby(list(groupers)):
        palette = get_color_palette(gdf)
        filename_id = determine_filename_id(groupers, gid)
        figure_filename = f"{output_dir}/{filename_id}_percent_budget_used"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename,
                "plot_type": "percent_budget_used",
                "plot_type_pretty": "Percent Budget Used",
                "explanation": "The perceentage of how much of the total budget was used by the "
                "optimizer. This is useful to see if any optimizer prematurely stopped.",
                **grouper_info,
            }
        )
        if not replot:
            continue

        figure_class = plt.figure if show_figure else plt.Figure
        fig = figure_class(figsize=(6, 4))
        ax = fig.add_subplot(111)
        palette = get_color_palette(df=gdf)
        budget_used = percent_budget_used(df=gdf)
        sns.barplot(
            data=budget_used, y="optimizer_id", hue="optimizer_id", x="percent_budget_used", ax=ax, palette=palette
        )
        ax.set_xlabel("% Budget Used")
        ax.set_ylabel("Optimizer")
        fig.tight_layout()
        plt.show()
        title = get_figure_title(groupers, gid)
        ax.set_title(title)
        savefig(fig, figure_filename)
        if show_figure:
            logger.info(gid)
            plt.show()
        plt.close(fig)

    return resulting_files


def plot_ecdf(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the empirical cumulative distribution function (eCDF) / proportion of the incumbent cost.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.3)
    lineplot_kwargs = {"linewidth": 3}

    key_performance = "trial_value__cost_inc_log_norm"

    resulting_files = []
    for gid, gdf in df.groupby(list(groupers)):
        palette = get_color_palette(gdf)
        filename_id = determine_filename_id(groupers, gid)
        figure_filename = f"{output_dir}/{filename_id}_ecdf"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename,
                "plot_type": "ecdf",
                "plot_type_pretty": "Proportion of Incumbent Cost",
                "explanation": "The empirical cumulative distribution function (eCDF) shows the observed "
                "distribution of the "
                "incumbent cost over time. The incumbent costs are first logarithmized and then normalized. "
                "The eCDF shows the proportion of incumbent costs encountered during the optimization. "
                "The further left the curve is, the better the optimizer is performing, because it achieves lower "
                "values sooner.",
                **grouper_info,
            }
        )
        if not replot:
            continue

        figure_class = plt.figure if show_figure else plt.Figure
        fig = figure_class(figsize=(6, 4))
        ax = fig.add_subplot(111)

        for optimizer_id, odf in gdf.groupby("optimizer_id"):
            ax = sns.ecdfplot(
                data=odf, x=key_performance, ax=ax, label=optimizer_id, color=palette[optimizer_id], **lineplot_kwargs
            )
        ax.legend(loc="center left", bbox_to_anchor=(1.05, 0.5))
        # ax.set_xscale("log")
        ax.set_xlabel("Log Incumbent Cost (Normalized)")
        ax.set_ylabel("Proportion")
        title = get_figure_title(groupers, gid)
        ax.set_title(title)
        savefig(fig, figure_filename)
        if show_figure:
            logger.info(gid)
            plt.show()
        plt.close(fig)

    return resulting_files


def plot_2optimizers_rank_result(result: RankResult, fig_filename: str, show_figure: bool = False) -> None:  # noqa: FBT001, FBT002, PLR0915
    """Plot the rank result for two optimizers.

    Args:
        result (RankResult): The rank result to plot.
        fig_filename (str): The filename to save the figure as.
        show_figure (bool, optional): Whether to display the figure. Defaults to False.
    """
    # --- 1. Experimental Data Extraction ---
    methods = result.rankdf.index.tolist()
    mean_ranks = result.rankdf["meanrank"].tolist()
    medians = result.rankdf["median"].tolist()
    mads = result.rankdf["mad"].tolist()

    # Confidence Interval Bounds
    ci_lower = result.rankdf["ci_lower"].tolist()
    ci_upper = result.rankdf["ci_upper"].tolist()

    # Test Metadata Constants
    p_val = result.pvalue
    alpha = result.alpha
    n_samples = result.num_samples

    figure_class = plt.Figure
    if show_figure:
        figure_class = plt.figure
    fig = figure_class(figsize=(10, 7))
    ax1, ax2 = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1, 2.2]})
    # --- 3. TOP AXIS: Rank Line Visualization ---
    ax1.axhline(y=0, color="#2c3e50", linewidth=2.5, zorder=1)

    colors = ["#2b7bba", "#e74c3c"]  # Blue for RS, Red for SMAC3
    for rank, name, color in zip(mean_ranks, methods, colors, strict=False):
        ax1.plot([rank, rank], [-0.1, 0.1], color="#2c3e50", linewidth=2, zorder=2)
        ax1.scatter(rank, 0, color=color, s=120, edgecolor="black", zorder=3)
        ax1.text(
            rank,
            0.2,
            f"{name}\n(Rank: {rank:.1f})",
            ha="center",
            va="bottom",
            fontweight="bold",
            color=color,
            fontsize=10,
        )

    ax1.set_xlim(0.5, 2.5)
    ax1.set_ylim(-0.5, 0.8)
    ax1.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax1.set_xticklabels(["1.0", "1.5", "2.0", "2.5"])
    ax1.set_yticks([])
    ax1.grid(False)  # noqa: FBT003
    ax1.set_title("Mean Ranking Axis (Lower is Better)", loc="left", fontsize=11, fontweight="bold", color="#555")

    # --- 4. BOTTOM AXIS: Median & Confidence Intervals ---
    x_positions = np.arange(len(methods))
    mad_colors = ["#1a5276", "#7b241c"]  # Darker variants for the inner MAD bars

    for i, (_name, med, mad, low, up, color, mad_color) in enumerate(
        zip(methods, medians, mads, ci_lower, ci_upper, colors, mad_colors, strict=False)
    ):
        # Calculate asymmetric CI distance dimensions relative to this specific median point
        low_err = med - low
        up_err = up - med

        # Label plots only on the first iteration to avoid duplicate legend entries
        mad_label = "MAD Range" if i == 0 else ""
        ci_label = "95% Confidence Interval" if i == 0 else ""

        # Plot Thicker Inner Whisker (MAD)
        ax2.errorbar(
            i, med, yerr=[[mad], [mad]], fmt="none", ecolor=mad_color, elinewidth=6, alpha=0.5, label=mad_label
        )

        # Plot Thinner Outer Whisker (95% CI)
        ax2.errorbar(
            i,
            med,
            yerr=[[low_err], [up_err]],
            fmt="none",
            ecolor=color,
            elinewidth=1.5,
            capsize=8,
            capthick=1.5,
            label=ci_label,
        )

        # Draw Center Median Dot
        ax2.scatter(i, med, color=color, s=100, edgecolor="black", zorder=4)

        # Fixed font warning by swapping 'semibold' to 'bold'
        ax2.text(i + 0.06, med, f"Med: {med:.2f}", va="center", ha="left", fontsize=9.5, fontweight="bold")

    # Style Bottom Plot Parameters
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(methods, fontweight="bold", fontsize=11)
    ax2.set_ylabel("Performance Distribution Scale", fontweight="bold", fontsize=11)
    ax2.set_title(
        "Median Estimations, MADs, and Asymmetric CIs", loc="left", fontsize=11, fontweight="bold", color="#555"
    )
    ax2.set_yscale("symlog")
    ax2.legend(loc="upper right", frameon=True, facecolor="#fdfefe")

    # --- 5. Summary Annotation Card ---
    summary_box_text = (
        f"Omnibus Test: Wilcoxon Signed-Rank\n"
        f"Number of Samples (N): {n_samples}\n"
        f"Significance Level (α): {alpha:.2f}\n"  # noqa: RUF001
        f"Calculated p-value: {p_val:.5f}  (Statistically Significant)"
    )
    fig.text(
        0.125,
        0.92,
        summary_box_text,
        fontsize=10,
        fontfamily="monospace",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f4f6f7", "edgecolor": "#bdc3c7"},
    )

    plt.tight_layout()
    fig.subplots_adjust(top=0.82, hspace=0.4)
    savefig(fig, fig_filename)
    if show_figure:
        plt.show()
    plt.close(fig)


def plot_critical_difference(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the critical difference diagram.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    perf_col: str = "trial_value__cost_inc"
    figsize = (6 * 1.5, 4 * 1.5)

    resulting_files = []
    for gid, gdf in df.groupby(list(groupers)):
        logger.info(gid)
        filename_id = determine_filename_id(groupers, gid)
        fig_filename = f"{output_dir}/{filename_id}_criticaldifference"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": fig_filename,
                "plot_type": "critical_difference",
                "plot_type_pretty": "Critical Difference",
                "explanation": "Most importantly, we propose statistical testing on rankings as our main result. "
                r"For the ranking, we use the library \code{autorank}~\citep{herbold-joss20} for "
                "determining the ranks and critical differences. "
                "The ranking is performed on the raw performance values, averaged across seeds. "
                r"To be more precise, we use the frequentist approach~\citep{demsar-06a}: We use the non-parametric "
                "Friedman test as an omnibus test to determine whether there are any significant differences between "
                "the median values of the populations. "
                "We use this test because we have more than two populations, which cannot be assumed to be normally "
                "distributed. "
                "We use the post hoc Nemenyi test to infer which differences are significant. "
                "The significance level is $\alpha=0.05$. "
                "In order to be considered different, the difference between the mean ranks of two optimizers must be "
                "greater than the critical difference (CD).",
                **grouper_info,
            }
        )
        if not replot:
            continue
        df_crit = get_df_crit(gdf, perf_col=perf_col)
        n_optimizers = df_crit.shape[1]
        if n_optimizers == 1:
            logger.warning(f"Only one optimizer found for {gid}. Skipping critical difference plot.")
            continue
        if n_optimizers == 2:  # noqa: PLR2004
            logger.warning(f"Only two optimizers found for {gid}. Using Wilcoxon signed-rank test.")
            result = autorank(df_crit, alpha=0.05, verbose=False)
            plot_2optimizers_rank_result(result, fig_filename=fig_filename, show_figure=show_figure)
        else:
            logger.info(f"Calculating critical difference for {gid} with {n_optimizers} optimizers.")
            _ = cd_evaluation(
                df_crit,
                maximize_metric=False,
                ignore_non_significance=True,
                output_path=fig_filename,
                figsize=figsize,
                plot_diagram=True,
                show_figure=show_figure,
            )
    return resulting_files


def plot_performance_per_task(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the performance of the optimizers per task.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.3)

    perf_col = "trial_value__cost_inc_norm"

    resulting_files = []
    for gid, gdf in df.groupby(list(groupers)):
        filename_id = determine_filename_id(groupers, gid)
        figure_filename = f"{output_dir}/{filename_id}_performancepertask"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename,
                "plot_type": "performance_per_task",
                "plot_type_pretty": "Performance per Task",
                "explanation": "The heatmap shows the performance of the optimizers per task. "
                "The performance is first log-transformed, then normalized and averaged over seeds. "
                "The performance is shown as a heatmap, where the colors indicate the performance of the optimizer "
                "on a specific task. "
                "The better the optimizer performs, the lighter/more yellow the color.",
                **grouper_info,
            }
        )
        if not replot:
            continue

        # result = calc_critical_difference(gdf, identifier=None, perf_col=perf_col, plot_diagram=False)

        # sorted_ranks, names, groups = get_sorted_rank_groups(result, reverse=False)

        figure_class = plt.Figure
        if show_figure:
            figure_class = plt.figure
        fig = figure_class(figsize=(12, 12))
        ax0 = fig.add_subplot(111)

        # Perf per task (normalized)
        df_crit = get_df_crit(gdf, nan_handling="keep", perf_col=perf_col)
        offset = 1e-8
        df_crit[df_crit == 0] = offset
        ax0 = sns.heatmap(
            df_crit,
            annot=False,
            fmt=".6f",
            cmap="viridis_r",
            ax=ax0,
            cbar_kws={"shrink": 0.8, "aspect": 30},
            norm=LogNorm(vmin=offset, vmax=1),
            annot_kws={"fontsize": 8},
        )
        df_crit_raw = get_df_crit(gdf, nan_handling="keep", perf_col=perf_col.replace("_norm", ""))
        annot_data = df_crit_raw.to_numpy()

        mesh = ax0.collections[0]
        _annotate_heatmap(ax0, mesh, {"fontsize": 8}, ".6g", annot_data)

        title = get_figure_title(groupers, gid)
        ax0.set_title(
            f"Final Performance per Task for {title}\n" "Annotations: Raw Values, Colormap: Normalized Values"
        )

        ax0.set_title(f"Final Performance per Task for {title}")
        ax0.text(
            0.5,
            1.05,
            "Annotations: Raw Values, Colormap: Normalized Values",
            ha="center",
            va="bottom",
            fontsize=12,
            transform=ax0.transAxes,
        )

        ax0.set_ylabel("Task ID")
        ax0.set_xlabel("Optimizer")
        savefig(fig, figure_filename)
        if show_figure:
            logger.info(gid)
            plt.show()
        plt.close(fig)
    return resulting_files


def plot_boxplot_violinplot(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the final performance of the optimizers as boxplot and violinplot.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.3)

    perf_col = "trial_value__cost_inc_log_norm"
    x_column = "n_trials_norm"

    resulting_files = []
    for gid, gdf in df.groupby(list(groupers)):
        palette = get_color_palette(gdf)
        filename_id = determine_filename_id(groupers, gid)
        figure_filename_boxplot = f"{output_dir}/finalperfboxplot_{filename_id}"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename_boxplot,
                "plot_type": "finalperformance_boxplot",
                "plot_type_pretty": "Final Performance (Normalized, Boxplot)",
                "explanation": "The boxplot shows the final performance of the optimizers. "
                "The performance is first log-transformed, then normalized and averaged over seeds. ",
                **grouper_info,
            }
        )
        figure_filename_violinplot = f"{output_dir}/finalperfviolinplot_{filename_id}"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename_violinplot,
                "plot_type": "finalperformance_violinplot",
                "plot_type_pretty": "Final Performance (Normalized, Violinplot)",
                "explanation": "The violinplot shows the final performance of the optimizers. "
                "The performance is first log-transformed, then normalized and averaged over seeds. ",
                **grouper_info,
            }
        )
        if not replot:
            continue

        result = calc_critical_difference(gdf, identifier=None, perf_col=perf_col, plot_diagram=False)
        sorted_ranks, names, groups = get_sorted_rank_groups(result, reverse=False)

        figure_class = plt.figure if show_figure else plt.Figure
        fig = figure_class(figsize=(6, 4))
        ax1 = fig.add_subplot(111)
        df_finalperf = filter_only_final_performance(df=gdf)
        sorter = names
        df_finalperf = df_finalperf.sort_values(
            by="optimizer_id",
            key=lambda column: column.map(lambda e: sorter.index(e)),  # noqa: B023
        )
        palette = get_color_palette(df=gdf)
        x = x_column
        y = perf_col
        x = y
        hue = "optimizer_id"
        y = hue
        ax1 = sns.boxplot(data=df_finalperf, y=y, x=x, hue=hue, palette=palette, ax=ax1)
        ax1.set_title("Log Final Performance (Normalized)")
        savefig(fig, figure_filename_boxplot)
        plt.close(fig)

        fig = plt.Figure(figsize=(6, 4))
        ax2 = fig.add_subplot(111)
        ax2 = sns.violinplot(data=df_finalperf, y=y, x=x, hue=hue, palette=palette, ax=ax2, cut=0)
        ax2.set_title("Log Final Performance (Normalized)")
        savefig(fig, figure_filename_violinplot)
        if show_figure:
            logger.info(gid)
            plt.show()
        plt.close(fig)

    return resulting_files


def plot_finalperfboxplot(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the final performance of the optimizers as boxplot.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.1)

    key_performance = "trial_value__cost_inc_norm"
    key_agg = "median"

    resulting_files = []
    for gid, gdf in df.groupby(list(groupers)):
        palette = get_color_palette(gdf)
        filename_id = determine_filename_id(groupers, gid)
        figure_filename = f"{output_dir}/{filename_id}_finalperfboxplot"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename,
                "plot_type": "finalperformance_barplot",
                "plot_type_pretty": "Final Performance (Normalized, Boxplot)",
                "explanation": "Boxplots for the normalized incumbent cost per optimizer at the end "
                "of the optimization. "
                "The vertical lines in the boxes represent the median of the performance distribution. "
                "A violin plot is shown in the background. "
                "The black square ⬛ marks the mean. "
                "The distribution is obtained by first averaging the performance over all "
                "tasks, and then plot the distribution over seeds.",
                **grouper_info,
            }
        )
        if not replot:
            continue
        fig = plt.figure(figsize=(6, 4))
        ax = fig.add_subplot(111)
        palette = get_color_palette(df=gdf)
        df_final = filter_only_final_performance(df=gdf, x_column="n_trials_norm", max_x=1)
        df_final = df_final.groupby(["optimizer_id", "seed"])[key_performance].mean().reset_index()
        df_final[key_agg] = df_final.groupby("optimizer_id")[key_performance].transform(key_agg)
        df_final = df_final.sort_values(by=key_agg)

        x = key_performance
        hue = "optimizer_id"
        y = hue
        ax = sns.violinplot(
            data=df_final,
            y=y,
            x=x,
            hue=hue,
            palette=palette,
            ax=ax,
            cut=0,
            inner=None,
            saturation=1,
            alpha=0.5,
        )
        ax.set_xscale("log")

        ax = sns.boxplot(
            data=df_final,
            x=key_performance,
            y="optimizer_id",
            hue="optimizer_id",
            palette=palette,
            ax=ax,
            showfliers=True,
            showmeans=True,
            orient="h",
            width=0.35,
            meanprops={"marker": "s", "markersize": 5, "markeredgecolor": "black", "markerfacecolor": "black"},
        )
        ax.set_xlabel("Incumbent Cost (Normalized)")
        ax.set_ylabel("Optimizer")

        fig.tight_layout()
        if show_figure:
            logger.info(gid)
            plt.show()

        savefig(fig, figure_filename)
        plt.close(fig)

    return resulting_files


def plot_finalperfbarplot(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the final performance of the optimizers as boxplot and violinplot.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.1)

    perf_col = "trial_value__cost_inc_norm"

    resulting_files = []
    for gid, gdf in df.groupby(list(groupers)):
        palette = get_color_palette(gdf)
        filename_id = determine_filename_id(groupers, gid)
        figure_filename = f"{output_dir}/{filename_id}_finalperfbarplot"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename,
                "plot_type": "finalperformance_barplot",
                "plot_type_pretty": "Final Performance (Normalized, Barplot)",
                "explanation": "The barplot shows the mean final performance of the optimizers "
                r"with 95-\% confidence interval.",
                **grouper_info,
            }
        )
        if not replot:
            continue

        result = calc_critical_difference(gdf, identifier=None, perf_col=perf_col, plot_diagram=False)
        sorted_ranks, names, groups = get_sorted_rank_groups(result, reverse=False)

        df_final = filter_only_final_performance(df=gdf)

        df_final = filter_only_final_performance(df=gdf)

        figure_class = plt.figure if show_figure else plt.Figure
        fig = figure_class(figsize=(6, 4))
        ax = fig.add_subplot(111)
        df_final["mean_perf"] = df_final.groupby("optimizer_id")[perf_col].transform("mean")
        df_final = df_final.sort_values(by="mean_perf")

        x = perf_col
        hue = "optimizer_id"
        y = hue
        ax = sns.barplot(data=df_final, y=y, x=x, hue=hue, palette=palette, ax=ax)
        # ax1.set_title("Final Performance (Normalized)")
        ax.get_xaxis().set_minor_locator(mpl.ticker.AutoMinorLocator())
        ax.set_xscale("log")
        ax.set_xlabel("Incumbent Cost (Normalized)")
        ax.set_ylabel("Optimizer")

        optimizer_ids_ordered = df_final["optimizer_id"].unique()

        for i, p in enumerate(ax.lines):
            xy = p.get_xydata()
            x_pos = xy[1, 0] * 1.1  # Position of text at the end of the line
            y_pos = xy[1, 1]  # Use the y position of the last point
            optimizer_id = optimizer_ids_ordered[i]
            mean_perf_value = df_final[df_final["optimizer_id"] == optimizer_id]["mean_perf"].to_numpy()[0]
            ax.text(x_pos, y_pos, f"{mean_perf_value:.2e}", ha="left", va="center", color="black")

        savefig(fig, figure_filename)
        if show_figure:
            logger.info(gid)
            plt.show()
        plt.close(fig)

    return resulting_files


def plot_spearman_rank_correlation(
    df: pd.DataFrame,
    output_dir: str | Path = "figures",
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
    replot: bool = True,  # noqa: FBT001, FBT002
    show_figure: bool = False,  # noqa: FBT001, FBT002
) -> list[dict[str, Any]]:
    """Plot the Spearman rank correlation matrix between the optimizers.

    Args:
        df (pd.DataFrame): The DataFrame containing the results.
        output_dir (str | Path, "figures"): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
        replot (bool, True): Whether to replot the figures.
        show_figure (bool, False): Whether to show the figure.

    Returns:
        list[dict[str, Any]]: The filenames of and information about the resulting plots.
    """
    setup_seaborn(font_scale=1.2)

    perf_col = "trial_value__cost_inc_log_norm"

    resulting_files = []
    for gid, gdf in df.groupby(list(groupers)):
        filename_id = determine_filename_id(groupers, gid)
        figure_filename = f"{output_dir}/{filename_id}_spearmanrankcorrelation"
        grouper_info = dict(zip(groupers, gid, strict=True))
        resulting_files.append(
            {
                "task_id": None,
                "filename": figure_filename,
                "plot_type": "spearman_rank_correlation",
                "plot_type_pretty": "Spearman Rank Correlation",
                "explanation": "The Spearman rank correlation matrix shows the correlation between the "
                "ranks of the optimizers. "
                "The intuition is that optimizers that perform similarly on the tasks will have a high correlation. "
                "The ranks are calculated based on the final performance of the optimizers. ",
                **grouper_info,
            }
        )
        if not replot:
            continue

        result = calc_critical_difference(gdf, identifier=None, perf_col=perf_col, plot_diagram=False)
        sorted_ranks, names, groups = get_sorted_rank_groups(result, reverse=False)
        df_crit = get_df_crit(gdf, nan_handling="keep", perf_col=perf_col)
        df_crit = df_crit.reindex(columns=names)
        # df_crit.index = [i.replace(task_prefix + "/dev/", "") for i in df_crit.index]
        # df_crit.index = [i.replace(task_prefix + "/test/", "") for i in df_crit.index]

        figure_class = plt.figure if show_figure else plt.Figure
        fig = figure_class(figsize=(6 * 1.5, 4 * 1.5))
        ax3 = fig.add_subplot(111)
        ranked_df = df_crit.rank(axis=1, method="min", ascending=True)
        correlation_matrix = ranked_df.corr(method="spearman")
        ax3 = sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", cbar=True, square=True, fmt=".2f", ax=ax3)
        ax3.set_title("Spearman Rank Correlation Matrix\nBetween Optimizers")

        # fig.set_tight_layout(True)

        savefig(fig, figure_filename)
        if show_figure:
            logger.info(gid)
            plt.show()
        plt.close(fig)

    return resulting_files


def plot_status(
    logs_normalized: pd.DataFrame, outdir: str | Path, groupers: tuple[str, ...] = ("task_type", "subset_id")
) -> None:
    """Plot the status of the optimization runs.

    This function creates heatmaps showing the number of trials normalized for each optimizer, task, and seed.
    It generates two types of heatmaps:
        1. A detailed heatmap with the number of trials normalized for each optimizer, task, and seed.
        2. A simplified heatmap showing the count of tasks per optimizer without seeds.
    The heatmaps are saved in the specified output directory.

    Args:
        logs_normalized (pd.DataFrame): The DataFrame containing the normalized logs.
        outdir (str | Path): The output directory to save the plots to.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
    """
    df = logs_normalized
    outdir = Path(outdir)

    for (task_type, set_id), gdf in df.groupby(list(groupers)):
        all_tasks = gdf["task_id"].unique()
        all_seeds = gdf["seed"].unique()
        all_optimizers = gdf["optimizer_id"].unique()

        # NOTE: count_matrix has one row per (optimizer, seed) pair (in that nesting order, to
        # match `yticklabels` below) and one column per task - built directly in that 2D shape
        # rather than as a 3D (optimizer, task, seed) array reshaped afterwards. A reshape there
        # does not preserve the (optimizer, task, seed) -> (optimizer+seed, task) correspondence
        # (it just reinterprets the flat buffer in C order), which silently scrambled cells across
        # unrelated optimizer/task/seed combinations.
        count_matrix = np.zeros((len(all_optimizers) * len(all_seeds), len(all_tasks)))
        count_matrix_truncated = np.zeros((len(all_optimizers), len(all_tasks)))
        for optimizer_id, _gdf in gdf.groupby("optimizer_id"):
            # NOTE: Previously this used `filter_only_final_performance(_gdf)`, which picks the
            # row with the *best* (lowest) incumbent cost rather than the *last* trial. Since
            # incumbent cost is a running cumulative minimum, that row can be far earlier than
            # the run's actual last trial once the optimizer stops improving, which made fully
            # completed runs look truncated here. Use the raw per-run data directly instead, so
            # `n_trials_norm.max()` reflects how many trials were actually executed.
            optimizer_idx = all_optimizers.tolist().index(optimizer_id)
            for (task_id, seed), sdf in _gdf.groupby(["task_id", "seed"]):
                if len(sdf) == 0:
                    continue
                max_val = sdf["n_trials_norm"].max()
                task_idx = all_tasks.tolist().index(task_id)
                seed_idx = all_seeds.tolist().index(seed)
                count_matrix[optimizer_idx * len(all_seeds) + seed_idx, task_idx] = max_val
                count_matrix_truncated[optimizer_idx, task_idx] += 1

        fig = plt.figure(figsize=(12, 25))
        ax = fig.add_subplot(111)
        ax = sns.heatmap(
            count_matrix,
            annot=True,
            fmt=".2f",
            xticklabels=all_tasks,
            # yticklabels=all_optimizers,
            ax=ax,
        )
        # Plot a horizontal line at each k row
        # for k in range(1, len(all_seeds)):
        #     ax.axhline(y=k * len(all_optimizers), color="white", linestyle="-", linewidth=3)
        for k in range(1, len(all_optimizers)):
            ax.axhline(y=k * len(all_seeds), color="white", linestyle="-", linewidth=3)
        yticklabels = [f"{optimizer_id} ({seed})" for optimizer_id in all_optimizers for seed in all_seeds]
        ax.set_yticks(np.arange(len(yticklabels)) + 0.5)
        ax.set_yticklabels(yticklabels, rotation=0)
        fig.tight_layout()
        figfname = outdir / f"progress_{task_type}_{set_id}"
        savefig(fig, figfname)
        plt.clf()

        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(111)
        ax = sns.heatmap(
            count_matrix_truncated, annot=True, fmt=".0f", xticklabels=all_tasks, yticklabels=all_optimizers, ax=ax
        )
        fig.tight_layout()
        figfname = outdir / f"progresssimple_{task_type}_{set_id}"
        savefig(fig, figfname)
        plt.clf()


def load_results(result_path: str | Path, normalize: bool = True) -> pd.DataFrame:  # noqa: FBT001, FBT002
    """Load and preprocess the results of the optimization runs.

    Parameters
    ----------
    result_path : str  Path
        The path to results, can be a CSV or parquet file.
    normalize : bool, True
        Whether to normalize the logs.
        If True, the logs are normalized to the range [0, 1] based on the minimum and maximum values of each column,
        and in the case of multi-objective, the hypervolume is calculated.

    Returns.
    -------
    pd.DataFrame
        The preprocessed results.
    """
    # 1. Load results
    logger.info("Loading results from %s", result_path)
    df = pd.read_parquet(result_path) if str(result_path).endswith(".parquet") else pd.read_csv(result_path)

    # 2. Preprocess results
    logger.info("Preprocessing results")
    logger.info(f"Columns: {df.columns}")

    if "n_trials" not in df.columns:
        df["n_trials"] = 0

    if normalize:
        logger.info("...normalizing")
        df = normalize_logs(df)
        result_path = Path(result_path)
        df.to_parquet(result_path.parent / f"{result_path.stem}_normalized{result_path.suffix}", index=False)
    else:
        logger.info("...skipping normalization as requested")
    if "n_trials_norm" not in df.columns:
        raise ValueError(
            "n_trials_norm not in df.columns, did you normalize the logs? Maybe set `normalize=True` "
            "or provide a data frame which has been normalized before."
        )

    if "n_trials" not in df.columns:
        df["n_trials_norm"] = df.groupby("experiment_id")["time"].rank(method="dense", pct=True).round(2)

    if "subset_id" not in df.columns:
        df["subset_id"] = None

    if "hypervolume" in df.columns:
        hv_ids = df["hypervolume"].notna()
        if isinstance(df.loc[hv_ids, "hypervolume"].iloc[0], str):
            df.loc[hv_ids, "hypervolume"] = (
                df.loc[hv_ids, "hypervolume"]
                .map(lambda x: x.replace("nan", "None"))
                .map(ast.literal_eval)
                .map(lambda x: x if x is None else float(x))
            )

    # Remove rows where "optimizer_id" == "nan"
    df = df[
        ~df["optimizer_id"].isin(
            [
                "SyneTune-DEHB",
                "SyneTune-SyncMOBSTER",
                "SyneTune-KDE",
                "SyneTune-BO",
                "SyneTune-MOREA",
                "SyneTune-BO-MO-LS",
                "SyneTune-BO-MO-RS",
            ]
        )
    ]
    return df[df["optimizer_id"] != "nan"]


latex_template_explanation_block = r"""\subsubsection{explanation_title}
explanation_text

"""

latex_template_plot_block = r"""\begin{figure}[h]
    \centering
    \includegraphics[width=0.9\textwidth]{plot_filename}
    \caption{plot_title}
    \label{fig:plot_filename}
\end{figure}

"""

full_report_template = r"""\documentclass{article}
\usepackage{graphicx}

\begin{document}

\title{Report}

report_tex

\end{document}
"""


def write_latex_report(
    resulting_files: pd.DataFrame,
    report_dir: str | Path,
    report_name: str,
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
) -> None:
    """Write latex report.

    Parameters
    ----------
    resulting_files : pd.DataFrame
        The filenames and information of the resulting plots.
    report_dir : str
        The directory to save the report to.
    report_name : str
        The name of the report.
    groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
    """
    report_dir = Path(report_dir)
    order = {
        "Final Performance": [
            "critical_difference",
            "performance_per_task",
        ],
        "Anytime Performance": [
            "rank_over_time",
            "performance_over_time",
            "performance_over_time_per_task",
        ],
    }

    for gid, info in resulting_files.groupby(list(groupers)):
        # Normalize gid to always be a tuple for consistency
        gid_normalized = gid if isinstance(gid, tuple) else (gid,)

        report_tex = ""
        filename_id = determine_filename_id(groupers, list(gid_normalized))
        report_filename = report_dir / f"{report_name}_{filename_id}.tex"
        full_report_filename = report_dir / f"full_{report_name}_{filename_id}.tex"

        print(gid)

        # Embed plots
        report_tex += "\\section{Plots}\n"
        for group_name, _order in order.items():
            report_tex += f"\\subsection{{{group_name}}}\n"

            for plot_type in _order:
                _info = info[info["plot_type"] == plot_type].iloc[0]
                plot_title = f"{get_figure_title(groupers, list(gid_normalized))} - {_info['plot_type_pretty']}"
                plot_filename = "figures" + _info["filename"].split("figures")[-1]
                report_tex += latex_template_plot_block.replace("plot_title", plot_title).replace(
                    "plot_filename", plot_filename
                )

        # Add explanation
        report_tex += "\\section{Explanation of Plots}\n"
        for group_name, _order in order.items():
            report_tex += f"\\subsection{{{group_name}}}\n"
            for plot_type in _order:
                _info = info[info["plot_type"] == plot_type].iloc[0]
                report_tex += latex_template_explanation_block.replace(
                    "explanation_title", _info["plot_type_pretty"]
                ).replace("explanation_text", _info["explanation"])
        print(report_tex)
        break

    with open(report_filename, "w") as f:
        f.write(report_tex)

    full_report_tex = full_report_template.replace("report_tex", report_tex)
    with open(full_report_filename, "w") as f:
        f.write(full_report_tex)


def generate_report(
    result_path: str = "logs.parquet",
    report_dir: str | Path = "reports",
    report_name: str | None = None,
    normalize_results: bool = True,  # noqa: FBT001, FBT002
    groupers: tuple[str, ...] = ("task_type", "subset_id"),
) -> None:
    """Generate a report from the results of the optimization runs.

    Args:
        result_path (str, "logs.parquet"): Path to the results CSV or parquet file. Can also be a directory, if so,
            it looks for `logs.parquet` in that directory.
        report_dir (str | Path, "reports"): Directory to save the report to.
        report_name (str, "report"): Name of the report, will be the folder name. If none,
            use the curent date and time as folder name.
        normalize_results (bool, True):
            Whether to normalize the logs.
            If True, the logs are normalized to the range [0, 1] based on the minimum and maximum values of each column,
            and in the case of multi-objective, the hypervolume is calculated.
            The plotting always needs normalized data.
        groupers (tuple[str,...]): Grouping variables to create aggregate plots for. Default is
            `("task_type", "subset_id")`. Another grouping variable could be `"benchmark_id"`,
            or any custom columns determining the groups.
    """
    logger.info("Generating report")

    report_name = report_name or datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    report_dir = Path(report_dir)
    report_dir = report_dir / report_name
    report_dir.mkdir(exist_ok=True, parents=True)
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(exist_ok=True, parents=True)

    if Path(result_path).is_dir():
        result_path = str(Path(result_path) / "logs.parquet")

    # Load and preprocess results
    df = load_results(result_path, normalize=normalize_results)
    plot_status(df, figure_dir, groupers=groupers)
    _ = plot_budget_used(df, output_dir=figure_dir, replot=True, groupers=groupers)

    # FINAL PERFORMANCE
    logger.info("Plotting final performance...")

    # Critical Difference
    logger.info("\t...critical difference")
    resulting_files_critical_difference = plot_critical_difference(
        df, output_dir=figure_dir, replot=True, groupers=groupers
    )

    # Final Performance per Task (Mean over seeds, heatmap)
    logger.info("\t...performance per task")
    resulting_files_performance_per_task = plot_performance_per_task(
        df, output_dir=figure_dir, replot=True, groupers=groupers
    )

    # Final Performance Barplot per Task (Mean over seeds with std)
    logger.info("\t...barplot")
    resulting_files_finalperfboxplot = plot_finalperfboxplot(df, output_dir=figure_dir, replot=True, groupers=groupers)

    # ANYTIME PERFORMANCE
    logger.info("Plotting anytime performance...")

    # Plot ranks over time
    logger.info("\t...ranks over time")
    resulting_files_rank_over_time = plot_ranks_over_time(df, output_dir=figure_dir, replot=True, groupers=groupers)

    logger.info("\t...incumbent cost over time (aggregated, normalized, interpolated)")
    resulting_files_perfovertime = plot_performance_over_time(
        df, output_dir=figure_dir, per_task=False, replot=True, show_figure=False, groupers=groupers
    )

    logger.info("\t...incumbent cost over time per task")
    resulting_files_perfovertime_pertask = plot_performance_over_time(
        df, output_dir=figure_dir, per_task=True, replot=True, show_figure=False, groupers=groupers
    )

    resulting_files = pd.concat(
        [
            pd.DataFrame(resulting_files_critical_difference),
            pd.DataFrame(resulting_files_performance_per_task),
            pd.DataFrame(resulting_files_finalperfboxplot),
            pd.DataFrame(resulting_files_rank_over_time),
            pd.DataFrame(resulting_files_perfovertime),
            pd.DataFrame(resulting_files_perfovertime_pertask),
        ]
    ).reset_index(drop=True)
    write_latex_report(resulting_files, report_dir, report_name, groupers=groupers)

    logger.info(f"Find figures at {figure_dir}.")
    logger.info("Done! 🌞")


if __name__ == "__main__":
    fire.Fire(generate_report)
