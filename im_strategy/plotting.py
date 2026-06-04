from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns


@dataclass
class RoadshowTheme:
    navy: str = "#E6F1FF"
    blue: str = "#28A7FF"
    light_blue: str = "#1B3352"
    gold: str = "#F5C542"
    green: str = "#30E0A1"
    red: str = "#FF5C7A"
    gray: str = "#95A3B8"
    light_gray: str = "#1B2A3D"
    text: str = "#EAF2FF"
    background: str = "#07111F"
    panel: str = "#0D1B2E"
    font_family: str = "Microsoft YaHei"
    palette: list = field(
        default_factory=lambda: ["#28A7FF", "#30E0A1", "#B56CFF", "#F5C542", "#FF5C7A", "#48D6E8", "#8EA4FF"]
    )
    dpi: int = 220


def setup_theme(theme=None):
    theme = theme or RoadshowTheme()
    sns.set_theme(
        style="darkgrid",
        rc={
            "figure.facecolor": theme.background,
            "axes.facecolor": theme.panel,
            "axes.edgecolor": theme.light_gray,
            "axes.labelcolor": theme.gray,
            "xtick.color": theme.gray,
            "ytick.color": theme.gray,
            "text.color": theme.text,
            "grid.color": theme.light_gray,
            "grid.linewidth": 0.8,
            "legend.facecolor": theme.panel,
            "legend.edgecolor": theme.light_gray,
        },
    )
    plt.rcParams.update(
        {
            "font.family": [theme.font_family, "SimHei", "Arial", "sans-serif"],
            "axes.unicode_minus": False,
            "figure.facecolor": theme.background,
            "axes.facecolor": theme.panel,
            "axes.edgecolor": theme.light_gray,
            "axes.labelcolor": theme.gray,
            "xtick.color": theme.gray,
            "ytick.color": theme.gray,
            "text.color": theme.text,
            "savefig.facecolor": theme.background,
            "savefig.bbox": "tight",
        }
    )
    return theme


def save_figure(fig, output_base, theme=None):
    theme = theme or RoadshowTheme()
    output_base = Path(output_base)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=theme.dpi, facecolor=theme.background, edgecolor=theme.background)
    plt.close(fig)


def _decorate(ax, title, subtitle, theme):
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color=theme.navy, pad=22)
    if subtitle:
        ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=10.5, color=theme.gray, va="bottom")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme.light_gray)
    ax.spines["bottom"].set_color(theme.light_gray)
    ax.tick_params(labelsize=9)
    ax.grid(True, color=theme.light_gray, alpha=0.75)


def _clean_factor_name(name):
    return str(name).replace("factor_", "").replace("neu_", "")


def plot_institutional_bar(values, output_base, title, subtitle="", theme=None, xlabel="", percent=False):
    theme = setup_theme(theme)
    series = pd.Series(values).dropna().astype(float)
    if series.empty:
        series = pd.Series({"empty": 0.0})
    series = series.sort_values()

    fig_h = max(5.2, 0.36 * len(series) + 1.7)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    colors = [theme.green if v >= 0 else theme.red for v in series.values]
    y = np.arange(len(series))
    ax.barh(y, series.values, color=colors, alpha=0.92, height=0.62)
    ax.axvline(0, color=theme.navy, linewidth=1.1, alpha=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels([_clean_factor_name(x) for x in series.index], fontsize=9)
    ax.set_xlabel(xlabel, fontsize=10, color=theme.gray)

    max_abs = max(abs(series.min()), abs(series.max()), 1e-12)
    ax.set_xlim(-max_abs * 1.22, max_abs * 1.22)
    for yi, value in zip(y, series.values):
        label = f"{value:.2%}" if percent else f"{value:.4f}"
        ha = "left" if value >= 0 else "right"
        offset = max_abs * 0.025
        ax.text(value + (offset if value >= 0 else -offset), yi, label, va="center", ha=ha, fontsize=8.5, color=theme.text)
    _decorate(ax, title, subtitle, theme)
    save_figure(fig, output_base, theme)


def plot_institutional_line(series_map, output_base, title, subtitle="", theme=None, ylabel="", baseline=True):
    theme = setup_theme(theme)
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    has_datetime_x = False

    for idx, (name, values) in enumerate(series_map.items()):
        s = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            continue
        idx_values = pd.Index(s.index)
        if pd.api.types.is_datetime64_any_dtype(idx_values) or any(isinstance(x, (pd.Timestamp, datetime, date)) for x in idx_values[:3]):
            s.index = pd.to_datetime(s.index)
            has_datetime_x = True
        ax.plot(s.index, s.values, linewidth=2.2, color=theme.palette[idx % len(theme.palette)], label=_clean_factor_name(name))

    if baseline:
        ax.axhline(0, color=theme.gray, linewidth=1, alpha=0.65)
    if has_datetime_x:
        locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_ylabel(ylabel, fontsize=10, color=theme.gray)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_color(theme.text)
    _decorate(ax, title, subtitle, theme)
    save_figure(fig, output_base, theme)


def _format_metric_value(column, value):
    if pd.isna(value):
        return ""
    if column in {
        "long_short_annual_return",
        "long_excess_annual_return",
        "long_excess_max_drawdown",
        "long_excess_win_rate",
        "turnover_rate",
    }:
        return f"{value:.1%}"
    if column == "ic_mean":
        return f"{value:.3f}"
    return f"{value:.2f}"


def _metric_display_label(column):
    return {
        "pooled_rank_ic": "Pooled RankIC",
        "pooled_ic": "Pooled IC",
        "ic_mean": "Daily RankIC Mean",
        "icir": "Daily RankICIR",
        "long_short_annual_return": "L/S Ann.",
        "long_short_sharpe": "L/S Diagnostic IR",
        "long_excess_annual_return": "Long Excess Ann.",
        "long_excess_sharpe": "Long Excess Diagnostic IR",
        "long_excess_max_drawdown": "Long Excess MDD",
        "long_excess_win_rate": "Long Excess Win",
        "turnover_rate": "Turnover",
    }.get(column, column)


def plot_factor_metric_matrix(metrics, output_base, title, subtitle="", theme=None, max_factors=12):
    theme = setup_theme(theme)
    metric_cols = [
        "pooled_rank_ic",
        "ic_mean",
        "icir",
        "long_short_annual_return",
        "long_short_sharpe",
        "long_excess_annual_return",
        "long_excess_sharpe",
        "long_excess_max_drawdown",
        "long_excess_win_rate",
        "turnover_rate",
    ]
    available = [col for col in metric_cols if col in metrics.columns]
    if not available:
        available = [col for col in metrics.columns if col != "factor"]
    view = metrics.copy()
    if "factor" in view.columns:
        sort_col = "long_short_sharpe" if "long_short_sharpe" in view.columns else available[0]
        view = view.sort_values(sort_col, key=lambda s: s.abs(), ascending=False).head(max_factors)
        view = view.set_index("factor")
    else:
        view = view.head(max_factors)
    view = view[available].astype(float)
    annotations = view.copy()
    for col in annotations.columns:
        annotations[col] = annotations[col].map(lambda value, c=col: _format_metric_value(c, value))

    scaled = view.copy()
    for col in scaled.columns:
        denom = scaled[col].abs().max()
        scaled[col] = scaled[col] / denom if denom and not pd.isna(denom) else 0.0
    scaled.index = [_clean_factor_name(x) for x in scaled.index]
    scaled.columns = [_metric_display_label(col) for col in scaled.columns]
    annotations.index = scaled.index
    annotations.columns = scaled.columns

    fig_w = max(13.5, 1.35 * len(scaled.columns) + 4)
    fig_h = max(6.8, 0.5 * len(scaled.index) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    cmap = sns.diverging_palette(350, 210, s=92, l=58, center="dark", as_cmap=True)
    sns.heatmap(
        scaled,
        ax=ax,
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        annot=annotations,
        fmt="",
        linewidths=0.55,
        linecolor=theme.background,
        cbar_kws={"shrink": 0.72, "label": "Column-normalized strength"},
        annot_kws={"fontsize": 8.2, "color": theme.text},
    )
    ax.collections[0].colorbar.ax.yaxis.label.set_color(theme.gray)
    ax.collections[0].colorbar.ax.tick_params(colors=theme.gray)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    _decorate(ax, title, subtitle, theme)
    save_figure(fig, output_base, theme)


def plot_institutional_heatmap(matrix, output_base, title, subtitle="", theme=None):
    theme = setup_theme(theme)
    matrix = matrix.copy()
    matrix.index = [_clean_factor_name(x) for x in matrix.index]
    matrix.columns = [_clean_factor_name(x) for x in matrix.columns]

    fig_w = max(10, 0.55 * len(matrix.columns) + 4)
    fig_h = max(8, 0.48 * len(matrix.index) + 3)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    cmap = sns.diverging_palette(350, 210, s=95, l=55, center="dark", as_cmap=True)
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.45,
        linecolor=theme.background,
        cbar_kws={"shrink": 0.72, "label": "Spearman correlation"},
    )
    ax.collections[0].colorbar.ax.yaxis.label.set_color(theme.gray)
    ax.collections[0].colorbar.ax.tick_params(colors=theme.gray)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    _decorate(ax, title, subtitle, theme)
    save_figure(fig, output_base, theme)


def plot_institutional_quantile_curves(quantiles, output_base, title, subtitle="", theme=None):
    theme = setup_theme(theme)
    fig, ax = plt.subplots(figsize=(12, 6.2))
    for idx, (factor, group) in enumerate(quantiles.groupby("factor")):
        view = group.sort_values("quantile")
        ax.plot(
            view["quantile"],
            view["mean_return"],
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            color=theme.palette[idx % len(theme.palette)],
            label=_clean_factor_name(factor),
        )
    ax.axhline(0, color=theme.gray, linewidth=1, alpha=0.65)
    ax.set_xlabel("Factor quantile, low to high", fontsize=10, color=theme.gray)
    ax.set_ylabel("Mean future return", fontsize=10, color=theme.gray)
    ax.legend(loc="best", frameon=False, ncol=2, fontsize=9)
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_color(theme.text)
    _decorate(ax, title, subtitle, theme)
    save_figure(fig, output_base, theme)


def plot_kpi_dashboard(metrics, selection, output_base, title, subtitle="", theme=None):
    theme = setup_theme(theme)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.26)
    fig.suptitle(title, x=0.06, y=0.98, ha="left", fontsize=21, fontweight="bold", color=theme.navy)
    fig.text(0.06, 0.94, subtitle, fontsize=11, color=theme.gray)

    axes = axes.flatten()
    metric_cols = [
        "profit_loss_ratio",
        "win_rate",
        "total_net_pnl" if "total_net_pnl" in metrics.columns else "total_pnl_points",
    ]
    metric_titles = ["Profit / Loss Ratio", "Win Rate", "Total Net PnL"]
    for ax, col, chart_title in zip(axes[:3], metric_cols, metric_titles):
        values = metrics.set_index("strategy")[col].astype(float)
        colors = [theme.blue, theme.gold]
        ax.bar(values.index, values.values, color=colors, width=0.48)
        for i, value in enumerate(values.values):
            label = f"{value:.2%}" if col == "win_rate" else f"{value:.2f}"
            ax.text(i, value, label, ha="center", va="bottom", fontsize=10, fontweight="bold", color=theme.text)
        ax.set_title(chart_title, loc="left", fontsize=12, fontweight="bold", color=theme.navy)
        ax.set_facecolor(theme.panel)
        ax.tick_params(colors=theme.gray)
        ax.grid(True, color=theme.light_gray, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(theme.light_gray)
        ax.spines["bottom"].set_color(theme.light_gray)

    top = selection.head(6).copy()
    axes[3].barh(np.arange(len(top)), top["selection_score"], color=theme.blue, alpha=0.9)
    axes[3].set_yticks(np.arange(len(top)))
    axes[3].set_yticklabels([_clean_factor_name(x) for x in top["factor"]], fontsize=8.5)
    axes[3].invert_yaxis()
    axes[3].set_title("Selected Factor Score", loc="left", fontsize=12, fontweight="bold", color=theme.navy)
    axes[3].set_facecolor(theme.panel)
    axes[3].tick_params(colors=theme.gray)
    axes[3].grid(True, color=theme.light_gray, alpha=0.75)
    axes[3].spines["top"].set_visible(False)
    axes[3].spines["right"].set_visible(False)
    axes[3].spines["left"].set_color(theme.light_gray)
    axes[3].spines["bottom"].set_color(theme.light_gray)
    save_figure(fig, output_base, theme)
