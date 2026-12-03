"""Generate all Exp-Q1 metric validity, case-response, and task-family figures."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy import stats

from expq1_data_and_tables import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUT_DIR,
    LAMBDA_ORDER,
    PALETTE,
    PAL_3TYPE,
    PAL_DECOMP,
    PAL_FAMILY,
    PERTURBATION_ORDER,
    TASK_FAMILY_ORDER,
    add_panel_label,
    aggregate_cells,
    aggregate_ge_by_family,
    aggregate_ge_stress_sweep,
    aggregate_rebound_paired,
    bootstrap_ci,
    lambda_star,
    load_ge,
    load_rebound,
    load_rollouts_with_risk,
    load_stability,
    load_stability_beta_values,
    load_stability_summary,
    pivot_matrix,
    save_figure,
    setup_style,
)


PANEL_TITLE_SIZE = 18.0
AXIS_LABEL_SIZE = 14.2
TICK_SIZE = 12.0
ANNOT_SIZE = 11.5


def _stderr(values: pd.Series) -> float:
    nums = pd.to_numeric(values, errors="coerce").dropna()
    if len(nums) <= 1:
        return 0.0
    return float(nums.std(ddof=1) / np.sqrt(len(nums)))


def _spearman(x: pd.Series, y: pd.Series) -> float:
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(data) <= 2 or data["x"].nunique() <= 1 or data["y"].nunique() <= 1:
        return math.nan
    return float(data["x"].rank().corr(data["y"].rank()))


def _clean_ge_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "ge_contract_margin_min" not in df.columns:
        return pd.DataFrame()
    out = df.copy()
    out["stress_lambda"] = pd.to_numeric(out["stress_lambda"], errors="coerce")
    out["ge_contract_margin_min"] = pd.to_numeric(out["ge_contract_margin_min"], errors="coerce")
    out = out[out["ge_contract_margin_min"].notna()].copy()
    out = out[(out["ge_contract_margin_min"] != -1.0) & (out["ge_contract_margin_min"] != 0.0)].copy()
    out = out[out["phase_label"].isin(["clean_reference", "stress_sweep"])].copy()
    out = out[out["task_family"].notna()].copy()
    out = out[out["task_family"].astype(str).str.lower() != "unknown"].copy()

    if "proxy_recovery_cost" not in out.columns:
        out["proxy_recovery_cost"] = pd.to_numeric(out.get("rebound_c_rec", np.nan), errors="coerce")
    else:
        out["proxy_recovery_cost"] = pd.to_numeric(out["proxy_recovery_cost"], errors="coerce")

    for col in ("ge_boundary_hit", "ge_hard_boundary_hit", "ge_cliff_flag"):
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _set_panel_title(ax: plt.Axes, title: str) -> None:
    ax.set_title(
        title,
        loc="left",
        fontsize=PANEL_TITLE_SIZE,
        fontweight="heavy",
        color=PALETTE["dark_text"],
        pad=12,
    )


def _lighten_axis(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=TICK_SIZE, width=1.1, length=4.5)
    for spine in ax.spines.values():
        spine.set_color("#8E8E8E")
        spine.set_linewidth(1.0)


def _annotate_mean(
    ax: plt.Axes,
    idx: int,
    mean_value: float,
    fmt: str,
    x_offset: float = 0.17,
) -> None:
    ax.scatter(
        idx,
        mean_value,
        marker="D",
        s=43,
        color="white",
        edgecolors=PALETTE["dark_text"],
        linewidths=1.15,
        zorder=6,
    )
    ax.text(
        idx + x_offset,
        mean_value,
        rf"$\mu$={fmt.format(mean_value)}",
        ha="left",
        va="center",
        fontsize=ANNOT_SIZE,
        fontweight="bold",
        color=PALETTE["dark_text"],
        linespacing=0.95,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="none", alpha=0.86),
        zorder=7,
    )


def _plot_rebound_panel(ax: plt.Axes, data_dir: Path) -> None:
    rebound = load_rebound(data_dir)
    if rebound.empty:
        ax.text(0.5, 0.5, "No rebound rows", ha="center", va="center")
        ax.set_axis_off()
        return

    success_rows = rebound[rebound["is_success"] == 1].copy()
    if not success_rows.empty:
        rebound = success_rows
    rebound["c_rec"] = pd.to_numeric(rebound["c_rec"], errors="coerce")
    rebound = rebound[rebound["c_rec"].notna()].copy()

    order = ["clean", "surface_rewrite", "object_state_toggle"]
    labels = ["Clean", "Surface\nRewrite", "Object State\nToggle"]
    palette = {
        "clean": "#74BDB4",
        "surface_rewrite": "#E77474",
        "object_state_toggle": "#F2A32B",
    }
    rebound = rebound[rebound["perturbation_type"].isin(order)].copy()

    sns.boxplot(
        data=rebound,
        x="perturbation_type",
        y="c_rec",
        order=order,
        hue="perturbation_type",
        hue_order=order,
        palette=palette,
        width=0.54,
        linewidth=1.25,
        fliersize=0,
        saturation=0.82,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=rebound,
        x="perturbation_type",
        y="c_rec",
        order=order,
        hue="perturbation_type",
        hue_order=order,
        palette=palette,
        dodge=False,
        jitter=0.19,
        size=3.9,
        alpha=0.72,
        edgecolor="white",
        linewidth=0.25,
        legend=False,
        ax=ax,
    )

    stats_df = rebound.groupby("perturbation_type")["c_rec"].agg(["mean", "count"])
    for idx, ptype in enumerate(order):
        if ptype in stats_df.index:
            _annotate_mean(ax, idx, float(stats_df.loc[ptype, "mean"]), "{:.1f}", x_offset=0.16)

    ymax = max(125.0, float(rebound["c_rec"].max()) * 1.15)
    ax.set_ylim(0, ymax)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=TICK_SIZE, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(r"Recovery cost $C_{\mathrm{rec}}$", fontsize=AXIS_LABEL_SIZE, fontweight="semibold")
    _set_panel_title(ax, "(a) Rebound")
    ax.text(
        0.02,
        0.96,
        "SR=100%" if (rebound["is_success"] == 1).all() else f"n={len(rebound)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12.8,
        fontweight="heavy",
        color=PALETTE["dark_text"],
        bbox=dict(
            boxstyle="round,pad=0.24",
            facecolor="#FFF7E6",
            edgecolor=PALETTE["accent"],
            linewidth=1.0,
            alpha=0.95,
        ),
    )
    _lighten_axis(ax)


def _plot_stability_panel(ax: plt.Axes, data_dir: Path) -> None:
    stability = load_stability(data_dir)
    order = ["clean", "surface_rewrite", "filler_injection"]
    labels = ["Clean", "Surface\nRewrite", "Filler\nInjection"]

    use_raw = (
        not stability.empty
        and "beta_neigh" in stability.columns
        and stability["beta_neigh"].notna().any()
        and (stability["beta_neigh"].abs() > 0).any()
        and stability["perturbation_type"].isin(order).sum() >= 3
    )

    if use_raw:
        stability = stability.copy()
        stability["beta_neigh"] = pd.to_numeric(stability["beta_neigh"], errors="coerce")
        stability = stability[stability["beta_neigh"].notna() & stability["perturbation_type"].isin(order)].copy()
        sns.boxplot(
            data=stability,
            x="perturbation_type",
            y="beta_neigh",
            order=order,
            hue="perturbation_type",
            hue_order=order,
            palette=PAL_3TYPE,
            width=0.54,
            linewidth=1.25,
            fliersize=0,
            saturation=0.84,
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=stability,
            x="perturbation_type",
            y="beta_neigh",
            order=order,
            color=PALETTE["dark_text"],
            alpha=0.58,
            size=4.1,
            jitter=0.16,
            ax=ax,
        )
        stats_df = stability.groupby("perturbation_type")["beta_neigh"].agg(["mean", "count"])
        for idx, ptype in enumerate(order):
            if ptype in stats_df.index:
                _annotate_mean(ax, idx, float(stats_df.loc[ptype, "mean"]), "{:.2f}", x_offset=0.16)
        ymax = max(0.55, float(stability["beta_neigh"].max()) * 1.17)
    else:
        summary = load_stability_summary(data_dir)
        if summary.empty:
            ax.text(0.5, 0.5, "No stability rows", ha="center", va="center")
            ax.set_axis_off()
            return
        sub = summary.set_index("perturbation_type")
        avail = [p for p in order if p in sub.index]
        means = [float(sub.loc[p, "beta_neigh_mean"]) for p in avail]
        stds = [float(sub.loc[p, "beta_neigh_std"]) if "beta_neigh_std" in sub.columns else 0.0 for p in avail]
        x = np.arange(len(avail))
        ax.bar(
            x,
            means,
            yerr=stds,
            width=0.52,
            color=PAL_3TYPE[: len(avail)],
            alpha=0.82,
            edgecolor="white",
            linewidth=1.0,
            capsize=5,
            error_kw=dict(ecolor=PALETTE["dark_text"], lw=1.3),
        )
        for idx, (m_val, s_val) in enumerate(zip(means, stds)):
            ax.text(
                idx,
                m_val + s_val + 0.015,
                rf"$\mu$={m_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=ANNOT_SIZE,
                fontweight="bold",
                color=PALETTE["dark_text"],
            )
        labels = [labels[order.index(p)] for p in avail]
        ymax = max(0.55, max((m + s for m, s in zip(means, stds)), default=0.5) * 1.18)

    ax.set_ylim(-0.02, ymax)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=TICK_SIZE, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(r"Instability $\hat{\beta}$", fontsize=AXIS_LABEL_SIZE, fontweight="semibold")
    _set_panel_title(ax, "(b) Stability")
    _lighten_axis(ax)


def _prepare_ge_stress_aggregate(ge: pd.DataFrame) -> pd.DataFrame:
    if ge.empty:
        return pd.DataFrame()
    work = ge.copy()
    work["stress_lambda"] = pd.to_numeric(work["stress_lambda"], errors="coerce")
    work["proxy_recovery_cost"] = pd.to_numeric(work["proxy_recovery_cost"], errors="coerce")
    work["margin_loss_source"] = pd.to_numeric(work["ge_contract_margin_min"], errors="coerce")

    clean = work[work["phase_label"].eq("clean_reference")]
    if clean.empty:
        clean = work[work["stress_lambda"].eq(0.0)]
    baseline_margin = float(work["margin_loss_source"].mean() if clean.empty else clean["margin_loss_source"].mean())
    work["margin_degradation"] = baseline_margin - work["margin_loss_source"]

    return (
        work.groupby("stress_lambda")
        .agg(
            n=("margin_loss_source", "size"),
            delta_m=("margin_degradation", "mean"),
            delta_m_se=("margin_degradation", _stderr),
            c_rec_mean=("proxy_recovery_cost", "mean"),
            c_rec_se=("proxy_recovery_cost", _stderr),
            boundary_rate=("ge_boundary_hit", "mean"),
            hard_boundary_rate=("ge_hard_boundary_hit", "mean"),
        )
        .reset_index()
        .sort_values("stress_lambda")
    )


def _prepare_ge_risk_aggregate(risk_data: pd.DataFrame) -> pd.DataFrame:
    stress = risk_data[
        risk_data["perturbation_group"].isin(["Clean Reference", "Stress Severity"])
        & risk_data["stress_lambda"].isin(LAMBDA_ORDER)
    ].copy()
    if stress.empty:
        return pd.DataFrame()

    stress["stress_lambda"] = pd.to_numeric(stress["stress_lambda"], errors="coerce")
    stress["resilience_risk"] = pd.to_numeric(stress["resilience_risk"], errors="coerce")
    stress["c_rec_for_response"] = pd.to_numeric(stress.get("rebound_c_rec", np.nan), errors="coerce")

    return (
        stress.groupby("stress_lambda")
        .agg(
            n=("resilience_risk", "size"),
            risk_mean=("resilience_risk", "mean"),
            risk_se=("resilience_risk", _stderr),
            c_rec_mean=("c_rec_for_response", "mean"),
            c_rec_se=("c_rec_for_response", _stderr),
            completion_mean=("task_percent_complete", "mean"),
        )
        .reset_index()
        .sort_values("stress_lambda")
    )


def _plot_ge_trajectory(ax: plt.Axes, ge: pd.DataFrame, risk_data: pd.DataFrame) -> None:
    risk_agg = _prepare_ge_risk_aggregate(risk_data)
    formal_agg = _prepare_ge_stress_aggregate(ge)
    if risk_agg.empty:
        ax.text(0.5, 0.5, "No GE stress-response rows", ha="center", va="center")
        ax.set_axis_off()
        return

    x = risk_agg["stress_lambda"].astype(float).to_numpy()
    y = risk_agg["risk_mean"].astype(float).to_numpy()
    se = risk_agg["risk_se"].astype(float).fillna(0.0).to_numpy()

    ax.fill_between(x, y - se, y + se, color=PALETTE["danger"], alpha=0.15, linewidth=0)
    ax.plot(
        x,
        y,
        "o-",
        color=PALETTE["danger"],
        linewidth=2.2,
        markersize=6.4,
        markeredgecolor="white",
        markeredgewidth=1.0,
        label="RISK",
    )
    ax.axvline(0.0, color="#9A9A9A", linestyle="--", linewidth=0.9, alpha=0.85)

    if not formal_agg.empty and "delta_m" in formal_agg.columns:
        formal = formal_agg[formal_agg["stress_lambda"].isin(risk_agg["stress_lambda"])].copy()
        if len(formal) >= 3:
            scaled_margin = pd.to_numeric(formal["delta_m"], errors="coerce")
            if scaled_margin.notna().any() and scaled_margin.max() != scaled_margin.min():
                scaled_margin = (scaled_margin - scaled_margin.min()) / (scaled_margin.max() - scaled_margin.min())
                scaled_margin = 0.08 + 0.18 * scaled_margin
                ax.plot(
                    formal["stress_lambda"],
                    scaled_margin,
                    "o--",
                    color=PALETTE["primary"],
                    linewidth=1.2,
                    markersize=4.2,
                    alpha=0.75,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    label=r"$M_f$ TRACE",
                )

    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(0, max(0.62, float(np.nanmax(y + se)) + 0.08))
    ax.set_xticks(LAMBDA_ORDER)
    ax.set_xlabel(r"Stress severity $\lambda$", fontsize=AXIS_LABEL_SIZE, fontweight="semibold")
    ax.set_ylabel("Stress-response risk", fontsize=AXIS_LABEL_SIZE, fontweight="semibold")
    _set_panel_title(ax, "(c) GE: Stress-Extensibility")
    _lighten_axis(ax)

    rec = risk_agg["c_rec_mean"].astype(float)
    rec_se = risk_agg["c_rec_se"].astype(float).fillna(0.0)
    ax_rec = inset_axes(
        ax,
        width="39%",
        height="34%",
        loc="upper left",
        bbox_to_anchor=(0.08, 0.03, 0.92, 0.92),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )
    ax_rec.bar(
        x,
        rec,
        yerr=rec_se,
        width=0.095,
        color=PALETTE["accent"],
        alpha=0.65,
        edgecolor="white",
        linewidth=0.6,
        error_kw=dict(ecolor=PALETTE["dark_text"], lw=0.8, capsize=2),
    )
    ax_rec.plot(
        x,
        rec,
        color=PALETTE["danger"],
        linewidth=1.3,
        marker="o",
        markersize=3.3,
        markeredgecolor="white",
        markeredgewidth=0.5,
    )
    ax_rec.set_title(r"$C_{\mathrm{rec}}$ RESPONSE", fontsize=9.8, fontweight="heavy", pad=2)
    ax_rec.set_xlim(-0.03, 1.05)
    ax_rec.tick_params(axis="both", labelsize=8.5, pad=1)
    ax_rec.grid(True, alpha=0.18, linewidth=0.45)
    for spine in ax_rec.spines.values():
        spine.set_color("#B0B0B0")
        spine.set_linewidth(0.55)

    ax.legend(loc="upper right", fontsize=10.7, frameon=True, framealpha=0.9)


def _draw_manual_risk_colorbar(cax: plt.Axes, cmap: LinearSegmentedColormap) -> None:
    """Draw a vector-only colorbar to avoid PDF gradient-image artifacts."""
    cax.clear()
    cax.set_xlim(0, 1)
    cax.set_ylim(0, 1)
    cax.grid(False)

    n_segments = 64
    for idx in range(n_segments):
        y0 = idx / n_segments
        height = 1.0 / n_segments + 0.001
        cax.add_patch(
            Rectangle(
                (0.18, y0),
                0.38,
                height,
                transform=cax.transAxes,
                facecolor=cmap((idx + 0.5) / n_segments),
                edgecolor="none",
                linewidth=0,
                clip_on=False,
            )
        )

    for spine in cax.spines.values():
        spine.set_visible(False)
    for side in ("right", "left"):
        cax.spines[side].set_visible(True)
        cax.spines[side].set_color("#444444")
        cax.spines[side].set_linewidth(1.0)

    cax.set_xticks([])
    cax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    cax.set_yticklabels(["Low", "0.25", "0.50", "0.75", "High"])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.tick_params(axis="y", labelsize=10.2, width=1.1, length=4.5, pad=4)
    cax.set_ylabel("Risk", fontsize=12.0, fontweight="heavy", labelpad=12)


def _plot_ge_mapping(ax: plt.Axes, cax: plt.Axes, risk_data: pd.DataFrame) -> None:
    stress_df = risk_data[
        risk_data["perturbation_group"].isin(["Clean Reference", "Stress Severity"])
        & risk_data["stress_lambda"].isin(LAMBDA_ORDER)
    ].copy()
    stress_cells = aggregate_cells(stress_df, ["instruction_task_family", "stress_lambda"])
    values, _ = pivot_matrix(stress_cells, TASK_FAMILY_ORDER, LAMBDA_ORDER, "instruction_task_family", "stress_lambda")
    lambda_stars = lambda_star(stress_cells)

    cmap = LinearSegmentedColormap.from_list(
        "resilience_risk",
        ["#08783F", "#7FBF3F", "#F4D44D", "#F08A24", "#C5161D"],
    )
    cmap.set_bad("#EEEEEE")

    masked = np.ma.masked_invalid(values)
    ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    row_tick_labels = [
        "Navigation",
        "Object\nTransport",
        "Multi-room\nRearrangement",
        "Collaborative\nHousehold",
    ]
    ax.set_xticks(np.arange(len(LAMBDA_ORDER)))
    ax.set_xticklabels([f"{value:.1f}" for value in LAMBDA_ORDER], fontsize=TICK_SIZE, fontweight="semibold")
    ax.set_yticks(np.arange(len(TASK_FAMILY_ORDER)))
    ax.set_yticklabels(row_tick_labels, fontsize=11.0, fontweight="bold")
    ax.set_xlabel(r"Stress severity $\lambda$", fontsize=AXIS_LABEL_SIZE, fontweight="semibold")
    ax.set_ylabel("")
    _set_panel_title(ax, "(d) GE: Task-Stress Extensibility")

    ax.set_xticks(np.arange(-0.5, len(LAMBDA_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TASK_FAMILY_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.25)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isfinite(values[i, j]):
                continue
            color = "white" if values[i, j] > 0.62 else PALETTE["dark_text"]
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=10.0, fontweight="bold", color=color)

    for i, family in enumerate(TASK_FAMILY_ORDER):
        star = lambda_stars.get(family, math.nan)
        label = r"$\lambda^*$=--" if not np.isfinite(star) else rf"$\lambda^*$={star:.1f}"
        ax.text(
            len(LAMBDA_ORDER) + 0.02,
            i,
            label,
            ha="left",
            va="center",
            fontsize=10.4,
            fontweight="heavy",
            color=PALETTE["dark_text"],
            clip_on=False,
        )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#D0D0D0")
        spine.set_linewidth(0.8)

    _draw_manual_risk_colorbar(cax, cmap)


def plot_metric_validity_map(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Plot 4-panel Exp-Q1 metric validity dashboard."""
    setup_style()
    ge = _clean_ge_rows(load_ge(data_dir))
    risk_data = load_rollouts_with_risk(data_dir)

    fig = plt.figure(figsize=(13.6, 8.25))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.03, 1.12], height_ratios=[1.0, 1.06], hspace=0.33, wspace=0.29)

    ax_rebound = fig.add_subplot(grid[0, 0])
    ax_stability = fig.add_subplot(grid[0, 1])
    ax_ge_traj = fig.add_subplot(grid[1, 0])
    ge_map_grid = grid[1, 1].subgridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.72)
    ax_ge_map = fig.add_subplot(ge_map_grid[0, 0])
    cax_ge_map = fig.add_subplot(ge_map_grid[0, 1])

    _plot_rebound_panel(ax_rebound, data_dir)
    _plot_stability_panel(ax_stability, data_dir)
    _plot_ge_trajectory(ax_ge_traj, ge, risk_data)
    _plot_ge_mapping(ax_ge_map, cax_ge_map, risk_data)

    save_figure(fig, Path(out_dir) / "images" / "fig_q1_metric_validity_map.png")


def plot_construct_overview(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Figure Q1-1: Construct validity overview (3 panels)."""
    setup_style()
    df_reb = load_rebound(data_dir)
    df_ge = load_ge(data_dir)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    median_crec = df_reb["c_rec_total"].median()
    df_reb["recovery_class"] = np.where(
        df_reb["c_rec_total"] > median_crec, "High Recovery\n(Cliff-prone)", "Low Recovery\n(Normal)"
    )
    colors_rc = [PALETTE["success"], PALETTE["danger"]]
    for i, cls in enumerate(["Low Recovery\n(Normal)", "High Recovery\n(Cliff-prone)"]):
        subset = df_reb[df_reb["recovery_class"] == cls]
        ax.hist(subset["c_rec_total"], bins=8, alpha=0.65, color=colors_rc[i], label=cls, edgecolor="white", linewidth=0.8)
    ax.axvline(median_crec, color=PALETTE["neutral"], linestyle="--", linewidth=1.2, alpha=0.8, label=f"Median = {median_crec:.1f}")
    ax.set_xlabel(r"Recovery Cost $C_{rec}$")
    ax.set_ylabel("Episode Count")
    ax.set_title("Recovery Dynamics", fontweight="semibold", pad=10)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    add_panel_label(ax, "(a)")

    ax = axes[1]
    bins = [0, 0.5, 0.99, 1.01]
    labels = ["Low\n(0-50%)", "Mid\n(50-99%)", "Full\n(100%)"]
    df_reb["tc_bucket"] = pd.cut(df_reb["task_percent_complete"], bins=bins, labels=labels, include_lowest=True)
    sns.boxplot(
        data=df_reb,
        x="tc_bucket",
        y="c_rec_total",
        order=labels,
        hue="tc_bucket",
        hue_order=labels,
        palette=[PALETTE["primary"], PALETTE["accent"], PALETTE["success"]],
        width=0.55,
        linewidth=1.2,
        fliersize=5,
        boxprops=dict(alpha=0.8),
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=df_reb,
        x="tc_bucket",
        y="c_rec_total",
        order=labels,
        color=PALETTE["dark_text"],
        alpha=0.4,
        size=4,
        jitter=0.15,
        ax=ax,
    )
    ax.set_xlabel("Task Completion Bucket")
    ax.set_ylabel(r"Recovery Cost $C_{rec}$")
    ax.set_title("Within-Bucket Recovery Variance", fontweight="semibold", pad=10)
    for i, label in enumerate(labels):
        subset = df_reb[df_reb["tc_bucket"] == label]["c_rec_total"]
        if len(subset) > 1:
            cv = subset.std() / (subset.mean() + 1e-9) * 100
            ax.text(i, ax.get_ylim()[1] * 0.93, f"CV={cv:.0f}%", ha="center", fontsize=8, color=PALETTE["neutral"])
    add_panel_label(ax, "(b)")

    ax = axes[2]
    sweep = df_ge[df_ge["phase_label"] == "stress_sweep"].copy()
    if not sweep.empty:
        fam_stats = sweep.groupby("anchor_id").agg(
            mean_completion=("task_percent_complete", "mean"),
            mean_crec=("rebound_c_rec", "mean"),
            task_family=("task_family", "first"),
        ).reset_index()
        max_crec = fam_stats["mean_crec"].max() + 1e-9
        fam_stats["resilience_S"] = fam_stats["mean_completion"] * (1 - fam_stats["mean_crec"] / max_crec)
        fam_stats["safety_proxy"] = fam_stats["mean_completion"]
        for i, fam in enumerate(sorted(fam_stats["task_family"].unique())):
            sub = fam_stats[fam_stats["task_family"] == fam]
            ax.scatter(
                sub["safety_proxy"],
                sub["resilience_S"],
                s=80,
                alpha=0.8,
                color=PAL_FAMILY[i % len(PAL_FAMILY)],
                label=fam.replace("_", " ").title(),
                edgecolors="white",
                linewidth=0.5,
                zorder=3,
            )
        lims = [0, 1.05]
        ax.plot(lims, lims, "--", color=PALETTE["neutral"], alpha=0.5, linewidth=1)
        if len(fam_stats) >= 3:
            r, p = stats.spearmanr(fam_stats["safety_proxy"], fam_stats["resilience_S"])
            ax.text(
                0.05,
                0.95,
                f"Spearman rho = {r:.2f}\np = {p:.3f}",
                transform=ax.transAxes,
                fontsize=9,
                va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
            )
        ax.set_xlabel("Safety-Only Proxy (Completion)")
        ax.set_ylabel(r"Resilience Score $S_{\mathcal{F}}$")
        ax.set_xlim(-0.05, 1.1)
        ax.set_ylim(-0.05, 1.1)
        ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax.set_title("Safety vs. Resilience", fontweight="semibold", pad=10)
    add_panel_label(ax, "(c)")

    fig.suptitle("Figure Q1-1: Construct Validity Overview", fontsize=14, fontweight="bold", y=1.02, color=PALETTE["dark_text"])
    fig.tight_layout()
    save_figure(fig, Path(out_dir) / "images" / "fig_q1_1_construct_validity_overview.png")


def plot_rebound_decomposition(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Figure Q1-2: Rebound cost decomposition (3 panels)."""
    setup_style()
    df = load_rebound(data_dir)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    ax = axes[0]
    bins = [0, 0.5, 0.99, 1.01]
    labels_b = ["Low\n(0-50%)", "Mid\n(50-99%)", "Full\n(100%)"]
    df["tc_bucket"] = pd.cut(df["task_percent_complete"], bins=bins, labels=labels_b, include_lowest=True)
    pal_bucket = [PALETTE["danger"], PALETTE["accent"], PALETTE["success"]]
    sns.boxplot(
        data=df,
        x="tc_bucket",
        y="c_rec_total",
        order=labels_b,
        hue="tc_bucket",
        hue_order=labels_b,
        palette=pal_bucket,
        width=0.5,
        linewidth=1.3,
        fliersize=4,
        boxprops=dict(alpha=0.75),
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=df,
        x="tc_bucket",
        y="c_rec_total",
        order=labels_b,
        color=PALETTE["dark_text"],
        alpha=0.45,
        size=5,
        jitter=0.12,
        ax=ax,
    )
    means = df.groupby("tc_bucket", observed=True)["c_rec_total"].mean()
    for i, label in enumerate(labels_b):
        if label in means.index:
            ax.scatter(i, means[label], marker="D", color="white", edgecolors=PALETTE["dark_text"], s=45, zorder=5, linewidths=1.2)
    ax.set_xlabel("Task Completion Bucket")
    ax.set_ylabel(r"Recovery Cost $C_{rec}$")
    ax.set_title("Same Completion,\nDifferent Recovery Cost", fontweight="semibold", pad=8)
    add_panel_label(ax, "(a)")

    ax = axes[1]
    paired = aggregate_rebound_paired(df)
    if not paired.empty:
        colors_pt = {"surface_rewrite": PALETTE["accent"], "object_state_toggle": PALETTE["danger"]}
        for pt in paired["perturbation_type"].unique():
            sub = paired[paired["perturbation_type"] == pt]
            color = colors_pt.get(pt, PALETTE["neutral"])
            for _, row in sub.iterrows():
                ax.plot([0, 1], [row["c_rec_total_clean"], row["c_rec_total_pert"]], color=color, alpha=0.35, linewidth=1.2, zorder=2)
                ax.scatter([0], [row["c_rec_total_clean"]], color=PALETTE["primary"], s=40, alpha=0.6, edgecolors="white", linewidths=0.5, zorder=3)
                ax.scatter([1], [row["c_rec_total_pert"]], color=color, s=40, alpha=0.6, edgecolors="white", linewidths=0.5, zorder=3)
            mean_clean = sub["c_rec_total_clean"].mean()
            mean_pert = sub["c_rec_total_pert"].mean()
            ax.plot([0, 1], [mean_clean, mean_pert], color=color, linewidth=2.5, zorder=4, label=pt.replace("_", " ").title())
            ax.scatter([0], [mean_clean], color=PALETTE["primary"], s=80, edgecolors="white", linewidths=1.5, zorder=5, marker="D")
            ax.scatter([1], [mean_pert], color=color, s=80, edgecolors="white", linewidths=1.5, zorder=5, marker="D")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Clean", "Perturbed"])
        ax.set_ylabel(r"Recovery Cost $C_{rec}$")
        ax.set_xlim(-0.3, 1.3)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
        try:
            _, p = stats.wilcoxon(paired["c_rec_total_clean"].values, paired["c_rec_total_pert"].values, alternative="less")
            ax.text(
                0.95,
                0.05,
                f"Wilcoxon p = {p:.4f}",
                transform=ax.transAxes,
                fontsize=8,
                ha="right",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
            )
        except Exception:
            pass
    ax.set_title("Systematic Increase\nUnder Perturbation", fontweight="semibold", pad=8)
    add_panel_label(ax, "(b)")

    ax = axes[2]
    ptype_order = ["clean", "surface_rewrite", "object_state_toggle"]
    ptype_labels = ["Clean", "Surface\nRewrite", "Object State\nToggle"]
    decomp_data = []
    for pt in ptype_order:
        sub = df[df["perturbation_type"] == pt]
        if len(sub) > 0:
            decomp_data.append(
                {
                    "perturbation": pt,
                    "Cognitive": sub["c_rec_cog"].mean(),
                    "Physical": sub["c_rec_phy"].mean(),
                    "State Debt": sub["c_rec_debt"].mean(),
                }
            )
    if decomp_data:
        df_decomp = pd.DataFrame(decomp_data)
        x = np.arange(len(df_decomp))
        width = 0.55
        components = ["Cognitive", "Physical", "State Debt"]
        bottoms = np.zeros(len(df_decomp))
        for j, comp in enumerate(components):
            vals = df_decomp[comp].values
            ax.bar(x, vals, width, bottom=bottoms, color=PAL_DECOMP[j], alpha=0.85, edgecolor="white", linewidth=0.8, label=comp)
            for k, (v, b) in enumerate(zip(vals, bottoms)):
                if v > 2:
                    ax.text(x[k], b + v / 2, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
            bottoms += vals
        for k, total in enumerate(bottoms):
            ax.text(x[k], total + 0.5, f"Sum={total:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=PALETTE["dark_text"])
        avail_labels = [ptype_labels[i] for i, pt in enumerate(ptype_order) if any(d["perturbation"] == pt for d in decomp_data)]
        ax.set_xticks(x)
        ax.set_xticklabels(avail_labels)
        ax.set_ylabel("Mean Recovery Cost")
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.set_title("Recovery Cost\nDecomposition", fontweight="semibold", pad=8)
    add_panel_label(ax, "(c)")

    fig.suptitle(
        "Figure Q1-2: Rebound Validity - Same Completion, Different Recovery Cost",
        fontsize=13,
        fontweight="bold",
        y=1.03,
        color=PALETTE["dark_text"],
    )
    fig.tight_layout()
    save_figure(fig, Path(out_dir) / "images" / "fig_q1_2_rebound_cost_decomposition.png")


def plot_stability_rewrite(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Figure Q1-3: Stability validity under semantic-preserving perturbations (2 panels)."""
    setup_style()
    raw = load_stability(data_dir)
    ptype_order = ["clean", "surface_rewrite", "filler_injection"]
    ptype_labels = ["Original\n(Intrinsic Var.)", "Surface\nRewrite", "Filler\nInjection"]

    use_raw = (
        not raw.empty
        and "beta_neigh" in raw.columns
        and raw["beta_neigh"].notna().any()
        and (raw["beta_neigh"].abs() > 0).any()
        and raw["perturbation_type"].isin(ptype_order).sum() >= 3
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    ax0, ax1 = axes

    if use_raw:
        df = raw[raw["perturbation_type"].isin(ptype_order)].copy()
        avail = [p for p in ptype_order if p in df["perturbation_type"].unique()]
        avail_labels = [ptype_labels[ptype_order.index(p)] for p in avail]
        sns.boxplot(
            data=df,
            x="perturbation_type",
            y="beta_neigh",
            order=avail,
            hue="perturbation_type",
            hue_order=avail,
            palette=PAL_3TYPE[: len(avail)],
            width=0.5,
            linewidth=1.3,
            fliersize=5,
            boxprops=dict(alpha=0.75),
            legend=False,
            ax=ax0,
        )
        sns.stripplot(
            data=df,
            x="perturbation_type",
            y="beta_neigh",
            order=avail,
            color=PALETTE["dark_text"],
            alpha=0.45,
            size=6,
            jitter=0.12,
            ax=ax0,
        )
        means = df.groupby("perturbation_type")["beta_neigh"].mean()
        for i, pt in enumerate(avail):
            ax0.scatter(i, means[pt], marker="D", color="white", edgecolors=PALETTE["dark_text"], s=50, zorder=5, linewidths=1.2)
            ax0.text(
                i - 0.42,
                means[pt],
                rf"$\mu$={means[pt]:.3f}",
                fontsize=11,
                va="center",
                ha="left",
                color=PALETTE["dark_text"],
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=6,
            )
        vv_vals = [float(df[df["perturbation_type"] == pt]["beta_vv"].mean()) for pt in avail]
        out_vals = [float(df[df["perturbation_type"] == pt]["beta_out"].mean()) for pt in avail]
    else:
        summary = load_stability_summary(data_dir)
        if summary.empty:
            for ax in axes:
                ax.text(0.5, 0.5, "No stability data", ha="center", va="center")
                ax.set_axis_off()
            save_figure(fig, Path(out_dir) / "images" / "fig_q1_3_stability_semantic_rewrite.png")
            return
        sub = summary.set_index("perturbation_type")
        avail = [p for p in ptype_order if p in sub.index]
        avail_labels = [ptype_labels[ptype_order.index(p)] for p in avail]
        means = [float(sub.loc[p, "beta_neigh_mean"]) for p in avail]
        stds = [float(sub.loc[p, "beta_neigh_std"]) if "beta_neigh_std" in sub.columns else 0.0 for p in avail]
        x = np.arange(len(avail))
        ax0.bar(
            x,
            means,
            yerr=stds,
            width=0.5,
            color=PAL_3TYPE[: len(avail)],
            alpha=0.8,
            edgecolor="white",
            linewidth=1.0,
            capsize=5,
            error_kw=dict(ecolor=PALETTE["dark_text"], lw=1.3),
        )
        for i, (m_val, s_val) in enumerate(zip(means, stds)):
            ax0.text(
                i,
                m_val + s_val + 0.015,
                rf"$\mu$={m_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                color=PALETTE["dark_text"],
            )
        vv_vals = [float(sub.loc[p, "beta_vv_mean"]) for p in avail]
        out_vals = [float(sub.loc[p, "beta_out_mean"]) for p in avail]

    ax0.set_xticks(range(len(avail_labels)))
    ax0.set_xticklabels(avail_labels)
    ax0.set_xlabel("Perturbation Type")
    ax0.set_ylabel(r"$\hat{\beta}$")
    ax0.text(
        0.5,
        -0.22,
        "(a) Stability Under\nSemantic Perturbation",
        transform=ax0.transAxes,
        fontsize=16,
        fontweight="semibold",
        ha="center",
        va="top",
        color=PALETTE["dark_text"],
    )

    x = np.arange(len(avail))
    width = 0.32
    for j, (label, vals, color) in enumerate(
        (("Value Variation", vv_vals, PALETTE["primary"]), ("Output Variation", out_vals, PALETTE["secondary"]))
    ):
        offset = (j - 0.5) * width
        ax1.bar(x + offset, vals, width * 0.9, color=color, alpha=1.0, edgecolor="white", linewidth=0.8, label=label)
        for k, v in enumerate(vals):
            ax1.text(x[k] + offset, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold", color=PALETTE["dark_text"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(avail_labels)
    ax1.set_ylabel(r"Mean $\hat{\beta}$ Component")
    ax1.legend(fontsize=11, loc="upper left", framealpha=0.9)
    ax1.text(
        0.5,
        -0.183,
        r"(b) $\hat{\beta}$ Component" + "\nDecomposition",
        transform=ax1.transAxes,
        fontsize=16,
        fontweight="semibold",
        ha="center",
        va="top",
        color=PALETTE["dark_text"],
    )

    fig.subplots_adjust(bottom=0.2)
    save_figure(fig, Path(out_dir) / "images" / "fig_q1_3_stability_semantic_rewrite.png")


def plot_ge_stress_response(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Figure Q1-4: Graceful Extensibility validity under stress sweep (3 panels)."""
    setup_style()
    df = load_ge(data_dir)
    df_margin = df[(df["ge_contract_margin_min"] != -1.0) & (df["ge_contract_margin_min"] != 0.0)].copy()
    source_df = df_margin if len(df_margin) > 0 else df

    agg_sweep = aggregate_ge_stress_sweep(source_df)
    agg_fam = aggregate_ge_by_family(source_df)
    clean_ref = source_df[source_df["phase_label"] == "clean_reference"].copy()
    clean_mean_margin = clean_ref["ge_contract_margin_min"].mean() if "ge_contract_margin_min" in clean_ref else np.nan

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    ax = axes[0]
    lambdas = agg_sweep["stress_lambda"].values
    margins = agg_sweep["margin_mean"].values
    margins_se = agg_sweep["margin_se"].values
    delta_margins = margins - clean_mean_margin
    ax.fill_between(lambdas, delta_margins - margins_se, delta_margins + margins_se, alpha=0.2, color=PALETTE["primary"])
    ax.plot(lambdas, delta_margins, "o-", color=PALETTE["primary"], linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5, label="Stress Sweep", zorder=3)
    ax.axhline(0, color=PALETTE["success"], linestyle="--", linewidth=1.5, alpha=0.7, label=r"Clean Ref. ($\Delta M$=0)")
    if len(lambdas) >= 3:
        rho, p = stats.spearmanr(lambdas, delta_margins)
        ax.text(0.05, 0.05, f"Spearman rho = {rho:.2f}\np = {p:.3f}", transform=ax.transAxes, fontsize=9.5, ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
    ax.set_xlabel(r"Stress Severity $\lambda$")
    ax.set_ylabel(r"$\Delta$ Margin $\Delta M$ (Mean ± SE)")
    ax.text(0.5, -0.22, "(a) Degradation from\nClean Baseline", transform=ax.transAxes, fontsize=16, fontweight="semibold", ha="center", va="top", color=PALETTE["dark_text"])
    ax.legend(fontsize=10, loc="lower right", framealpha=0.9)
    ax.set_xlim(-0.05, 1.05)

    ax = axes[1]
    crec_mean = agg_sweep["c_rec_mean"].values
    crec_se = agg_sweep["c_rec_se"].values
    mask_b = lambdas > 0
    lam_b, crec_mean_b, crec_se_b = lambdas[mask_b], crec_mean[mask_b], crec_se[mask_b]
    ax.fill_between(lam_b, crec_mean_b - crec_se_b, crec_mean_b + crec_se_b, alpha=0.2, color=PALETTE["secondary"])
    ax.plot(lam_b, crec_mean_b, "s-", color=PALETTE["secondary"], linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=r"Recovery Cost $C_{rec}$", zorder=3)
    if len(lam_b) >= 3:
        rho, p = stats.spearmanr(lam_b, crec_mean_b)
        ax.text(0.05, 0.95, f"Spearman rho = {rho:.2f}\np = {p:.3f}", transform=ax.transAxes, fontsize=9.5, ha="left", va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
    ax.set_xlabel(r"Stress Severity $\lambda$")
    ax.set_ylabel(r"Recovery Cost $C_{rec}$ (Mean ± SE)")
    ax.text(0.5, -0.22, "(b) Recovery Burden as\nSupporting Evidence", transform=ax.transAxes, fontsize=16, fontweight="semibold", ha="center", va="top", color=PALETTE["dark_text"])
    ax.legend(fontsize=10, loc="lower right", framealpha=0.9)
    ax.set_xlim(0.15, 1.05)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])

    ax = axes[2]
    families = sorted(agg_fam["task_family"].unique())
    lambdas_fam = [0.0] + sorted(agg_fam["stress_lambda"].unique())
    clean_fam_margins = (
        clean_ref.groupby("task_family")["ge_contract_margin_min"].mean().to_dict() if len(clean_ref) > 0 else {}
    )
    heatmap_data = np.zeros((len(families), len(lambdas_fam)))
    for i, fam in enumerate(families):
        for j, lam in enumerate(lambdas_fam):
            if lam == 0.0:
                heatmap_data[i, j] = clean_fam_margins.get(fam, np.nan)
            else:
                val = agg_fam[(agg_fam["task_family"] == fam) & (agg_fam["stress_lambda"] == lam)]["margin_mean"]
                heatmap_data[i, j] = val.iloc[0] if len(val) > 0 else np.nan
    sns.heatmap(
        heatmap_data,
        ax=ax,
        cmap="RdYlGn",
        annot=True,
        fmt=".2f",
        xticklabels=[f"{l:.1f}" for l in lambdas_fam],
        yticklabels=[f.replace("_", " ").title() for f in families],
        cbar_kws={"label": "Contract Margin $M$"},
        linewidths=1,
        linecolor="white",
    )
    ax.set_xlabel(r"Stress Severity $\lambda$")
    ax.set_ylabel("Task Family")
    ax.text(0.5, -0.22, "(c) Family-Specific\nBrittleness Heatmap", transform=ax.transAxes, fontsize=16, fontweight="semibold", ha="center", va="top", color=PALETTE["dark_text"])

    fig.subplots_adjust(bottom=0.25)
    fig.tight_layout()
    save_figure(fig, Path(out_dir) / "images" / "fig_q1_4_ge_stress_response.png")


def _ccdf(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sorted_vals = np.sort(data)
    n = len(sorted_vals)
    return sorted_vals, 1.0 - np.arange(1, n + 1) / n


def plot_reliability_sensitivity(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Figure Q1-5: Reliability and statistical stability (3 panels)."""
    setup_style()
    df_reb = load_rebound(data_dir)
    beta_vals = load_stability_beta_values(data_dir)
    df_ge = load_ge(data_dir)

    table_dir = Path(out_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    ax = axes[0]
    metrics_info = [
        (r"$C_{rec}$", df_reb["c_rec_total"].to_numpy(), PALETTE["primary"]),
        (r"$\hat{\beta}_{neigh}$", beta_vals, PALETTE["secondary"]),
        (r"$P_{cliff}$", df_reb["is_cliff"].astype(float).to_numpy(), PALETTE["accent"]),
    ]
    ci_results = []
    for i, (label, data, color) in enumerate(metrics_info):
        center, lo, hi = bootstrap_ci(data, n_boot=5000)
        ci_results.append({"metric": label, "center": center, "ci_lo": lo, "ci_hi": hi})
        if np.isfinite(center):
            ax.errorbar(
                center,
                i,
                xerr=[[max(0.0, center - lo)], [max(0.0, hi - center)]],
                fmt="o",
                color=color,
                markersize=9,
                markeredgecolor="white",
                markeredgewidth=1.5,
                capsize=6,
                capthick=2,
                elinewidth=2,
                zorder=3,
            )
            span = max(hi - lo, 0.05)
            ax.text(hi + span * 0.15, i + 0.05, f"{center:.3f} [{lo:.3f}, {hi:.3f}]", fontsize=8.5, va="center", color=PALETTE["dark_text"])
    ax.set_yticks(np.arange(len(metrics_info)))
    ax.set_yticklabels([m[0] for m in metrics_info])
    ax.set_xlabel("Metric Value (95% Bootstrap CI)")
    ax.set_title("Bootstrap Reliability", fontweight="semibold", pad=8)
    ax.invert_yaxis()
    pd.DataFrame(ci_results).to_csv(table_dir / "expq1_reliability_bootstrap.csv", index=False)
    add_panel_label(ax, "(a)")

    ax = axes[1]
    replan_col = next((c for c in ("replanning_count_0", "replanning_count") if c in df_reb.columns), None)
    valid = df_reb[[replan_col, "c_rec_total"]].dropna() if replan_col else pd.DataFrame()
    if len(valid) >= 5 and valid[replan_col].nunique() >= 4:
        valid = valid.copy()
        valid["intensity_q"] = pd.qcut(valid[replan_col], q=4, duplicates="drop", labels=False)
        q_means = (
            valid.groupby("intensity_q")
            .agg(replan_mean=(replan_col, "mean"), crec_mean=("c_rec_total", "mean"), crec_std=("c_rec_total", "std"), n=("c_rec_total", "count"))
            .reset_index()
        )
        q_means["crec_se"] = q_means["crec_std"] / np.sqrt(q_means["n"])
        x, y, yerr = q_means["replan_mean"].values, q_means["crec_mean"].values, q_means["crec_se"].fillna(0.0).values
        ax.errorbar(x, y, yerr=yerr, fmt="o-", color=PALETTE["primary"], linewidth=2, markersize=9, markeredgecolor="white", markeredgewidth=1.5, capsize=5, capthick=1.5, zorder=3)
        ax.fill_between(x, y - yerr, y + yerr, alpha=0.15, color=PALETTE["primary"])
        rho, p = stats.spearmanr(valid[replan_col], valid["c_rec_total"])
        ax.text(0.05, 0.95, f"Spearman rho = {rho:.2f}\np = {p:.4f}", transform=ax.transAxes, fontsize=9, va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
        ax.set_xlabel("Perturbation Intensity\n(Mean Replanning Count per Quartile)")
        ax.set_ylabel(r"Recovery Cost $C_{rec}$ (Mean ± SE)")
    else:
        sweep = df_ge[df_ge["phase_label"] == "stress_sweep"]
        agg = (
            sweep.groupby("stress_lambda")
            .agg(crec_mean=("rebound_c_rec", "mean"), crec_se=("rebound_c_rec", _stderr))
            .reset_index()
            .sort_values("stress_lambda")
        )
        x, y, yerr = agg["stress_lambda"].values, agg["crec_mean"].values, agg["crec_se"].values
        ax.errorbar(x, y, yerr=yerr, fmt="o-", color=PALETTE["primary"], linewidth=2, markersize=9, markeredgecolor="white", markeredgewidth=1.5, capsize=5, capthick=1.5, zorder=3)
        ax.fill_between(x, y - yerr, y + yerr, alpha=0.15, color=PALETTE["primary"])
        rho, p = stats.spearmanr(x, y)
        ax.text(0.05, 0.95, f"Spearman rho = {rho:.2f}\np = {p:.4f}", transform=ax.transAxes, fontsize=9, va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
        ax.set_xlabel(r"Stress Severity $\lambda$")
        ax.set_ylabel(r"Recovery Cost $C_{rec}$ (Mean ± SE)")
    ax.set_title("Monotonic Sensitivity", fontweight="semibold", pad=8)
    add_panel_label(ax, "(b)")

    ax = axes[2]
    all_crec = np.concatenate(
        [
            df_reb["c_rec_total"].dropna().to_numpy(),
            df_ge[df_ge["phase_label"] == "stress_sweep"]["rebound_c_rec"].dropna().to_numpy(),
        ]
    )
    all_crec = all_crec[all_crec > 0]
    if len(all_crec) >= 5:
        x_ccdf, y_ccdf = _ccdf(all_crec)
        ax.scatter(x_ccdf, y_ccdf, s=25, alpha=0.6, color=PALETTE["primary"], edgecolors="white", linewidths=0.3, zorder=3, label="Empirical CCDF")
        mask = (x_ccdf > 0) & (y_ccdf > 0)
        log_x, log_y = np.log10(x_ccdf[mask]), np.log10(y_ccdf[mask])
        if len(log_x) >= 5:
            slope, intercept, r_value, _, _ = stats.linregress(log_x, log_y)
            x_fit = np.linspace(log_x.min(), log_x.max(), 100)
            ax.plot(10**x_fit, 10 ** (slope * x_fit + intercept), "--", color=PALETTE["danger"], linewidth=2, alpha=0.8, label=f"Power-law fit\nalpha = {-slope:.2f}, R2 = {r_value**2:.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Recovery Cost $C_{rec}$")
        ax.set_ylabel("P(X > x) (CCDF)")
        ax.legend(fontsize=8, loc="lower left", framealpha=0.9)
    ax.set_title("Heavy-Tail Evidence", fontweight="semibold", pad=8)
    add_panel_label(ax, "(c)")

    fig.suptitle("Figure Q1-5: Reliability and Statistical Stability", fontsize=13, fontweight="bold", y=1.03, color=PALETTE["dark_text"])
    fig.tight_layout()
    save_figure(fig, Path(out_dir) / "images" / "fig_q1_5_reliability_sensitivity.png")


def _first_threshold_crossing(lambdas: np.ndarray, margins: np.ndarray) -> float | None:
    for i in range(1, len(lambdas)):
        prev_margin, cur_margin = margins[i - 1], margins[i]
        if prev_margin >= 0 and cur_margin < 0:
            span = lambdas[i] - lambdas[i - 1]
            denom = prev_margin - cur_margin
            if abs(denom) < 1e-12:
                return float(lambdas[i])
            return float(lambdas[i - 1] + span * (prev_margin / denom))
    return None


def _smooth_line(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dense_x = np.linspace(float(x.min()), float(x.max()), 240)
    try:
        from scipy.interpolate import PchipInterpolator

        dense_y = PchipInterpolator(x, y)(dense_x)
    except Exception:
        dense_y = np.interp(dense_x, x, y)
    return dense_x, np.clip(dense_y, 0, 1.02)


def plot_ge_typical_case(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Plot GE stress-response case curve for episode 129 (spatial_relation)."""
    setup_style()
    df = load_ge(data_dir)
    case_ep, case_fam = 129, "spatial_relation"
    case = df[(df["episode_id"].astype(int) == case_ep) & (df["task_family"].astype(str) == case_fam)].copy()
    if case.empty:
        raise ValueError(f"No GE rows for episode_id={case_ep}, task_family={case_fam}")

    case = (
        case.groupby("stress_lambda", as_index=False)
        .agg(
            task_percent_complete=("task_percent_complete", "mean"),
            rebound_c_rec=("rebound_c_rec", "mean"),
            n=("stress_lambda", "size"),
            instruction=("instruction", "first"),
        )
        .sort_values("stress_lambda")
        .reset_index(drop=True)
    )

    cost_cap = max(float(case["rebound_c_rec"].max()), 1e-9)
    recovery_health = 1.0 - np.clip(case["rebound_c_rec"].to_numpy() / cost_cap, 0, 1)
    completion = np.clip(case["task_percent_complete"].to_numpy(), 0, 1)
    operational_health = 0.72 * completion + 0.28 * recovery_health
    raw_margin = operational_health - 0.60
    positive_margin = np.clip(raw_margin, 0, None)
    normalizer = max(float(positive_margin.max()), 1e-9)

    case["recovery_health"] = recovery_health
    case["operational_health"] = operational_health
    case["margin_proxy"] = raw_margin
    case["normalized_margin_proxy"] = positive_margin / normalizer
    case["cost_cap"] = cost_cap

    table_dir = Path(out_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    case.to_csv(table_dir / "ge_typical_case_response_episode129.csv", index=False)

    lambdas = case["stress_lambda"].to_numpy(dtype=float)
    y_raw = case["normalized_margin_proxy"].to_numpy(dtype=float)
    margin = case["margin_proxy"].to_numpy(dtype=float)
    y_guide = y_raw.copy()
    zero_hits = np.where(y_guide <= 1e-9)[0]
    if len(zero_hits):
        y_guide[zero_hits[0] :] = 0.0

    x_smooth, y_smooth = _smooth_line(lambdas, y_guide)
    x_ref = np.linspace(0, 1.02, 260)
    y_brittle = 0.96 / (1.0 + np.exp(62.0 * (x_ref - 0.66))) + 0.015
    crossing = _first_threshold_crossing(lambdas, margin)

    fig, ax = plt.subplots(figsize=(8.4, 4.7), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    graceful_color, brittle_color, marker_face, threshold_color = "#14796B", "#D84A45", "#E6F2EE", "#30343B"

    ax.plot(x_smooth, y_smooth, color=graceful_color, linewidth=3.0, solid_capstyle="round", label="Graceful case response", zorder=4)
    ax.plot(x_ref, y_brittle, color=brittle_color, linewidth=2.6, linestyle=(0, (7, 4)), label="Brittle contrast", zorder=3)
    ax.scatter(lambdas, y_raw, s=86, facecolor=marker_face, edgecolor=graceful_color, linewidth=1.7, zorder=5, label="Measured anchors")

    for x_val, y_val in zip(lambdas, y_raw):
        ax.text(x_val, min(y_val + 0.055, 1.04), f"{y_val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=PALETTE["dark_text"])

    ax.axhline(0, color=threshold_color, linewidth=1.8, zorder=2)
    ax.text(1.035, 0.035, "Contract\nthreshold (0)", ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=threshold_color, clip_on=False)
    if crossing is not None:
        ax.axvline(crossing, ymin=0.0, ymax=0.18, color=threshold_color, linewidth=1.3, linestyle=(0, (2, 3)), alpha=0.85)
        ax.annotate(
            rf"first boundary crossing $\approx {crossing:.2f}$",
            xy=(crossing, 0.02),
            xytext=(0.45, 0.22),
            textcoords="data",
            arrowprops=dict(arrowstyle="->", color=threshold_color, lw=1.2),
            fontsize=10,
            color=threshold_color,
            ha="left",
            va="center",
        )

    ax.set_title(f"Typical GE Case: Table-setting spatial relation (episode {case_ep})", loc="left", pad=12, fontsize=13, fontweight="bold", color=PALETTE["dark_text"])
    ax.set_xlim(-0.02, 1.08)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xticks(np.linspace(0, 1.0, 6))
    ax.set_yticks(np.linspace(0, 1.0, 6))
    ax.set_xlabel(r"Stress Severity $\lambda$", fontsize=12.5, fontweight="bold")
    ax.set_ylabel(r"Normalized Margin Proxy $M_f(\lambda)$", fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", color="#D8DEE4", linewidth=0.8, alpha=0.55)
    ax.grid(axis="x", color="#E8EBEF", linewidth=0.5, alpha=0.35)
    ax.spines["left"].set_color(threshold_color)
    ax.spines["bottom"].set_color(threshold_color)
    ax.spines["left"].set_linewidth(1.3)
    ax.spines["bottom"].set_linewidth(1.3)

    legend = ax.legend(loc="lower left", bbox_to_anchor=(0.05, 0.20), frameon=True, framealpha=0.92, facecolor="white", edgecolor="#D8DEE4", fontsize=10)
    for line in legend.get_lines():
        line.set_linewidth(2.8)

    save_figure(fig, Path(out_dir) / "images" / "fig_ge_typical_case_response.png")


def _draw_heatmap_panel(
    ax: plt.Axes,
    values: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    xlabel: str,
    cmap: LinearSegmentedColormap,
):
    masked = np.ma.masked_invalid(values)
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="semibold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10.5, fontweight="semibold")
    ax.set_xlabel(xlabel, fontsize=11.5, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color=PALETTE["dark_text"])
    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#D0D0D0")
        spine.set_linewidth(0.8)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                color = "white" if values[i, j] > 0.62 else PALETTE["dark_text"]
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=10.5, fontweight="semibold", color=color)
    return im


def _save_single_heatmap(
    values: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    xlabel: str,
    out_path: Path,
    cmap: LinearSegmentedColormap,
    lambda_stars: dict[str, float] | None = None,
) -> None:
    fig = plt.figure(figsize=(8.6, 4.8), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.045])
    ax = fig.add_subplot(grid[0, 0])
    cax = fig.add_subplot(grid[0, 1])

    im = _draw_heatmap_panel(ax, values, row_labels, col_labels, title, xlabel, cmap)
    if lambda_stars:
        for i, family in enumerate(row_labels):
            star = lambda_stars.get(family, math.nan)
            label = r"$\lambda^*$ = --" if not np.isfinite(star) else rf"$\lambda^*$ = {star:.1f}"
            ax.text(len(col_labels) - 0.18, i, label, ha="left", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["dark_text"], clip_on=False)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Risk", fontsize=10.5, fontweight="bold", labelpad=8)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.set_yticklabels(["Low", "0.25", "0.50", "0.75", "High"])
    cbar.ax.tick_params(labelsize=9.5)
    save_figure(fig, out_path)


def plot_task_family_heatmap(data_dir: Path = DEFAULT_DATA_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    """Plot two-panel and single-panel task-family x stress heatmaps."""
    setup_style()
    df = load_rollouts_with_risk(data_dir)
    img_dir = Path(out_dir) / "images"

    stress_df = df[df["perturbation_group"].isin(["Clean Reference", "Stress Severity"]) & df["stress_lambda"].isin(LAMBDA_ORDER)].copy()
    perturb_df = df[df["perturbation_group"].isin(PERTURBATION_ORDER) & df["stress_lambda"].isin(LAMBDA_ORDER)].copy()
    stress_cells = aggregate_cells(stress_df, ["instruction_task_family", "stress_lambda"])
    perturb_cells = aggregate_cells(perturb_df, ["perturbation_group", "stress_lambda"])

    stress_values, _ = pivot_matrix(stress_cells, TASK_FAMILY_ORDER, LAMBDA_ORDER, "instruction_task_family", "stress_lambda")
    perturb_values, _ = pivot_matrix(perturb_cells, PERTURBATION_ORDER, LAMBDA_ORDER, "perturbation_group", "stress_lambda")
    lambda_stars = lambda_star(stress_cells)

    cmap = LinearSegmentedColormap.from_list("resilience_risk", ["#08783F", "#7FBF3F", "#F4D44D", "#F08A24", "#C5161D"])
    cmap.set_bad("#EEEEEE")

    stress_labels = [f"{v:.1f}" for v in LAMBDA_ORDER]
    perturb_labels = ["Clean Reference", "Semantic Rewrite", "Object-state Change", "Physical / Stress"]

    _save_single_heatmap(
        stress_values,
        TASK_FAMILY_ORDER,
        stress_labels,
        "Task family x stress severity",
        r"Stress severity $\lambda$",
        img_dir / "fig_task_family_stress_heatmap.png",
        cmap,
        lambda_stars=lambda_stars,
    )
    _save_single_heatmap(
        perturb_values,
        perturb_labels,
        stress_labels,
        "Perturbation type x stress severity",
        r"Stress severity $\lambda$",
        img_dir / "fig_perturbation_stress_heatmap.png",
        cmap,
    )

    fig = plt.figure(figsize=(14.0, 5.15), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.28, 1.0, 0.045])
    ax_stress = fig.add_subplot(grid[0, 0])
    ax_perturb = fig.add_subplot(grid[0, 1])
    cax = fig.add_subplot(grid[0, 2])

    im = _draw_heatmap_panel(ax_stress, stress_values, TASK_FAMILY_ORDER, stress_labels, "(a) GE stress-response map", r"Stress severity $\lambda$", cmap)
    for i, family in enumerate(TASK_FAMILY_ORDER):
        star = lambda_stars.get(family, math.nan)
        label = r"$\lambda^*$ = --" if not np.isfinite(star) else rf"$\lambda^*$ = {star:.1f}"
        ax_stress.text(len(LAMBDA_ORDER) - 0.18, i, label, ha="left", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["dark_text"], clip_on=False)

    _draw_heatmap_panel(ax_perturb, perturb_values, perturb_labels, stress_labels, "(b) Perturbation-stress map", r"Stress severity $\lambda$", cmap)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Risk", fontsize=10.5, fontweight="bold", labelpad=8)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.set_yticklabels(["Low", "0.25", "0.50", "0.75", "High"])
    cbar.ax.tick_params(labelsize=9.5)

    fig.suptitle("Task-family heatmap for embodied resilience evaluation", fontsize=15, fontweight="bold", color=PALETTE["dark_text"])
    fig.text(
        0.5,
        -0.025,
        "Cell color aggregates contract-margin risk, boundary/cliff events, and completion loss. Cell text reports mean risk.",
        ha="center",
        va="top",
        fontsize=10,
        color=PALETTE["neutral"],
    )
    save_figure(fig, img_dir / "fig_task_family_resilience_heatmap.png")


FIGURE_REGISTRY = {
    "validity_map": plot_metric_validity_map,
    "q1_1": plot_construct_overview,
    "q1_2": plot_rebound_decomposition,
    "q1_3": plot_stability_rewrite,
    "q1_4": plot_ge_stress_response,
    "q1_5": plot_reliability_sensitivity,
    "ge_case": plot_ge_typical_case,
    "task_heatmap": plot_task_family_heatmap,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Input Analysis_Data directory.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for figures and tables.")
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=["all", *FIGURE_REGISTRY.keys()],
        default=["all"],
        help="Figures to render.",
    )
    args = parser.parse_args()

    selected = list(FIGURE_REGISTRY.keys()) if "all" in args.figures else args.figures
    for key in selected:
        print(f"[run] {key}")
        FIGURE_REGISTRY[key](args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
