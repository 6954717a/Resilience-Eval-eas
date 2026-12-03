"""Generate Exp-Q2 benchmark profiles and Exp-Q3 targeted optimization figures."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from expq1_data_and_tables import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUT_DIR,
    PALETTE,
    add_panel_label,
    save_figure,
    setup_style,
)


METHOD_ORDER = [
    "ReAct",
    "Reflexion",
    "CycleVLA",
    "CLARE",
    "SayCan",
    "AgentEvolver",
    "InnerMono",
    "CoPAL",
    "SMART-LLM",
    "Baseline",
]

METRICS = ["C_rec", "beta", "lambda_star", "SR", "Comp.", "Steps"]

DIRECTION = {
    "C_rec": False,
    "beta": False,
    "lambda_star": True,
    "SR": True,
    "Comp.": True,
    "Steps": False,
}

GROUPS = [
    ("Rebound", ["C_rec"]),
    ("Stability", ["beta"]),
    ("Extensibility", ["lambda_star"]),
    ("Outcome Ref.", ["SR", "Comp."]),
    ("Simulation", ["Steps"]),
]

SORT_METRICS = ["C_rec", "beta", "lambda_star"]


def _parse_number(cell: str) -> float:
    cell = cell.split("\\pm")[0].split(r"$\pm$")[0]
    clean = cell.replace("\\%", "").replace("\\", "").replace("$", "").replace(",", "").strip()
    return float(clean)


def load_benchmark_table(bench_tex: Path) -> pd.DataFrame:
    """Parse raw benchmark method rows from BenchResults.tex."""
    if not bench_tex.is_file():
        raise FileNotFoundError(bench_tex)

    pattern = re.compile(r"\\textbf\{(?P<method>[^}]+)\}\s*&(?P<cells>.*?)\\\\")
    rows = []
    text = bench_tex.read_text(encoding="utf-8")
    for match in pattern.finditer(text):
        method = match.group("method").strip()
        if method not in METHOD_ORDER:
            continue
        cells = [c.strip() for c in match.group("cells").split("&")]
        if len(cells) != len(METRICS):
            raise ValueError(f"Unexpected metric count for {method}: {len(cells)}")
        row = {"Method": method}
        row.update({metric: _parse_number(cell) for metric, cell in zip(METRICS, cells)})
        rows.append(row)

    if len(rows) != len(METHOD_ORDER):
        found = sorted(row["Method"] for row in rows)
        raise ValueError(f"Expected {len(METHOD_ORDER)} methods, found {len(rows)}: {found}")

    df = pd.DataFrame(rows)
    df["Method"] = pd.Categorical(df["Method"], categories=METHOD_ORDER, ordered=True)
    return df.sort_values("Method").reset_index(drop=True)


def normalize_direction_aligned(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw benchmark metrics onto [0, 1] where larger is healthier."""
    norm = df[["Method"]].copy()
    for metric in METRICS:
        col = df[metric].astype(float)
        lo, hi = col.min(), col.max()
        if hi == lo:
            norm[metric] = 0.5
        elif DIRECTION[metric]:
            norm[metric] = (col - lo) / (hi - lo)
        else:
            norm[metric] = (hi - col) / (hi - lo)
    norm["ProfileScore"] = norm[SORT_METRICS].mean(axis=1)
    return norm


def _format_annotation(metric: str, value: float) -> str:
    if metric in {"SR", "Comp."}:
        return f"{value:.1f}%"
    if metric == "beta":
        return f"{value:.3f}"
    if metric == "lambda_star":
        return f"{value:.2f}"
    if metric == "Steps":
        return f"{value:.0f}"
    return f"{value:.1f}"


def plot_method_metric_heatmap(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> pd.DataFrame:
    """Plot the Exp-Q2 method-by-metric resilience heatmap and export score CSV."""
    setup_style()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    bench_tex = data_dir / "Aggregated_Tables" / "ExpQ2_bench" / "BenchResults.tex"
    df_raw = load_benchmark_table(bench_tex)
    df_norm = normalize_direction_aligned(df_raw)

    ordered_methods = df_norm.sort_values("ProfileScore", ascending=False)["Method"].astype(str).tolist()
    raw = df_raw.set_index("Method").loc[ordered_methods]
    norm = df_norm.set_index("Method").loc[ordered_methods]

    cmap = sns.color_palette("Blues", as_cmap=True)
    fig, ax = plt.subplots(figsize=(12.5, 6.5), constrained_layout=True)
    values = norm[METRICS].to_numpy(dtype=float)
    im = ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(np.arange(len(METRICS)))
    ax.set_xticklabels(METRICS, rotation=35, ha="right", rotation_mode="anchor", fontsize=11, fontweight="bold")
    display_methods = ["Baseline (Ours)" if m == "Baseline" else m for m in ordered_methods]
    ax.set_yticks(np.arange(len(ordered_methods)))
    ax.set_yticklabels(display_methods, fontsize=11)

    ax.set_xticks(np.arange(-0.5, len(METRICS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ordered_methods), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5, alpha=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    cursor = 0
    for group_idx, (label, group_metrics) in enumerate(GROUPS):
        start = cursor
        end = cursor + len(group_metrics) - 1
        if group_idx > 0:
            ax.axvline(start - 0.5, color=PALETTE["dark_text"], linewidth=1.8)
        ax.text(
            (start + end) / 2,
            -0.85,
            label,
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color=PALETTE["dark_text"],
            clip_on=False,
        )
        cursor = end + 1

    for i, method in enumerate(ordered_methods):
        for j, metric in enumerate(METRICS):
            health = values[i, j]
            text_color = "black" if health < 0.65 else "white"
            fs = 8.5 if metric in {"SR", "Comp.", "Steps"} else 11
            ax.text(
                j,
                i,
                _format_annotation(metric, float(raw.loc[method, metric])),
                ha="center",
                va="center",
                fontsize=fs,
                color=text_color,
                fontweight="bold",
            )

    ours_idx = ordered_methods.index("Baseline")
    ax.add_patch(
        plt.Rectangle((-0.5, ours_idx - 0.5), len(METRICS), 1, fill=False, edgecolor=PALETTE["accent"], linewidth=3.0)
    )
    ax.get_yticklabels()[ours_idx].set_color(PALETTE["accent"])
    ax.get_yticklabels()[ours_idx].set_fontweight("bold")
    ax.set_ylim(len(ordered_methods) - 0.5, -1.0)
    ax.set_xlabel("")
    ax.set_ylabel("Method Ranked by Health")
    ax.text(
        0.5,
        -0.15,
        "(a) Multidimensional Resilience Benchmark Profile",
        transform=ax.transAxes,
        fontsize=16,
        fontweight="semibold",
        ha="center",
        va="top",
        color=PALETTE["dark_text"],
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label("Normalized Health (0=Worst, 1=Best)", fontsize=11, fontweight="bold")

    save_figure(fig, out_dir / "images" / "expq2_method_metric_heatmap.png")

    audit = raw.reset_index()
    audit.insert(1, "ProfileScore", norm.loc[ordered_methods, "ProfileScore"].to_numpy())
    for metric in METRICS:
        audit[f"{metric}_health"] = norm.loc[ordered_methods, metric].to_numpy()

    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    score_csv = table_dir / "expq2_method_metric_heatmap_scores.csv"
    audit.to_csv(score_csv, index=False)
    print(f"[save] {score_csv}")
    return audit


def plot_aspect_scores(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    df_scores: pd.DataFrame | None = None,
) -> None:
    """Plot grouped normalized resilience aspect scores per method."""
    setup_style()
    data_dir, out_dir = Path(data_dir), Path(out_dir)

    if df_scores is None:
        candidate = out_dir / "tables" / "expq2_method_metric_heatmap_scores.csv"
        if candidate.is_file():
            df_scores = pd.read_csv(candidate)
        else:
            bench_tex = data_dir / "Aggregated_Tables" / "ExpQ2_bench" / "BenchResults.tex"
            df_raw = load_benchmark_table(bench_tex)
            df_norm = normalize_direction_aligned(df_raw)
            ordered = df_norm.sort_values("ProfileScore", ascending=False)["Method"].astype(str).tolist()
            raw = df_raw.set_index("Method").loc[ordered]
            norm = df_norm.set_index("Method").loc[ordered]
            df_scores = raw.reset_index()
            df_scores.insert(1, "ProfileScore", norm.loc[ordered, "ProfileScore"].to_numpy())
            for metric in METRICS:
                df_scores[f"{metric}_health"] = norm.loc[ordered, metric].to_numpy()

    df = df_scores.sort_values(by="ProfileScore", ascending=False)
    methods = df["Method"].tolist()
    rebound_scores = df["C_rec_health"].tolist()
    stability_scores = df["beta_health"].tolist()
    extensibility_scores = df["lambda_star_health"].tolist()

    fig, ax = plt.subplots(figsize=(5, 5))
    x = np.arange(len(methods))
    width = 0.25

    ax.bar(x, rebound_scores, width, label="Rebound", color="#FF7F0E", alpha=0.8)
    ax.bar(x + width, stability_scores, width, label="Stability", color="#2CA02C", alpha=0.8)
    ax.bar(x + 2 * width, extensibility_scores, width, label="Extensibility", color="#D62728", alpha=0.8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("(b) Aspect Scores", fontsize=10)
    ax.legend(fontsize=7, loc="best")
    ax.set_ylim(0, 1.05)

    save_figure(fig, out_dir / "images" / "expq2_aspect_scores.png")


def plot_expq3_targeted(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> pd.DataFrame:
    """Export Exp-Q3 targeted summary table and plot baseline vs. optimized bars."""
    setup_style()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    src_csv = data_dir / "Aggregated_Tables" / "ExpQ3_opt_mini" / "24sample_expq3_targeted_improvements.csv"
    if not src_csv.is_file():
        raise FileNotFoundError(src_csv)

    df = pd.read_csv(src_csv)
    summary_cols = [
        c
        for c in (
            "target",
            "method",
            "formal_ge",
            "c_rec",
            "c_rec_pct_change",
            "windows",
            "beta_step",
            "beta_step_pct_change",
            "beta",
            "completion",
            "completion_pct_change",
            "success",
        )
        if c in df.columns
    ]
    summary_df = df[summary_cols].copy()

    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    out_csv = table_dir / "expq3_targeted_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"[save] {out_csv}")

    targets = ["Rebound", "Stability", "GE"]
    avail_targets = [t for t in targets if t in summary_df["target"].unique()]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    panels = [
        ("c_rec", r"Recovery Cost $C_{rec}$ ($\downarrow$)", "(a) Targeted Recovery Cost"),
        ("beta_step", r"Step Instability $\beta_{step}$ ($\downarrow$)", "(b) Targeted Step Instability"),
        ("completion", r"Task Completion ($\uparrow$)", "(c) Task Completion Preservation"),
    ]

    x = np.arange(len(avail_targets))
    width = 0.34
    for ax, (col, ylabel, title), label in zip(axes, panels, ("(a)", "(b)", "(c)")):
        base_vals, opt_vals = [], []
        for target in avail_targets:
            sub = summary_df[summary_df["target"] == target].set_index("method")
            base_vals.append(float(sub.loc["baseline", col]) if "baseline" in sub.index else np.nan)
            opt_vals.append(float(sub.loc["optimized", col]) if "optimized" in sub.index else np.nan)

        bars_b = ax.bar(x - width / 2, base_vals, width, color=PALETTE["neutral"], alpha=0.82, label="Baseline", edgecolor="white")
        bars_o = ax.bar(x + width / 2, opt_vals, width, color=PALETTE["primary"], alpha=0.90, label="Optimized", edgecolor="white")

        for bar in list(bars_b) + list(bars_o):
            val = bar.get_height()
            if np.isfinite(val):
                fmt = f"{val:.1f}" if col == "c_rec" else f"{val:.3f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val,
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color=PALETTE["dark_text"],
                )

        ax.set_xticks(x)
        ax.set_xticklabels(avail_targets, fontweight="semibold")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="semibold", pad=10)
        if col == "completion":
            ax.set_ylim(0, 1.15)
        else:
            ymax = max([v for v in base_vals + opt_vals if np.isfinite(v)], default=1.0)
            ax.set_ylim(0, ymax * 1.18)
        ax.legend(fontsize=8.5, loc="upper right", framealpha=0.9)
        add_panel_label(ax, label)

    fig.suptitle("Exp-Q3: Targeted Optimization Across Resilience Dimensions", fontsize=13.5, fontweight="bold", y=1.02, color=PALETTE["dark_text"])
    fig.tight_layout()
    save_figure(fig, out_dir / "images" / "expq3_targeted_improvements.png")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Input Analysis_Data directory.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for tables and figures.")
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=["all", "heatmap", "aspect_scores", "expq3"],
        default=["all"],
        help="Outputs to generate.",
    )
    args = parser.parse_args()

    selected = {"heatmap", "aspect_scores", "expq3"} if "all" in args.figures else set(args.figures)
    scores_df = None
    if "heatmap" in selected:
        scores_df = plot_method_metric_heatmap(args.data_dir, args.out_dir)
    if "aspect_scores" in selected:
        plot_aspect_scores(args.data_dir, args.out_dir, df_scores=scores_df)
    if "expq3" in selected:
        plot_expq3_targeted(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
