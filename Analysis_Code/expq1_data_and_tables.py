"""Unified Exp-Q1 data loaders, risk scoring, style utilities, and table exporter."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "Analysis_Data"
DEFAULT_OUT_DIR = REPO_ROOT / "Analysis_Results"
MODEL_LABEL = "Qwen2.5-3B-Instruct"

PALETTE = {
    "primary": "#2E86AB",
    "secondary": "#A23B72",
    "accent": "#F18F01",
    "success": "#2CA58D",
    "danger": "#E15554",
    "neutral": "#7B7D7D",
    "light_bg": "#F8F9FA",
    "dark_text": "#2C3E50",
}

PAL_PERTURBATION = ["#2E86AB", "#E15554", "#F18F01"]
PAL_DECOMP = ["#2E86AB", "#A23B72", "#F18F01"]
PAL_FAMILY = ["#2E86AB", "#2CA58D", "#A23B72"]
PAL_3TYPE = ["#2E86AB", "#E15554", "#F18F01"]
PAL_STRESS = sns.color_palette("YlOrRd", n_colors=6)

TASK_FAMILY_ORDER = [
    "Navigation",
    "Object Transport",
    "Multi-room Rearrangement",
    "Collaborative Household",
]

PERTURBATION_ORDER = [
    "Clean Reference",
    "Semantic Rewrite",
    "Object-state Change",
    "Stress Severity",
]

LAMBDA_ORDER = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

ROOM_TERMS = [
    "bathroom",
    "bedroom",
    "dining room",
    "entryway",
    "hallway",
    "kitchen",
    "laundry room",
    "living room",
    "office",
]

HOUSEHOLD_PATTERNS = [
    r"\bset the table\b",
    r"\btidy\b",
    r"\brelaxing atmosphere\b",
    r"\bat each setting\b",
    r"\bhousehold\b",
    r"\bclean\b",
    r"\bcook\b",
    r"\bserve\b",
    r"\bprepare\b",
]

TEMPORAL_PATTERNS = [
    r"\bfirst\b",
    r"\bthen\b",
    r"\bnext\b",
    r"\bafter\b",
    r"\bbefore\b",
    r"\brelocate\b",
]

ACTION_PATTERN = re.compile(r"\b(move|put|place|take|relocate|bring|carry|transfer)\b")


def setup_style() -> None:
    """Apply consistent publication-style Matplotlib and Seaborn settings."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "lines.linewidth": 1.8,
            "lines.markersize": 7,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.6,
            "grid.color": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#888888",
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.15,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x: float = -0.12,
    y: float = 1.08,
    fontsize: int = 15,
    fontweight: str = "bold",
) -> None:
    """Add a panel label such as (a), (b), or (c) to an axes."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight=fontweight,
        va="top",
        ha="left",
        color=PALETTE["dark_text"],
    )


def save_figure(fig: plt.Figure, path: Path | str, also_pdf: bool = True) -> None:
    """Save figure as PNG and optionally PDF, then close it."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    if also_pdf and out_path.suffix.lower() != ".pdf":
        pdf_path = out_path.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[save] {out_path}")


def _completion_bucket(pc: float, n_bins: int = 5) -> str:
    """Map task_percent_complete in [0, 1] to a bucket label."""
    if pd.isna(pc):
        return "N/A"
    edges = np.linspace(0, 1, n_bins + 1)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if pc <= hi + 1e-9:
            return f"[{lo:.1f},{hi:.1f}]"
    return f"[{edges[-2]:.1f},{edges[-1]:.1f}]"


def _find_non_condition_csv(data_dir: Path, patterns: Iterable[str]) -> Path | None:
    for pattern in patterns:
        for path in sorted(data_dir.glob(pattern)):
            if "conditions" not in path.parts and path.is_file():
                return path
    return None


def load_rebound(data_dir: Path = DEFAULT_DATA_DIR, filter_baseline: bool = True) -> pd.DataFrame:
    """Load rebound_validity/raw_rollouts.csv with normalized columns."""
    data_dir = Path(data_dir)
    preferred = data_dir / "Exp1_rebound_3seed_mini" / "rebound_validity" / "raw_rollouts.csv"
    csv_path = preferred if preferred.is_file() else _find_non_condition_csv(
        data_dir, ("**/rebound_validity/raw_rollouts.csv", "**/rebound*_validity/raw_rollouts.csv")
    )
    if csv_path is None or not csv_path.is_file():
        raise FileNotFoundError(f"Rebound raw_rollouts.csv not found under {data_dir}")

    df = pd.read_csv(csv_path)
    df["model"] = MODEL_LABEL
    if filter_baseline and "rebound_baseline_loaded" in df.columns:
        df = df[df["rebound_baseline_loaded"] == 1.0].copy()

    df["completion_bucket"] = df["task_percent_complete"].apply(_completion_bucket)
    df["is_cliff"] = (pd.to_numeric(df.get("degradation_p_cliff", 0.0), errors="coerce").fillna(0.0) == 1.0).astype(int)
    pc = pd.to_numeric(df["task_percent_complete"], errors="coerce").fillna(0.0)
    ts = pd.to_numeric(df.get("task_state_success", 0.0), errors="coerce").fillna(0.0)
    df["is_success"] = ((pc >= 1.0 - 1e-9) | (ts == 1.0)).astype(int)

    df["c_rec_total"] = pd.to_numeric(df["rebound_c_rec"], errors="coerce")
    df["c_rec"] = df["c_rec_total"]
    df["c_rec_cog"] = pd.to_numeric(df["rebound_c_rec_cog"], errors="coerce")
    df["c_rec_phy"] = pd.to_numeric(df["rebound_c_rec_phy"], errors="coerce")
    df["c_rec_debt"] = pd.to_numeric(df["rebound_c_rec_state_debt"], errors="coerce")
    return df


def _normalize_stability_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["model"] = MODEL_LABEL
    if "stability_beta_perturbation" in out.columns and out["stability_beta_perturbation"].notna().any():
        out["beta_neigh"] = pd.to_numeric(out["stability_beta_perturbation"], errors="coerce")
        vv = out.get("stability_beta_perturbation_vv", out.get("stability_beta_vv", 0.0))
        bo = out.get("stability_beta_perturbation_out", out.get("stability_beta_out", 0.0))
        out["beta_vv"] = pd.to_numeric(vv, errors="coerce").fillna(0.0)
        out["beta_out"] = pd.to_numeric(bo, errors="coerce").fillna(0.0)
    else:
        out["beta_neigh"] = pd.to_numeric(out.get("stability_beta_neighborhood", 0.0), errors="coerce").fillna(0.0)
        out["beta_vv"] = pd.to_numeric(out.get("stability_beta_vv", 0.0), errors="coerce").fillna(0.0)
        out["beta_out"] = pd.to_numeric(out.get("stability_beta_out", 0.0), errors="coerce").fillna(0.0)
    out["beta_overall"] = pd.to_numeric(out.get("stability_beta", 0.0), errors="coerce").fillna(0.0)
    return out


def load_stability(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load raw stability rollouts or packaged Exp1_beta_3seed_mini episode metrics."""
    data_dir = Path(data_dir)
    csv_path = _find_non_condition_csv(
        data_dir,
        ("**/stability_validity/raw_rollouts.csv", "**/stability*_validity/raw_rollouts.csv"),
    )
    if csv_path is not None:
        return _normalize_stability_df(pd.read_csv(csv_path))

    spec_root = data_dir / "Exp1_beta_3seed_mini"
    rows = []
    if spec_root.is_dir():
        for ep_csv in sorted(spec_root.glob("spec_*/episode_metrics.csv")):
            part_df = pd.read_csv(ep_csv)
            match = re.match(r"^spec_(.+?)_seed\d+", ep_csv.parent.name)
            ptype = match.group(1) if match else ep_csv.parent.name
            if "perturbation_type" not in part_df.columns:
                part_df["perturbation_type"] = ptype
            rows.append(part_df)
    if not rows:
        return pd.DataFrame()
    return _normalize_stability_df(pd.concat(rows, ignore_index=True))


def load_stability_summary(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Return perturbation-level stability summary, falling back to packaged summary CSV."""
    data_dir = Path(data_dir)
    raw = load_stability(data_dir)
    if (
        not raw.empty
        and "beta_neigh" in raw.columns
        and raw["beta_neigh"].notna().any()
        and (raw["beta_neigh"].abs() > 0).any()
        and raw["perturbation_type"].nunique() >= 2
    ):
        return aggregate_stability_by_perturbation(raw)

    packaged = data_dir / "Aggregated_Tables" / "calc_table_old" / "expq1_stability_by_perturbation.csv"
    if packaged.is_file():
        return pd.read_csv(packaged)
    if not raw.empty:
        return aggregate_stability_by_perturbation(raw)
    return pd.DataFrame()


def load_stability_beta_values(data_dir: Path = DEFAULT_DATA_DIR) -> np.ndarray:
    """Return non-empty stability beta samples for reliability intervals."""
    data_dir = Path(data_dir)
    raw = load_stability(data_dir)
    if not raw.empty and "beta_neigh" in raw.columns:
        vals = pd.to_numeric(raw["beta_neigh"], errors="coerce").dropna().to_numpy()
        if len(vals) > 0 and (np.abs(vals) > 0).any():
            return vals

    beta_vals = []
    for beta_csv in sorted(data_dir.rglob("resilience_beta.csv")):
        df_b = pd.read_csv(beta_csv)
        if "beta_hat" in df_b.columns:
            beta_vals.append(pd.to_numeric(df_b["beta_hat"], errors="coerce").dropna().to_numpy())
    if beta_vals:
        return np.concatenate(beta_vals)
    return np.array([], dtype=float)


def _ge_dir(data_dir: Path) -> Path:
    preferred = data_dir / "Exp1_ge_3seed_mini" / "ge_capacity_validity"
    if preferred.is_dir():
        return preferred
    csv_path = _find_non_condition_csv(
        data_dir, ("**/ge_capacity_validity/raw_rollouts.csv", "**/ge*_validity/raw_rollouts.csv")
    )
    if csv_path is None:
        raise FileNotFoundError(f"GE data directory not found under {data_dir}")
    return csv_path.parent


def load_ge(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load GE raw_rollouts.csv with normalized columns."""
    data_dir = Path(data_dir)
    csv_path = _ge_dir(data_dir) / "raw_rollouts.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"GE raw_rollouts.csv not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["model"] = MODEL_LABEL
    if "ge_contract_margin_min" in df.columns:
        df["margin_available"] = True
    else:
        df["margin_available"] = False
        df["ge_contract_margin_min"] = -1.0

    df["proxy_completion"] = pd.to_numeric(df["task_percent_complete"], errors="coerce")
    df["proxy_recovery_cost"] = pd.to_numeric(df["rebound_c_rec"], errors="coerce")
    return df


def load_ge_capacity_summary(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(_ge_dir(Path(data_dir)) / "capacity_summary.csv")


def load_ge_margin_cells(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(_ge_dir(Path(data_dir)) / "margin_cells_summary.csv")


def aggregate_rebound_by_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate rebound cost statistics by completion bucket."""
    return (
        df.groupby("completion_bucket")
        .agg(
            n=("c_rec_total", "count"),
            c_rec_mean=("c_rec_total", "mean"),
            c_rec_std=("c_rec_total", "std"),
            c_rec_median=("c_rec_total", "median"),
            c_rec_cog_mean=("c_rec_cog", "mean"),
            c_rec_phy_mean=("c_rec_phy", "mean"),
            c_rec_debt_mean=("c_rec_debt", "mean"),
            completion_mean=("task_percent_complete", "mean"),
        )
        .reset_index()
    )


def aggregate_rebound_paired(df: pd.DataFrame) -> pd.DataFrame:
    """Pair clean and perturbed rebound rows by anchor_id."""
    cols = ["anchor_id", "c_rec_total", "c_rec_cog", "c_rec_phy", "c_rec_debt", "task_percent_complete"]
    clean = df[df["perturbation_type"] == "clean"][cols].rename(
        columns={c: f"{c}_clean" for c in cols if c != "anchor_id"}
    )
    rows = []
    for ptype in df["perturbation_type"].unique():
        if ptype == "clean":
            continue
        pert = df[df["perturbation_type"] == ptype][cols].rename(
            columns={c: f"{c}_pert" for c in cols if c != "anchor_id"}
        )
        merged = pd.merge(clean, pert, on="anchor_id", how="inner")
        merged["perturbation_type"] = ptype
        rows.append(merged)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def aggregate_stability_by_perturbation(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate stability beta statistics by perturbation type."""
    return (
        df.groupby("perturbation_type")
        .agg(
            n=("beta_neigh", "count"),
            beta_neigh_mean=("beta_neigh", "mean"),
            beta_neigh_std=("beta_neigh", "std"),
            beta_neigh_median=("beta_neigh", "median"),
            beta_vv_mean=("beta_vv", "mean"),
            beta_out_mean=("beta_out", "mean"),
            beta_out_std=("beta_out", "std"),
            completion_mean=("task_percent_complete", "mean"),
        )
        .reset_index()
    )


def aggregate_ge_stress_sweep(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate GE metrics by stress_lambda across task families."""
    return (
        df.groupby("stress_lambda")
        .agg(
            n=("proxy_completion", "count"),
            completion_mean=("proxy_completion", "mean"),
            completion_std=("proxy_completion", "std"),
            completion_se=("proxy_completion", lambda x: x.std() / np.sqrt(len(x))),
            c_rec_mean=("proxy_recovery_cost", "mean"),
            c_rec_std=("proxy_recovery_cost", "std"),
            c_rec_se=("proxy_recovery_cost", lambda x: x.std() / np.sqrt(len(x))),
            margin_mean=("ge_contract_margin_min", "mean"),
            margin_se=("ge_contract_margin_min", lambda x: x.std() / np.sqrt(len(x))),
            boundary_hit_mean=(
                ("ge_boundary_hit", "mean") if "ge_boundary_hit" in df.columns else ("task_state_success", "mean")
            ),
            hard_boundary_hit_mean=(
                ("ge_hard_boundary_hit", "mean")
                if "ge_hard_boundary_hit" in df.columns
                else ("task_state_success", "mean")
            ),
            success_rate=("task_state_success", "mean"),
        )
        .reset_index()
    )


def aggregate_ge_by_family(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate GE stress sweep by task_family and stress_lambda."""
    sweep = df[df["phase_label"] == "stress_sweep"].copy()
    return (
        sweep.groupby(["task_family", "stress_lambda"])
        .agg(
            n=("proxy_completion", "count"),
            completion_mean=("proxy_completion", "mean"),
            c_rec_mean=("proxy_recovery_cost", "mean"),
            margin_mean=("ge_contract_margin_min", "mean"),
            success_rate=("task_state_success", "mean"),
        )
        .reset_index()
    )


def bootstrap_ci(
    data: np.ndarray | Iterable[float],
    statistic=np.mean,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute a percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(list(data), dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    boot_stats = np.array([statistic(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)])
    alpha = 1.0 - ci
    lo = float(np.percentile(boot_stats, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    return float(statistic(arr)), lo, hi


def _as_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _contains_any(text: str, patterns: Iterable[str]) -> list[str]:
    return [pat for pat in patterns if re.search(pat, text)]


def _room_mentions(text: str) -> list[str]:
    return [room for room in ROOM_TERMS if room in text]


def _sentence_count(text: str) -> int:
    parts = [part.strip() for part in re.split(r"[.!?]+", text) if part.strip()]
    return max(1, len(parts))


def _approx_object_complexity(text: str) -> int:
    comma_count = text.count(",")
    and_count = len(re.findall(r"\band\b", text))
    plural_markers = len(re.findall(r"\b(items|toys|plates|glasses|forks|objects)\b", text))
    return comma_count + and_count + plural_markers


def classify_instruction(instruction: str) -> tuple[str, str, str]:
    """Classify an instruction into one dominant task family plus matched rule tags."""
    text = str(instruction or "").strip().lower()
    rooms = _room_mentions(text)
    household_hits = _contains_any(text, HOUSEHOLD_PATTERNS)
    temporal_hits = _contains_any(text, TEMPORAL_PATTERNS)
    action_hits = ACTION_PATTERN.findall(text)
    sentence_count = _sentence_count(text)
    object_complexity = _approx_object_complexity(text)

    rules = []
    if "help me" in text:
        rules.append("help_me")
    if household_hits:
        rules.extend(f"household:{hit}" for hit in household_hits)
    if temporal_hits:
        rules.extend(f"temporal:{hit}" for hit in temporal_hits)
    if len(rooms) >= 2:
        rules.append(f"rooms:{'|'.join(rooms)}")
    if len(action_hits) > 0:
        rules.append(f"actions:{len(action_hits)}")
    if object_complexity > 0:
        rules.append(f"object_complexity:{object_complexity}")

    if household_hits:
        label = "Collaborative Household"
    elif temporal_hits or (len(rooms) >= 2 and (sentence_count >= 2 or len(action_hits) >= 2)):
        label = "Multi-room Rearrangement"
    elif len(rooms) >= 2 and len(action_hits) <= 2 and object_complexity <= 1:
        label = "Navigation"
    elif len(action_hits) > 0:
        label = "Object Transport"
    else:
        label = "Navigation"

    return label, "|".join(rooms), ";".join(rules)


def map_perturbation(row: pd.Series) -> str | None:
    """Map raw perturbation type and stress level into a grouped label."""
    perturbation = str(row.get("perturbation_type", "")).strip().lower()
    stress_lambda = float(row.get("stress_lambda", 0.0) or 0.0)

    if perturbation == "clean" or (stress_lambda == 0.0 and perturbation in {"", "nan"}):
        return "Clean Reference"
    if perturbation in {"surface_rewrite", "filler_injection"}:
        return "Semantic Rewrite"
    if perturbation in {"object_state_toggle", "state_toggle", "object_state_change"}:
        return "Object-state Change"
    if perturbation in {"irrelevant_perturbation", "stress_perturbation"} or stress_lambda > 0:
        return "Stress Severity"
    return None


def load_rollouts_with_risk(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Discover raw_rollouts.csv files under data_dir, classify tasks, and compute risk."""
    data_dir = Path(data_dir)
    required = {"instruction", "perturbation_type", "stress_lambda", "task_percent_complete"}
    rows = []
    for path in sorted(data_dir.rglob("raw_rollouts.csv")):
        if "conditions" in path.parts:
            continue
        df = pd.read_csv(path)
        if not required.issubset(df.columns):
            continue
        work = df.copy()
        work["source_label"] = path.parent.name
        source_parts = path.relative_to(data_dir).parts
        if "results" in source_parts:
            source_parts = source_parts[source_parts.index("results") + 1 :]
        work["source_path"] = str(Path(*source_parts))
        rows.append(work)

    if not rows:
        raise FileNotFoundError(f"No usable raw_rollouts.csv files found under {data_dir}")

    data = pd.concat(rows, ignore_index=True, sort=False)
    data["stress_lambda"] = _as_numeric(data["stress_lambda"], 0.0)
    data["task_percent_complete"] = _as_numeric(data["task_percent_complete"], 0.0).clip(0, 1)
    if "task_state_success" not in data.columns:
        data["task_state_success"] = np.nan
    data["task_state_success"] = _as_numeric(data["task_state_success"], 0.0).clip(0, 1)

    for col in ["ge_contract_margin_min", "ge_boundary_hit", "ge_hard_boundary_hit", "ge_cliff_flag", "ge_cell_valid"]:
        if col not in data.columns:
            data[col] = np.nan
        data[col] = pd.to_numeric(data[col], errors="coerce")

    classified = data["instruction"].apply(classify_instruction)
    data["instruction_task_family"] = classified.apply(lambda item: item[0])
    data["instruction_room_mentions"] = classified.apply(lambda item: item[1])
    data["instruction_classification_rules"] = classified.apply(lambda item: item[2])
    data["perturbation_group"] = data.apply(map_perturbation, axis=1)
    data = data[data["perturbation_group"].notna()].copy()
    return compute_risk(data)


def compute_risk(data: pd.DataFrame) -> pd.DataFrame:
    """Compute composite resilience risk from contract margin, outcome, and events."""
    df = data.copy()
    margin = pd.to_numeric(df["ge_contract_margin_min"], errors="coerce")
    cell_valid = pd.to_numeric(df["ge_cell_valid"], errors="coerce")
    margin_valid = margin.notna() & (margin > -0.999) & ((margin.abs() > 1e-8) | (cell_valid == 1))

    margin_risk = 1.0 / (1.0 + np.exp(4.0 * margin.clip(-2, 2)))
    completion_risk = 1.0 - df["task_percent_complete"].clip(0, 1)
    success_risk = 1.0 - df["task_state_success"].clip(0, 1)
    outcome_risk = (0.75 * completion_risk + 0.25 * success_risk).clip(0, 1)
    event_risk = (
        0.45 * pd.to_numeric(df["ge_boundary_hit"], errors="coerce").fillna(0).clip(0, 1)
        + 0.35 * pd.to_numeric(df["ge_hard_boundary_hit"], errors="coerce").fillna(0).clip(0, 1)
        + 0.20 * pd.to_numeric(df["ge_cliff_flag"], errors="coerce").fillna(0).clip(0, 1)
    ).clip(0, 1)

    df["margin_valid_for_risk"] = margin_valid.astype(int)
    df["risk_margin_component"] = np.where(margin_valid, margin_risk, np.nan)
    df["risk_outcome_component"] = outcome_risk
    df["risk_event_component"] = event_risk
    df["resilience_risk"] = np.where(
        margin_valid,
        0.55 * margin_risk + 0.30 * outcome_risk + 0.15 * event_risk,
        0.70 * outcome_risk + 0.30 * event_risk,
    )
    df["resilience_risk"] = pd.to_numeric(df["resilience_risk"], errors="coerce").clip(0, 1)
    return df


def aggregate_cells(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Aggregate rollout risk and outcome metrics across cell keys."""
    grouped = (
        df.groupby(group_cols, dropna=False)
        .agg(
            mean_risk=("resilience_risk", "mean"),
            mean_margin=("ge_contract_margin_min", "mean"),
            mean_completion=("task_percent_complete", "mean"),
            success_rate=("task_state_success", "mean"),
            boundary_rate=("ge_boundary_hit", "mean"),
            hard_boundary_rate=("ge_hard_boundary_hit", "mean"),
            cliff_rate=("ge_cliff_flag", "mean"),
            mean_lambda=("stress_lambda", "mean"),
            valid_margin_rate=("margin_valid_for_risk", "mean"),
            n_rows=("resilience_risk", "size"),
            n_episodes=("episode_id", lambda x: x.nunique() if "episode_id" in df.columns else len(x)),
            sources=("source_label", lambda x: ";".join(sorted(set(map(str, x))))),
        )
        .reset_index()
    )
    grouped["low_support"] = grouped["n_rows"] < 3
    return grouped


def lambda_star(stress_cells: pd.DataFrame) -> dict[str, float]:
    """Compute largest healthy stress level lambda^* per task family."""
    result: dict[str, float] = {}
    for family in TASK_FAMILY_ORDER:
        cells = stress_cells[stress_cells["instruction_task_family"] == family].copy()
        if cells.empty:
            result[family] = math.nan
            continue
        healthy = cells[
            (cells["mean_completion"] >= 0.5)
            & (cells["boundary_rate"].fillna(0) < 0.5)
            & (cells["cliff_rate"].fillna(0) < 0.5)
            & (cells["mean_risk"] <= 0.65)
        ]
        result[family] = float(healthy["stress_lambda"].max()) if not healthy.empty else math.nan
    return result


def pivot_matrix(
    cells: pd.DataFrame,
    rows: list[str],
    cols: list[float] | list[str],
    row_col: str,
    col_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Pivot cell risk means and counts into dense 2D arrays."""
    values = np.full((len(rows), len(cols)), np.nan)
    counts = np.zeros((len(rows), len(cols)), dtype=int)
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            match = cells[(cells[row_col] == row) & (cells[col_col] == col)]
            if not match.empty:
                values[i, j] = float(match["mean_risk"].iloc[0])
                counts[i, j] = int(match["n_rows"].iloc[0])
    return values, counts


def build_instruction_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize deterministic task-family classifications per episode instruction."""
    group_cols = [
        "episode_id",
        "instruction",
        "instruction_task_family",
        "instruction_room_mentions",
        "instruction_classification_rules",
    ]
    optional_cols = [col for col in ["task_family"] if col in df.columns]
    return (
        df.groupby(group_cols, dropna=False)
        .agg(
            source_labels=("source_label", lambda x: ";".join(sorted(set(map(str, x))))),
            source_paths=("source_path", lambda x: ";".join(sorted(set(map(str, x))))),
            source_task_families=(
                optional_cols[0] if optional_cols else "instruction_task_family",
                lambda x: ";".join(sorted(set(map(str, x.dropna())))),
            ),
            n_rollout_rows=("instruction", "size"),
        )
        .reset_index()
        .sort_values(["instruction_task_family", "episode_id"])
    )


def export_all_tables(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, object]:
    """Export aggregated Exp-Q1 and task-family tables to out_dir/tables."""
    data_dir = Path(data_dir)
    table_dir = Path(out_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    df_reb = load_rebound(data_dir)
    df_stab_summary = load_stability_summary(data_dir)
    df_ge = load_ge(data_dir)

    aggregate_rebound_by_bucket(df_reb).to_csv(
        table_dir / "expq1_rebound_by_completion_bucket.csv", index=False
    )
    aggregate_rebound_paired(df_reb).to_csv(
        table_dir / "expq1_rebound_paired_comparison.csv", index=False
    )
    df_stab_summary.to_csv(table_dir / "expq1_stability_by_perturbation.csv", index=False)
    aggregate_ge_stress_sweep(df_ge).to_csv(table_dir / "expq1_ge_stress_sweep.csv", index=False)
    aggregate_ge_by_family(df_ge).to_csv(table_dir / "expq1_ge_by_family.csv", index=False)

    rollout_risk = load_rollouts_with_risk(data_dir)
    stress_df = rollout_risk[
        rollout_risk["perturbation_group"].isin(["Clean Reference", "Stress Severity"])
        & rollout_risk["stress_lambda"].isin(LAMBDA_ORDER)
    ].copy()
    perturb_df = rollout_risk[
        rollout_risk["perturbation_group"].isin(PERTURBATION_ORDER)
        & rollout_risk["stress_lambda"].isin(LAMBDA_ORDER)
    ].copy()
    stress_cells = aggregate_cells(stress_df, ["instruction_task_family", "stress_lambda"])
    stress_cells["panel"] = "task_family_by_lambda"
    perturb_cells = aggregate_cells(perturb_df, ["perturbation_group", "stress_lambda"])
    perturb_cells["panel"] = "perturbation_by_lambda"
    pd.concat([stress_cells, perturb_cells], ignore_index=True, sort=False).to_csv(
        table_dir / "task_family_heatmap_cells.csv", index=False
    )
    build_instruction_audit(rollout_risk).to_csv(
        table_dir / "task_instruction_classification.csv", index=False
    )

    stability_n = int(df_stab_summary["n"].sum()) if "n" in df_stab_summary.columns else 0
    summary = {
        "rebound_n": len(df_reb),
        "rebound_c_rec_mean": float(df_reb["c_rec_total"].mean()),
        "rebound_c_rec_std": float(df_reb["c_rec_total"].std()),
        "rebound_cliff_pct": float(df_reb["is_cliff"].mean() * 100.0),
        "stability_n": stability_n,
        "stability_beta_neigh_mean": float(df_stab_summary["beta_neigh_mean"].mean())
        if "beta_neigh_mean" in df_stab_summary.columns and not df_stab_summary.empty
        else float("nan"),
        "stability_beta_out_mean": float(df_stab_summary["beta_out_mean"].mean())
        if "beta_out_mean" in df_stab_summary.columns and not df_stab_summary.empty
        else float("nan"),
        "ge_n": len(df_ge),
        "ge_stress_levels": sorted(df_ge["stress_lambda"].unique().tolist()),
        "ge_task_families": sorted(df_ge["task_family"].unique().tolist()),
        "ge_margin_available": bool(df_ge["margin_available"].any()),
    }
    pd.DataFrame([summary]).to_csv(table_dir / "expq1_aggregated_stats.csv", index=False)
    print(f"[export] Wrote tables to {table_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Input Analysis_Data directory.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for tables.")
    args = parser.parse_args()
    summary = export_all_tables(args.data_dir, args.out_dir)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
