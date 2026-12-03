"""Command-line entry point for clean StageBaseline estimation."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from .estimation.estimator import StageBaselineEstimator


logger = logging.getLogger(__name__)


def _discover_export_files(root: Path) -> List[Path]:
    patterns = ("*.json",)
    out: List[Path] = []
    for pat in patterns:
        out.extend(sorted(root.rglob(pat)))
    return out


def main() -> int:  # pragma: no cover - thin CLI wrapper
    import argparse

    parser = argparse.ArgumentParser(
        description="Estimate clean stage baselines from critic_exports."
    )
    parser.add_argument(
        "--exports",
        required=True,
        help="Directory containing manifest-bearing critic_exports/*.json files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the output stage_baseline.json",
    )
    parser.add_argument(
        "--tau-pln",
        type=float,
        default=0.1,
        help="Nominal per-event time for planning transitions (seconds).",
    )
    parser.add_argument(
        "--tau-per",
        type=float,
        default=0.1,
        help="Nominal per-event time for response events (seconds).",
    )
    parser.add_argument(
        "--tau-coord",
        type=float,
        default=0.1,
        help="Nominal per-event time for coordination events (seconds).",
    )
    parser.add_argument(
        "--family-override",
        type=str,
        default=None,
        help="Override task family for records missing the field.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    exports_root = Path(args.exports)
    if not exports_root.exists():
        logger.error("Exports directory does not exist: %s", exports_root)
        return 1
    export_paths = _discover_export_files(exports_root)
    if not export_paths:
        logger.error("No critic export JSON files found under %s", exports_root)
        return 1
    estimator = StageBaselineEstimator(
        tau_pln=args.tau_pln,
        tau_per=args.tau_per,
        tau_coord=args.tau_coord,
    )
    baselines, _episode_baselines, stats = estimator.estimate_grouped_from_exports(
        export_paths, family_override=args.family_override
    )
    if not baselines:
        logger.error(
            "No valid full-trajectory critic export produced a StageBaseline. "
            "Reasons: %s",
            stats.get("skipped_export_reasons", {}),
        )
        return 2
    out_path = estimator.write(
        baselines,
        args.output,
        metadata={"estimator_stats": stats},
    )
    logger.info("Wrote %d stage baselines -> %s", len(baselines), out_path)
    return 0
