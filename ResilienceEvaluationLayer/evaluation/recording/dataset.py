"""Dataset and recorded-evidence readers, plus deterministic episode sampling."""
from __future__ import annotations
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence
from habitat_llm.evaluation.contracts.tasks import TASK_FAMILY_PRIORITY, infer_task_family

def load_dataset(dataset_path: str | Path) -> Dict[str, Any]:
    dataset_path = Path(dataset_path)
    opener = gzip.open if dataset_path.suffix == ".gz" else open
    with opener(dataset_path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, MutableMapping):
        raise ValueError(f"Dataset at `{dataset_path}` is not a mapping.")
    return dict(data)


def load_dataset_episodes(dataset_path: str | Path) -> List[Dict[str, Any]]:
    dataset = load_dataset(dataset_path)
    episodes = dataset.get("episodes", [])
    if not isinstance(episodes, list):
        raise ValueError(f"Dataset at `{dataset_path}` has invalid `episodes` content.")
    return episodes


def load_json(path: str | Path) -> Any:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parsed = json.loads(line)
            if isinstance(parsed, Mapping):
                records.append(dict(parsed))
    return records


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def iter_files(root: str | Path, pattern: str) -> List[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(root.rglob(pattern))


def stratified_episode_sample(
    episodes: Sequence[Dict[str, Any]],
    sample_size: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Sample episodes while preserving task-family proportions as closely as possible.
    """
    if sample_size <= 0:
        return []
    if sample_size >= len(episodes):
        return list(episodes)

    rng = random.Random(seed)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        grouped[infer_task_family(episode)].append(episode)

    for bucket in grouped.values():
        rng.shuffle(bucket)

    family_names = [name for name in TASK_FAMILY_PRIORITY if name in grouped]
    counts = {name: len(grouped[name]) for name in family_names}
    total = sum(counts.values())
    if total == 0:
        return []

    raw_targets = {
        name: sample_size * counts[name] / total
        for name in family_names
    }
    allocations = {
        name: min(counts[name], int(raw_targets[name]))
        for name in family_names
    }

    remaining = sample_size - sum(allocations.values())
    if remaining > 0:
        remainders = sorted(
            family_names,
            key=lambda name: (raw_targets[name] - allocations[name], counts[name]),
            reverse=True,
        )
        for name in remainders:
            if remaining <= 0:
                break
            if allocations[name] >= counts[name]:
                continue
            allocations[name] += 1
            remaining -= 1

    sampled: List[Dict[str, Any]] = []
    for name in family_names:
        sampled.extend(grouped[name][: allocations[name]])

    rng.shuffle(sampled)
    return sampled
