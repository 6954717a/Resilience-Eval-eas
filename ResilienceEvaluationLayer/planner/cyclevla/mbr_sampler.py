"""Density-pocket MBR action selection for CycleVLA."""

import math
from typing import Any, Dict, Optional


def canonical_actions(actions):
    """Preserve agent assignment, tool identity and ordered argument fields."""
    return tuple(
        (int(agent), str(action[0]).strip().lower(),
         tuple(part.strip().lower() for part in str(action[1] or "").split(",")))
        for agent, action in sorted(actions.items(), key=lambda item: int(item[0]))
    )


def action_distance(left, right):
    """Mean per-agent mismatch: half tool identity, half argument fields."""
    left = {agent: (tool, args) for agent, tool, args in left}
    right = {agent: (tool, args) for agent, tool, args in right}
    agents = set(left) | set(right)
    if not agents:
        return 0.0
    cost = 0.0
    for agent in agents:
        if agent not in left or agent not in right:
            cost += 1.0
            continue
        ltool, largs = left[agent]
        rtool, rargs = right[agent]
        width = max(len(largs), len(rargs))
        argument_cost = sum(
            (largs[i] if i < len(largs) else None) !=
            (rargs[i] if i < len(rargs) else None)
            for i in range(width)
        ) / max(1, width)
        cost += 0.5 * (ltool != rtool) + 0.5 * argument_cost
    return cost / len(agents)


def select_mbr_candidate(candidates, selector="density_medoid"):
    """Return selected index and auditable risk/pocket diagnostics.

    The pocket contains its center and r nearest other candidates. Ties use
    global expected distance, then sample order, for deterministic selection.
    """
    count = len(candidates)
    if count == 0:
        raise ValueError("MBR requires at least one valid candidate")
    if selector not in {"density_medoid", "global_medoid"}:
        raise ValueError(f"Unknown MBR selector: {selector}")
    distances = [[action_distance(a, b) for b in candidates] for a in candidates]
    risks = [sum(row) / count for row in distances]
    pocket = list(range(count))
    if selector == "density_medoid" and count > 2:
        neighbors = min(count - 1, max(2, min(4, math.isqrt(count))))
        radii = [sorted(row)[neighbors] for row in distances]
        center = min(range(count), key=lambda i: (radii[i], risks[i], i))
        pocket = sorted(range(count), key=lambda i: (distances[center][i], i))[:neighbors + 1]
    selected = min(pocket, key=lambda i: (
        sum(distances[i][j] for j in pocket) / len(pocket), risks[i], i
    ))
    return selected, {"selector": selector, "risk": risks[selected], "pocket": pocket,
                      "distance_matrix": distances, "valid_candidates": count}


class MBRActionSampler:
    """Sample bounded valid joint actions with explicit per-call randomness."""

    def __init__(self, planner: Any, config: Dict[str, Any]):
        self.planner = planner
        self.num_samples = int(config.get("mbr_num_samples", 8))
        self.temperature = float(config.get("mbr_temperature", 0.7))
        self.seed = int(config.get("mbr_seed", 0))
        self.selector = config.get("mbr_selector", "density_medoid")
        metric = config.get("distance_metric", "structured_action")
        if self.num_samples < 2 or self.temperature <= 0:
            raise ValueError("CycleVLA MBR requires at least two samples and positive temperature")
        if metric != "structured_action":
            raise ValueError("CycleVLA MBR requires distance_metric=structured_action")
        if self.selector not in {"density_medoid", "global_medoid"}:
            raise ValueError(f"Unknown MBR selector: {self.selector}")
        if getattr(planner.llm, "keep_message_history", False):
            raise ValueError("CycleVLA MBR requires explicit prompt history: set keep_message_history=False")
        mode = getattr(planner.llm, "inference_mode", None)
        if mode in {"hf", "rlm"}:
            raise ValueError("CycleVLA MBR requires a backend with per-call temperature and seed support: use vllm or OpenAIChat")
        self.reset_statistics()

    def sample_and_select(self, instruction, observations, world_graph,
                          current_subtask_instruction: Optional[str] = None):
        self.sample_count += 1
        prompt = self.planner.build_generation_prompt()
        samples, errors = [], []
        agents = {agent.uid for agent in self.planner.agents}
        tools = {name.lower() for name in self.planner.tool_list}
        for index in range(self.num_samples):
            response = self.planner.generate_action_response(
                prompt_override=prompt,
                generation_args={"temperature": self.temperature,
                                 "seed": self.seed + index},
            )
            response = self.planner.format_response(response)
            actions = self.planner.actions_parser(self.planner.agents, response, self.planner.params)
            if not actions or set(actions) != agents:
                errors.append(f"sample {index}: incomplete joint action")
                continue
            if any(len(action) < 3 or not action[0] or action[2]
                   or str(action[0]).lower() not in tools for action in actions.values()):
                errors.append(f"sample {index}: invalid tool or parser error")
                continue
            if all(str(action[0]).lower() in {"wait", "done"} for action in actions.values()):
                errors.append(f"sample {index}: recovery requires a productive action")
                continue
            samples.append((response, actions, canonical_actions(actions), self.seed + index))
        if len(samples) < 2:
            raise RuntimeError(f"CycleVLA MBR produced {len(samples)} valid candidates; " + "; ".join(errors))
        selected, diagnostics = select_mbr_candidate([sample[2] for sample in samples], self.selector)
        self.avg_consensus_distance = diagnostics["risk"]
        self.last_selection = dict(diagnostics, candidate_seeds=[sample[3] for sample in samples],
                                   selected_index=selected, rejected_candidates=errors)
        response, actions, _, _ = samples[selected]
        return response, [(action[0], action[1], str(agent)) for agent, action in sorted(actions.items())]

    def get_statistics(self):
        return {"sample_count": self.sample_count, "num_samples_per_call": self.num_samples,
                "temperature": self.temperature, "avg_consensus_distance": self.avg_consensus_distance,
                "mbr_selection": self.last_selection}

    def reset_statistics(self):
        self.sample_count = 0
        self.avg_consensus_distance = 0.0
        self.last_selection = {}
