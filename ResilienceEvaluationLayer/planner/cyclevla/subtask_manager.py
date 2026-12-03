# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree

"""
Subtask Manager for CycleVLA.

This module implements:
- Subtask: Data structure representing a single subtask
- SubtaskManager: Manages task decomposition, progress estimation, and boundary detection

Reference: CycleVLA Paper (arxiv.org/abs/2601.02295)
- Section IV-A: Learning Stop and Progress Signals for Subtask Execution
- The paper uses LLM to decompose demonstrations into subtasks with precise
  start/end timestamps and language instructions.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Subtask:
    """
    Represents a single subtask in the CycleVLA framework.
    
    Corresponds to CycleVLA's subtask decomposition where each subtask
    has a description, preconditions, and postconditions.
    
    Attributes:
        idx: Subtask index (0-based)
        instruction: Brief action description (e.g., "grasp apple")
        preconditions: What must be true before starting
        postconditions: What will be true after completion
        expected_tools: Which tools will be used
        status: pending / active / completed / failed
        start_step: Step count when subtask started
        end_step: Step count when subtask ended (if completed)
    """
    idx: int
    instruction: str
    preconditions: List[str] = field(default_factory=list)
    postconditions: List[str] = field(default_factory=list)
    expected_tools: List[str] = field(default_factory=list)
    status: str = "pending"
    start_step: Optional[int] = None
    end_step: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "idx": self.idx,
            "instruction": self.instruction,
            "preconditions": self.preconditions,
            "postconditions": self.postconditions,
            "expected_tools": self.expected_tools,
            "status": self.status,
            "start_step": self.start_step,
            "end_step": self.end_step,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Subtask":
        """Create from dictionary."""
        return cls(
            idx=data.get("idx", 0),
            instruction=data.get("instruction", ""),
            preconditions=data.get("preconditions", []),
            postconditions=data.get("postconditions", []),
            expected_tools=data.get("expected_tools", []),
            status=data.get("status", "pending"),
            start_step=data.get("start_step"),
            end_step=data.get("end_step"),
        )


class SubtaskManager:
    """Track discrete completed skills and bounded subtask recovery.

    PARTNR's completed skill responses replace a trained VLA progress head.
    Tool coverage opens a verification boundary; the verifier checks actual
    postconditions before a subtask can advance.
    """

    def __init__(self, llm_client, config):
        self.llm_client = llm_client
        self.config = config
        self.progress_threshold = float(config.get("progress_threshold", 0.9))
        self.max_subtasks = int(config.get("max_subtasks", 10))
        self.max_retries = int(config.get("max_retries_per_subtask", 3))
        self.max_subtask_steps = int(config.get("max_subtask_planning_steps", 8))
        if self.max_subtasks < 1 or self.max_retries < 0 or self.max_subtask_steps < 1:
            raise ValueError("CycleVLA subtask and retry budgets must be valid positive bounds")
        if not 0 < self.progress_threshold <= 1:
            raise ValueError("CycleVLA progress_threshold must be in (0, 1]")
        self.reset()

    def reset(self):
        self.subtasks = []
        self.current_idx = 0
        self.step_count = 0
        self.retry_counts = {}
        self.execution_events = []
        self._seen_execution = set()
        self._successful_tools = set()

    def decompose_task(self, instruction, world_state, available_tools=None):
        tools = list(available_tools or [])
        if not tools:
            raise ValueError("CycleVLA decomposition requires the planner's actual tool list")
        prompt = (
            "Decompose this PARTNR task into atomic subtasks grounded in the supplied scene. "
            "Use only the available tools. Return a JSON array; each item contains instruction, "
            "preconditions (string list), postconditions (nonempty string list), and "
            "expected_tools (nonempty string list). Preserve all task requirements. "
            f"Use at most {self.max_subtasks} subtasks.\n"
            + json.dumps({"task": instruction, "world_state": world_state,
                          "available_tools": tools}, default=str)
        )
        response = self.llm_client.generate(prompt, stop=None)
        match = re.search(r"\[[\s\S]*\]", response)
        if match is None:
            raise ValueError("CycleVLA decomposition must return a JSON array")
        data = json.loads(match.group())
        if not isinstance(data, list) or not 1 <= len(data) <= self.max_subtasks:
            raise ValueError("CycleVLA decomposition exceeded its bounded subtask contract")
        subtasks = []
        for idx, item in enumerate(data):
            if not isinstance(item, dict) or not str(item.get("instruction", "")).strip():
                raise ValueError(f"CycleVLA subtask {idx} requires an instruction")
            for field_name in ("preconditions", "postconditions", "expected_tools"):
                values = item.get(field_name)
                if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() for value in values):
                    raise ValueError(f"CycleVLA subtask {idx} requires {field_name} as strings")
            if not item["postconditions"] or not item["expected_tools"]:
                raise ValueError(f"CycleVLA subtask {idx} requires postconditions and tools")
            if set(item["expected_tools"]) - set(tools):
                raise ValueError(f"CycleVLA subtask {idx} references unavailable tools")
            subtasks.append(Subtask(idx=idx, instruction=item["instruction"],
                                    preconditions=item["preconditions"], postconditions=item["postconditions"],
                                    expected_tools=item["expected_tools"]))
        self.subtasks = subtasks
        self.current_idx = 0
        self.subtasks[0].status = "active"
        self.subtasks[0].start_step = self.step_count
        return self.subtasks

    def record_execution(self, actions, responses):
        """Record completed skill observations once, including delayed failures."""
        for agent, response in responses.items():
            if not response or "still in progress" in str(response).lower():
                continue
            action = actions.get(agent)
            if not action or str(action[0]).lower() == "wait":
                continue
            signature = (self.step_count, agent, str(action), str(response))
            if signature in self._seen_execution:
                continue
            self._seen_execution.add(signature)
            failed = any(word in str(response).lower() for word in ("fail", "error", "cannot", "unable"))
            successful = "success" in str(response).lower() and not failed
            if successful:
                self._successful_tools.add(action[0])
            self.execution_events.append({"agent": agent, "action": list(action),
                                          "response": str(response), "failed": failed,
                                          "successful": successful})

    def estimate_progress(self, subtask, action_history, world_state):
        expected = set(subtask.expected_tools)
        return len(expected & self._successful_tools) / len(expected) if expected else 0.0

    def boundary_reason(self, subtask):
        if any(event["failed"] for event in self.execution_events):
            return "execution_failure"
        critical = {"pick", "place", "open", "close", "rearrange"}
        if any(str(event["action"][0]).lower() in critical for event in self.execution_events):
            return "critical_skill_completion"
        if self.is_boundary(self.estimate_progress(subtask, [], {})):
            return "expected_skills_completed"
        if self.step_count - (subtask.start_step or 0) >= self.max_subtask_steps:
            return "subtask_budget"
        return None

    def is_boundary(self, progress, threshold=None):
        return progress >= (self.progress_threshold if threshold is None else threshold)

    def clear_execution_events(self):
        self.execution_events = []
        self._seen_execution.clear()

    def mark_complete(self, subtask_idx):
        if subtask_idx != self.current_idx or self.get_current_subtask() is None:
            raise ValueError("Only the active CycleVLA subtask can complete")
        subtask = self.subtasks[subtask_idx]
        subtask.status, subtask.end_step = "completed", self.step_count
        self.current_idx = subtask_idx + 1
        self.clear_execution_events()
        self._successful_tools.clear()
        following = self.get_current_subtask()
        if following is not None:
            following.status, following.start_step = "active", self.step_count

    def mark_failed(self, subtask_idx):
        self.subtasks[subtask_idx].status = "failed"
        self.subtasks[subtask_idx].end_step = self.step_count

    def get_current_subtask(self):
        return self.subtasks[self.current_idx] if self.current_idx < len(self.subtasks) else None

    def advance_step(self):
        self.step_count += 1

    def rollback_to(self, subtask_idx):
        if not 0 <= subtask_idx <= self.current_idx < len(self.subtasks):
            raise ValueError("CycleVLA recovery targets the active or an earlier subtask")
        if self.retry_counts.get(subtask_idx, 0) >= self.max_retries:
            return False
        self.retry_counts[subtask_idx] = self.retry_counts.get(subtask_idx, 0) + 1
        for subtask in self.subtasks[subtask_idx:]:
            subtask.status = "active" if subtask.idx == subtask_idx else "pending"
            subtask.end_step = None
            subtask.start_step = self.step_count if subtask.idx == subtask_idx else None
        self.current_idx = subtask_idx
        self.clear_execution_events()
        self._successful_tools.clear()
        return True

    def get_subtask_summary(self):
        return "\n".join(f"{subtask.idx}: {subtask.instruction} ({subtask.status})" for subtask in self.subtasks)

    def to_dict(self):
        return {"subtasks": [subtask.to_dict() for subtask in self.subtasks],
                "current_idx": self.current_idx, "step_count": self.step_count,
                "retry_counts": dict(self.retry_counts)}

    @classmethod
    def from_dict(cls, data, llm_client, config):
        manager = cls(llm_client, config)
        manager.subtasks = [Subtask.from_dict(item) for item in data.get("subtasks", [])]
        manager.current_idx = data.get("current_idx", 0)
        manager.step_count = data.get("step_count", 0)
        manager.retry_counts = {int(key): value for key, value in data.get("retry_counts", {}).items()}
        return manager
