"""CycleVLA subtask verification."""

import json
import re


class CycleVLMPredictor:
    """Verify subtask progress and backtracking decisions."""

    def __init__(self, llm_client, config):
        self.llm_client = llm_client
        self.config = config
        self.observation_mode = config.get("observation_mode", "semantic_state")
        if config.get("use_images", False) or self.observation_mode != "semantic_state":
            raise ValueError("CycleVLA verifier requires observation_mode=semantic_state")
        if not callable(getattr(llm_client, "generate", None)):
            raise TypeError("CycleVLA verifier requires a planner LLM generate API")
        self.max_attempts = int(config.get("verification_attempts", 2))
        if self.max_attempts < 1 or self.max_attempts > 3:
            raise ValueError("CycleVLA verification_attempts must be between 1 and 3")
        self.reset_statistics()

    def predict_and_plan(self, observations, current_subtask, subtask_list, progress,
                         world_state=None, action_history=None):
        self.prediction_count += 1
        payload = {"subtask": current_subtask.to_dict(),
                   "subtasks": [subtask.to_dict() for subtask in subtask_list],
                   "skill_coverage": progress, "world_state": world_state or {},
                   "completed_skills": action_history or [],
                   "observation_mode": self.observation_mode}
        prompt = (
            "Verify the active PARTNR subtask using the CURRENT semantic world state and completed skill feedback. "
            "Tool coverage is a boundary trigger, not proof of postconditions. "
            "Choose continue when more work is needed; complete only when observed evidence supports every "
            "postcondition; backtrack when a precondition failed, choosing the earliest earlier/current "
            "subtask that restores it. Physical objects keep their CURRENT state during recovery. "
            "Return one JSON object with decision (continue/complete/backtrack), target_subtask "
            "(integer for backtrack, null otherwise), postconditions_satisfied (boolean), and "
            "evidence (nonempty text grounded in the supplied state/feedback).\n"
            + json.dumps(payload, default=str)
        )
        error = None
        for attempt in range(self.max_attempts):
            response = self.llm_client.generate(prompt, stop=None)
            try:
                assessment = self._parse_assessment(response, current_subtask.idx)
                break
            except (ValueError, TypeError, KeyError) as exc:
                error = exc
                prompt += "\nReturn the required JSON schema. Validation error: " + str(exc)
        else:
            raise RuntimeError(f"CycleVLA verifier exhausted {self.max_attempts} schema attempts: {error}") from error
        self.last_assessment = assessment
        decision = assessment["decision"]
        if decision == "backtrack":
            self.backtrack_count += 1
        elif decision == "complete":
            self.transit_count += 1
        return decision, assessment["target_subtask"]

    @staticmethod
    def _parse_assessment(response, current_index):
        match = re.search(r"\{[\s\S]*\}", response)
        if match is None:
            raise ValueError("Expected a JSON object")
        data = json.loads(match.group())
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        if data.get("decision") not in {"continue", "complete", "backtrack"}:
            raise ValueError("decision must be continue, complete or backtrack")
        if type(data.get("postconditions_satisfied")) is not bool:
            raise ValueError("postconditions_satisfied must be a boolean")
        if not isinstance(data.get("evidence"), str) or not data["evidence"].strip():
            raise ValueError("Observed evidence is required")
        target = data.get("target_subtask")
        if data["decision"] == "backtrack":
            if type(target) is not int or not 0 <= target <= current_index:
                raise ValueError("Recovery target must be an earlier/current subtask")
        elif target is not None:
            raise ValueError("Only backtrack accepts a target_subtask")
        if data["decision"] == "complete" and not data["postconditions_satisfied"]:
            raise ValueError("Completion requires verified postconditions")
        return data

    def get_statistics(self):
        return {"prediction_count": self.prediction_count, "transit_count": self.transit_count,
                "backtrack_count": self.backtrack_count,
                "backtrack_rate": self.backtrack_count / max(1, self.prediction_count),
                "observation_mode": self.observation_mode, "last_assessment": self.last_assessment}

    def reset_statistics(self):
        self.prediction_count = 0
        self.transit_count = 0
        self.backtrack_count = 0
        self.last_assessment = {}
