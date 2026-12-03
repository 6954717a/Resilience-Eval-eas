"""SayCan policy combining language likelihood ("Say") with affordance scores ("Can")."""

import json
import logging
import math
from typing import Any, Dict, List, Optional

from habitat_llm.planner.saycan.affordance_model import (AffordanceModel)
from habitat_llm.planner.saycan.candidate_scorer import CandidateScorer
from habitat_llm.planner.saycan.stability_monitor import StabilityMonitor
from .prompts import SAYCAN_SYSTEM_PROMPT
from .language_scores import score_continuations

logger = logging.getLogger(__name__)


class SayCanPolicy:
    """
    Combine conditional language likelihood with observed-state feasibility.
    
    Core Formula: Total Score = P(Say) × P(Can)
    
    Pipeline:
    1. "Say": Get top-K candidate actions from LLM with conditional likelihood scores
    2. "Can": Calculate affordance (feasibility) for each candidate
    3. Fuse: Multiply Say × Can to get total score
    4. Select: Choose action with highest total score
    5. Stability Check: If best score < threshold, trigger fallback action
    """

    def __init__(self, config, env_interface):
        self.saycan_config = config
        self.num_candidates = int(config.get("num_candidates", 5))
        if self.num_candidates < 1:
            raise ValueError("saycan.num_candidates must be positive.")
        self.affordance_model = AffordanceModel(env_interface, config.get("affordance", {}))
        self.candidate_scorer = CandidateScorer(self.affordance_model, config)
        self.stability_monitor = StabilityMonitor(config)

    def generate(self, planner, prompt_override: Optional[str] = None, generation_args=None) -> str:
        """
        Generate one grounded skill response through the shared method lifecycle.
        
        The method registry invokes this policy for an enabled SayCan run.
        
        Args:
            prompt_override: Optional resolved prompt for candidate scoring
            
        Returns:
            Formatted action response string with thought trace
        """
        if not planner.agents:
            raise ValueError("SayCan requires an acting agent.")
        agent_id = planner.agents[0].uid
        # 1. "Say": Get candidates from LLM
        prompt = planner.build_generation_prompt(prompt_override)
        if not isinstance(prompt, str):
            raise ValueError("SayCan likelihood scoring requires a text prompt.")
        candidates = self._get_say_candidates(planner, prompt, generation_args)
        if candidates:
            prefix = prompt.rstrip() + "\nNext skill:\n"
            actions = [candidate["action"] for candidate in candidates]
            logprobs, source = score_continuations(planner.llm, prefix, actions)
            for candidate, logprob in zip(candidates, logprobs):
                candidate["language_logprob"] = logprob
                candidate["language_score_source"] = source
        
        if not candidates:
            logger.warning("SayCan: No candidates generated. Fallback to Wait.")
            return self._format_action("Wait", "", agent_id)
        
        # 2. "Can": Score candidates using CandidateScorer
        scored_candidates = self.candidate_scorer.score_candidates(
            candidates=candidates,
            agent_id=agent_id,
            env_interface=planner.env_interface
        )
        
        if not scored_candidates:
            logger.warning("SayCan: No scored candidates. Fallback to Wait.")
            return self._format_action("Wait", "", agent_id)
        
        # 3. Select best candidate
        best_candidate = scored_candidates[0]
        
        # 4. Stability Check
        is_stable, action_to_take, reason = self.stability_monitor.check_stability(best_candidate)
        if best_candidate.total_logscore == -math.inf:
            is_stable, action_to_take, reason = False, "Wait", "Every candidate has zero grounded likelihood."
        
        # Track score for variance calculation
        self.stability_monitor.track_score(best_candidate.total_score)
        
        # 5. Record step data for analysis
        if planner.saycan_analyzer:
            planner.saycan_analyzer.record_step(
                step=planner.replanning_count,
                candidates=scored_candidates,
                selected=best_candidate if is_stable else None,
                stability_triggered=not is_stable,
                fallback_action=action_to_take if not is_stable else None,
            )
        
        # 6. Format response
        if not is_stable:
            # Stability violation: use fallback action
            thought = f"Thought: {reason}"
            action = self._format_action(action_to_take, "", agent_id)
            return f"{thought}\n{action}"
        
        # Stable: return best candidate
        thought = (
            f"Thought: SayCan selected '{best_candidate.action}' "
            f"(Score: {best_candidate.total_score:.2f}, "
            f"Say: {best_candidate.say_score:.2f}, "
            f"Can: {best_candidate.can_score:.2f})."
        )
        formatted_action = self._format_action_from_str(best_candidate.action, agent_id)
        
        return f"{thought}\n{formatted_action}"

    def _get_say_candidates(self, planner, prompt, generation_args=None) -> List[Dict[str, Any]]:
        configured = self.saycan_config.get("candidate_actions")
        if configured:
            candidates = [{"action": str(action)} for action in configured]
        else:
            response = planner.llm.generate(
                prompt + "\n" + SAYCAN_SYSTEM_PROMPT.format(num_candidates=self.num_candidates),
                stop=None, generation_args=generation_args,
            )
            candidates = self._parse_json_candidates(response)
        allowed = set(planner.agents[0].tools) | {"Done"}
        return [candidate for candidate in candidates if candidate["action"].split("[", 1)[0] in allowed]

    def _parse_json_candidates(self, text: str) -> List[Dict[str, Any]]:
        # raw_decode respects square brackets inside JSON action strings.
        decoder = json.JSONDecoder()
        for start, character in enumerate(text):
            if character != "[":
                continue
            try:
                candidates, _ = decoder.raw_decode(text[start:])
            except json.JSONDecodeError:
                continue
            if not isinstance(candidates, list):
                continue
            validated = []
            seen = set()
            for candidate in candidates:
                if not isinstance(candidate, dict) or not isinstance(candidate.get("action"), str):
                    continue
                action = candidate["action"].strip()
                skill, separator, args = action.partition("[")
                if not separator or not skill.isidentifier() or not args.endswith("]") or "[" in args or "]" in args[:-1]:
                    continue
                if action not in seen:
                    seen.add(action)
                    validated.append({"action": action})
            return validated[:int(self.num_candidates)]
        raise ValueError("SayCan candidate proposal must contain a JSON action array.")

    def _format_action(self, skill: str, args: str, agent_id: int) -> str:
        """
        Format action string for agent.
        
        Args:
            skill: Skill name (e.g., "Navigate")
            args: Action arguments (e.g., "kitchen")
            agent_id: Agent ID
            
        Returns:
            Formatted action string
        """
        return f"Agent_{agent_id}_Action: {skill}[{args}]\nAssigned!"

    def _format_action_from_str(self, action_str: str, agent_id: int) -> str:
        """Format a validated skill call for the acting agent."""
        return f"Agent_{agent_id}_Action: {action_str}\nAssigned!"

    def reset(self):
        self.stability_monitor.reset()
