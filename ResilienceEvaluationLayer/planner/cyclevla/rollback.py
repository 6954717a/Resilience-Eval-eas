"""Cognitive rollback tool for CycleVLA.

Saves planner context (prompt, trace) at subtask boundaries and restores
context with backtrack guidance when recovery is triggered.
"""

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


@dataclass
class CheckpointData:
    """
    Snapshot of planner state at subtask start.
    
    Used for cognitive backtracking - restoring the planner's
    context to a previous state when backtracking.
    """
    prompt: str
    trace: str
    replanning_count: int
    world_state_summary: Dict[str, Any] = field(default_factory=dict)
    graph_snapshot_hash: str = ""
    subtask_idx: int = 0
    step_count: int = 0
    prompt_base: str = ""
    prompt_history: list = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize checkpoint."""
        return {
            "prompt_length": len(self.prompt),
            "trace_length": len(self.trace),
            "replanning_count": self.replanning_count,
            "graph_snapshot_hash": self.graph_snapshot_hash,
            "subtask_idx": self.subtask_idx,
            "step_count": self.step_count,
        }


class CognitiveRollbackTool:
    """Cognitive backtracking tool for CycleVLA.

    Restores planner prompt and trace to a saved subtask checkpoint and injects
    backtrack guidance when recovery is triggered.
    """
    
    # Backtrack guidance template
    BACKTRACK_GUIDANCE_TEMPLATE = '''[CycleVLA Backtrack Notice]
A potential failure was detected in a later subtask. The planning context has been 
restored to Subtask {target_idx}: "{target_instruction}".

Failure Context:
- Backtracked from Subtask {from_idx}
- Reason: {reason}
- VLM confidence: {confidence}

Recovery Guidance:
Please reconsider the approach from this point. Consider:
1. What might have gone wrong after this subtask?
2. Are there alternative methods to achieve the same goal?
3. Should preconditions be verified more carefully?

Continue planning from Subtask {target_idx}.'''
    
    def __init__(self, planner: Any):
        """
        Initialize CognitiveRollbackTool.
        
        Args:
            planner: LLMPlanner instance to manage checkpoints for
        """
        self.planner = planner
        self.checkpoints: Dict[int, CheckpointData] = {}
        
        # Statistics
        self.rollback_count = 0
        self.checkpoint_count = 0
    
    def save_checkpoint(
        self, 
        subtask_idx: int, 
        world_state: Dict[str, Any],
        step_count: int = 0
    ):
        """
        Save checkpoint at subtask start.
        
        Called when entering a new subtask to save the planner's
        current context for potential future rollback.
        
        Args:
            subtask_idx: Index of the subtask starting
            world_state: Current world state dictionary
            step_count: Current step count
        """
        self.checkpoints[subtask_idx] = CheckpointData(
            prompt=copy.deepcopy(self.planner.curr_prompt),
            trace=copy.deepcopy(self.planner.trace),
            replanning_count=self.planner.replanning_count,
            world_state_summary=self._summarize_world_state(world_state),
            graph_snapshot_hash=str(world_state.get("graph_snapshot_hash", "")),
            subtask_idx=subtask_idx,
            step_count=step_count,
            prompt_base=getattr(getattr(self.planner, "prompt_builder", None), "base_prompt", ""),
            prompt_history=copy.deepcopy(getattr(getattr(self.planner, "prompt_builder", None), "prompt_history", [])),
        )
        self.checkpoint_count += 1
        
        logger.debug(
            f"Saved checkpoint for subtask {subtask_idx}, "
            f"prompt_len={len(self.planner.curr_prompt)}, "
            f"trace_len={len(self.planner.trace)}"
        )
    
    def _summarize_world_state(self, world_state: Dict[str, Any]) -> Dict[str, Any]:
        """Create a compact summary of world state for checkpoint."""
        summary = {}
        
        if world_state.get("agent_holding"):
            summary["agent_holding"] = world_state["agent_holding"]
        if world_state.get("graph_snapshot_hash"):
            summary["graph_snapshot_hash"] = world_state["graph_snapshot_hash"]
        
        if world_state.get("objects"):
            # Just store object names and locations
            summary["object_locations"] = {
                name: info.get("location", "unknown")
                for name, info in list(world_state.get("objects", {}).items())[:10]
            }
        
        return summary
    
    def rollback_to(
        self, 
        subtask_idx: int,
        from_subtask_idx: Optional[int] = None,
        reason: str = "VLM predicted failure",
        confidence: str = "medium",
        subtask_instruction: str = ""
    ) -> bool:
        """
        Rollback to specified subtask's checkpoint.
        
        This is the core cognitive backtracking method:
        1. Restore prompt and trace from checkpoint
        2. Inject backtrack guidance
        
        Args:
            subtask_idx: Target subtask index to rollback to
            from_subtask_idx: Subtask where failure was detected (for logging)
            reason: Reason for backtrack
            confidence: VLM confidence level
            subtask_instruction: Instruction of target subtask (for guidance)
        
        Returns:
            True if rollback successful, False if checkpoint not found
        """
        if subtask_idx not in self.checkpoints:
            logger.warning(f"No checkpoint found for subtask {subtask_idx}")
            return False
        
        cp = self.checkpoints[subtask_idx]
        
        # Restore planning history; retain the executed trace and current world.
        builder = getattr(self.planner, "prompt_builder", None)
        if builder is not None and self.planner.use_prompt_builder:
            builder.base_prompt = cp.prompt_base
            builder.prompt_history = copy.deepcopy(cp.prompt_history)
            self.planner._refresh_prompt()
        else:
            self.planner.curr_prompt = cp.prompt
        
        # Build and inject backtrack guidance
        guidance = self.BACKTRACK_GUIDANCE_TEMPLATE.format(
            target_idx=subtask_idx,
            target_instruction=subtask_instruction or f"Subtask {subtask_idx}",
            from_idx=from_subtask_idx if from_subtask_idx is not None else "later",
            reason=reason,
            confidence=confidence,
        )
        
        world_state = self.planner.perception_connector.extract_world_state(self.planner.env_interface)
        import json
        guidance += "\nCurrent semantic state for recovery actions:\n" + json.dumps(world_state, default=str)
        self.planner.add_method_feedback("CycleVLA Semantic Recovery", guidance)
        if not hasattr(self.planner, "cyclevla_events"):
            self.planner.cyclevla_events = []
        self.planner.cyclevla_events.append(
            {
                "event": "rollback",
                "target_subtask_idx": subtask_idx,
                "from_subtask_idx": from_subtask_idx,
                "reason": reason,
                "confidence": confidence,
                "graph_snapshot_hash": cp.graph_snapshot_hash,
                "current_graph_snapshot_hash": world_state.get("graph_snapshot_hash", ""),
                "recovery_mode": "planning_context_with_current_world",
            }
        )

        # Update statistics
        self.rollback_count += 1
        
        logger.info(
            f"Cognitive rollback to subtask {subtask_idx} from {from_subtask_idx}, "
            f"reason: {reason}"
        )
        
        return True
    
    def clear_checkpoints_after(self, subtask_idx: int):
        """
        Remove checkpoints after given index.
        
        Called after rollback to clean up invalid future checkpoints.
        
        Args:
            subtask_idx: Keep checkpoints up to and including this index
        """
        to_remove = [k for k in self.checkpoints if k > subtask_idx]
        for k in to_remove:
            del self.checkpoints[k]
        
        if to_remove:
            logger.debug(f"Cleared {len(to_remove)} checkpoints after subtask {subtask_idx}")
    
    def has_checkpoint(self, subtask_idx: int) -> bool:
        """Check if checkpoint exists for subtask."""
        return subtask_idx in self.checkpoints
    
    def get_checkpoint_info(self, subtask_idx: int) -> Optional[Dict[str, Any]]:
        """Get info about a checkpoint without restoring it."""
        if subtask_idx not in self.checkpoints:
            return None
        return self.checkpoints[subtask_idx].to_dict()
    
    def get_all_checkpoints(self) -> Dict[int, Dict[str, Any]]:
        """Get info about all checkpoints."""
        return {
            idx: cp.to_dict() 
            for idx, cp in self.checkpoints.items()
        }
    
    def reset(self):
        """Reset all checkpoints for new episode."""
        self.checkpoints.clear()
        self.rollback_count = 0
        self.checkpoint_count = 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get rollback statistics."""
        return {
            "checkpoint_count": self.checkpoint_count,
            "rollback_count": self.rollback_count,
            "active_checkpoints": len(self.checkpoints),
        }
