"""Build bounded E/R/S corrective feedback and recent PARTNR execution history."""
from typing import Any, Dict, Optional

from .error_translator import ErrorTranslator
from .history_manager import ActionHistoryManager


class CoPALContextBuilder:
    def __init__(self, max_context_chars=300, include_history=True, history_steps=3, config=None):
        self.config = config or {}
        self.max_context_chars = int(max_context_chars)
        if self.max_context_chars < 80:
            raise ValueError("CoPAL context requires at least 80 characters for E/R/S feedback.")
        self.include_history = include_history
        self.history_steps = int(history_steps)
        translation_config = dict(self.config)
        translation_config["max_error_chars"] = min(
            int(self.config.get("max_error_chars", 150)), self.max_context_chars - len("[CoPAL] ")
        )
        self.error_translator = ErrorTranslator(translation_config)
        self.history_manager = ActionHistoryManager(
            max_history=int(self.config.get("max_history_steps", 10)),
            failure_window=int(self.config.get("failure_window", 5)),
            config=self.config,
        )

    def reset(self) -> None:
        self.history_manager.reset()

    def record_step(self, action: str, observation: str, success: bool, info: Optional[Dict[str, Any]] = None) -> None:
        self.history_manager.add_step(action, observation, success, extra_info=info)

    def build(self, failed_action: str, error_response: str, info=None, compact=False) -> str:
        feedback = self.error_translator.translate(failed_action, info or {}, error_response)
        if not feedback:
            return ""
        context = "[CoPAL] " + feedback
        if self.include_history and self.history_steps > 0 and not compact:
            history = self.history_manager.get_recent_context(n=self.history_steps)
            available = self.max_context_chars - len(context) - len("\nHistory: ")
            if history and available > 0:
                context += "\nHistory: " + history[:available]
        return context[:self.max_context_chars]

    def get_statistics(self) -> Dict[str, Any]:
        return self.history_manager.get_statistics()
