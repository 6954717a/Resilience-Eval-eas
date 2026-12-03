"""Conditional continuation likelihoods for the SayCan language term."""

import math


def score_continuations(llm, prefix, actions):
    """Return summed conditional token log probabilities, one per action.

    A custom backend may implement ``score_continuations(prefix, actions)``.
    The existing vLLM client supports the OpenAI-compatible echo/logprobs API.
    Both paths expose actual model likelihoods and require complete evidence.
    """
    scorer = getattr(llm, "score_continuations", None)
    if callable(scorer):
        values = list(scorer(prefix, actions))
        source = "backend_conditional_token_logprobs"
    elif getattr(llm, "inference_mode", None) == "vllm":
        response = llm.session.post(
            llm.vllm_url,
            json={
                "model": llm.generation_params.engine,
                "prompt": [prefix + action for action in actions],
                "max_tokens": 0, "temperature": 0, "echo": True, "logprobs": 1,
            },
            timeout=60,
        )
        response.raise_for_status()
        choices = response.json().get("choices", [])
        by_index = {choice["index"]: choice for choice in choices}
        if len(choices) != len(actions) or set(by_index) != set(range(len(actions))):
            raise ValueError("Likelihood response must contain one unique choice per candidate.")
        values = [continuation_logprob(by_index[index], prefix, action) for index, action in enumerate(actions)]
        source = "vllm_echo_conditional_token_logprobs"
    else:
        raise ValueError(
            "SayCan requires a conditional likelihood backend: use vLLM echo/logprobs "
            "or implement score_continuations(prefix, actions)."
        )
    if len(values) != len(actions):
        raise ValueError("Language scores must align with every candidate.")
    scores = [float(value) for value in values]
    if any(math.isnan(value) or value > 0 for value in scores):
        raise ValueError("Conditional log probabilities must be <= 0 and defined.")
    return scores, source


def continuation_logprob(choice, prefix, action):
    """Sum candidate tokens from an echoed completion with verified offsets."""
    text = choice.get("text")
    if text != prefix + action:
        raise ValueError("Echoed likelihood text must exactly match the requested candidate.")
    evidence = choice.get("logprobs") or {}
    offsets = evidence.get("text_offset") or []
    values = evidence.get("token_logprobs") or []
    if len(offsets) != len(values) or not offsets:
        raise ValueError("Likelihood response requires aligned token offsets and log probabilities.")
    boundary = len(prefix)
    if boundary not in offsets:
        raise ValueError("Candidate boundary must align with an echoed token boundary.")
    if offsets != sorted(set(offsets)) or any(offset < 0 or offset >= len(text) for offset in offsets):
        raise ValueError("Token offsets must identify ordered positions in the echoed text.")
    selected = [value for offset, value in zip(offsets, values) if offset >= boundary]
    if not selected or any(value is None for value in selected):
        raise ValueError("Every candidate token requires its conditional log probability.")
    values = [float(value) for value in selected]
    if any(math.isnan(value) or value > 0 for value in values):
        raise ValueError("Candidate token log probabilities must be <= 0 and defined.")
    return sum(values)
