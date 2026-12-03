"""Candidate proposal prompt; scoring uses conditional token likelihoods."""

SAYCAN_SYSTEM_PROMPT = """List up to {num_candidates} executable next skill calls for this instruction.
Use only the available tool names and observed entity names. Include Done[] when the task is complete.
Return a JSON array of objects containing only an action string.
Example: [{{"action": "Navigate[kitchen_table]"}}, {{"action": "Pick[apple]"}}]
"""
