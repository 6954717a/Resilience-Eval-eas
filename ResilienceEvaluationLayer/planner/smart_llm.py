"""SMART-LLM task decomposition, coalition formation, and allocation."""
import json
from graphlib import TopologicalSorter, CycleError


def _json_call(planner, stage, schema, payload):
    prompt = (
        f"You are the SMART-LLM {stage} planner. Return one JSON object. "
        "Use the provided task, scene and robot capabilities. "
        f"Schema: {schema}\nInput: {json.dumps(payload, ensure_ascii=False)}"
    )
    text = planner.llm.generate(prompt, generation_args={"temperature": 0.0})
    planner.method_lifecycle.emit("after_generation", prompt, text)
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1])
    result = json.loads(stripped)
    if not isinstance(result, dict):
        raise ValueError(f"SMART-LLM {stage} must return a JSON object")
    return result


def validate_tasks(tasks, capabilities):
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("SMART-LLM requires a nonempty task decomposition")
    ids = [task["id"] for task in tasks]
    if any(not isinstance(key, str) or not key for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("SMART-LLM task ids must be unique strings")
    skills = {skill for agent_skills in capabilities.values() for skill in agent_skills}
    dependencies = {}
    for task in tasks:
        required = task["required_skills"]
        if not isinstance(required, list) or not required or not set(required) <= skills:
            raise ValueError(f"Task {task['id']} requires available PARTNR skills")
        if not isinstance(task.get("description"), str) or not task["description"].strip():
            raise ValueError("SMART-LLM tasks require a description")
        parents = task.get("depends_on", [])
        if not isinstance(parents, list) or not set(parents) <= set(ids):
            raise ValueError("SMART-LLM dependencies must name existing tasks")
        dependencies[task["id"]] = parents
    try:
        return list(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ValueError("SMART-LLM task dependencies must form a DAG") from exc


def validate_coalitions(tasks, coalitions, capabilities):
    if not isinstance(coalitions, dict) or set(coalitions) != {task["id"] for task in tasks}:
        raise ValueError("SMART-LLM requires one coalition for each task")
    for task in tasks:
        agents = coalitions[task["id"]]
        if not isinstance(agents, list) or not agents or len(set(agents)) != len(agents):
            raise ValueError("SMART-LLM coalitions require unique agents")
        if any(type(agent) is not int or agent not in capabilities for agent in agents):
            raise ValueError("SMART-LLM coalition contains an unknown agent")
        available = {skill for agent in agents for skill in capabilities[agent]}
        if not set(task["required_skills"]) <= available:
            raise ValueError(f"Coalition lacks skills required by {task['id']}")


def validate_allocation(tasks, coalitions, allocation, capabilities):
    if not isinstance(allocation, list) or len(allocation) != len(tasks):
        raise ValueError("SMART-LLM allocation must cover each task once")
    ids = [item["task_id"] for item in allocation]
    if len(set(ids)) != len(ids) or set(ids) != {task["id"] for task in tasks}:
        raise ValueError("SMART-LLM allocation must cover each task once")
    assigned = {item["task_id"]: item["agent_ids"] for item in allocation}
    validate_coalitions(tasks, assigned, capabilities)
    positions = {key: index for index, key in enumerate(ids)}
    for task in tasks:
        if not set(assigned[task["id"]]) <= set(coalitions[task["id"]]):
            raise ValueError("SMART-LLM allocation must use the selected coalition")
        if any(positions[parent] >= positions[task["id"]] for parent in task.get("depends_on", [])):
            raise ValueError("SMART-LLM allocation must respect task dependencies")


def reset_smart_llm(planner):
    planner.smart_llm_plan = None


def generate_smart_llm(planner, instruction):
    if planner.smart_llm_plan is None:
        capabilities = {agent.uid: sorted(agent.tools) for agent in planner.agents}
        payload = {
            "instruction": instruction,
            "capabilities": capabilities,
            "scene_and_context": planner.curr_prompt,
        }
        tasks = _json_call(
            planner, "task decomposition",
            '{"tasks":[{"id":"t1","description":"...","required_skills":["Pick"],"depends_on":[]}]}',
            payload,
        )["tasks"]
        validate_tasks(tasks, capabilities)
        payload["tasks"] = tasks
        coalitions = _json_call(
            planner, "coalition formation",
            '{"coalitions":{"t1":[0]}}; use the minimum team that covers every required skill',
            payload,
        )["coalitions"]
        validate_coalitions(tasks, coalitions, capabilities)
        payload["coalitions"] = coalitions
        allocation = _json_call(
            planner, "task allocation",
            '{"allocation":[{"task_id":"t1","agent_ids":[0]}]}; order tasks by dependencies',
            payload,
        )["allocation"]
        validate_allocation(tasks, coalitions, allocation, capabilities)
        planner.smart_llm_plan = {"tasks": tasks, "coalitions": coalitions, "allocation": allocation}
    planner.enqueue_context_update(
        "SMART-LLM Allocation",
        json.dumps(planner.smart_llm_plan, ensure_ascii=False)
        + "\nUse execution feedback to select the next unfinished task and its assigned agents.",
    )
    return planner.generate_action_response()


def collect_smart_llm_info(planner, info):
    info["smart_llm"] = {
        "method": "smart_llm",
        "plan": planner.smart_llm_plan,
    }
