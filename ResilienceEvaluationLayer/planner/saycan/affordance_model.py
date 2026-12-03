"""SayCan affordance grounding."""

import math
import numpy as np


class AffordanceModel:
    def __init__(self, env_interface, config=None):
        self.env_interface = env_interface
        self.sim = getattr(env_interface, "sim", None)
        self.config = config or {}
        self.max_nav_distance = float(self.config.get("max_nav_distance", 20.0))
        self.pick_distance_thresh = float(self.config.get("pick_distance_thresh", 2.0))
        self.visibility_check_enabled = bool(self.config.get("visibility_check_enabled", True))

    def get_affordance(self, skill_name, target_name, agent_id):
        return self.get_affordance_with_details(skill_name, target_name, agent_id)[0]

    def get_affordance_with_details(self, skill_name, target_name, agent_id):
        handlers = {
            "navigate": self._navigate, "pick": self._pick, "place": self._place,
            "open": self._interact, "close": self._interact,
            "clean": self._interact, "fill": self._interact, "pour": self._interact,
            "poweron": self._interact, "poweroff": self._interact,
        }
        skill = skill_name.lower()
        arguments = [argument.strip() for argument in target_name.split(",")]
        details = {
            "score_source": "saycan", "skill_type": skill,
            "arguments": arguments, "agent_id": agent_id,
        }
        if skill in {"wait", "done"}:
            return 1.0, details | {"reason": "terminal_or_idle_skill"}
        handler = handlers.get(skill)
        if handler is None:
            return 0.0, details | {"failure_reason": "unsupported_skill"}
        score, observed = handler(arguments, agent_id)
        return score, details | observed

    def _node(self, name, agent_id):
        graph = getattr(self.env_interface, "world_graph", {}).get(agent_id)
        if graph is None or not name:
            return None
        try:
            return graph.get_node_from_name(name)
        except (KeyError, ValueError):
            return None

    def _positions(self, name, agent_id):
        node = self._node(name, agent_id)
        target = getattr(node, "properties", {}).get("translation")
        if target is None:
            target = getattr(node, "properties", {}).get("position")
        if self.sim is None or target is None:
            return None, None
        try:
            agent = self.sim.agents_mgr[agent_id].articulated_agent.base_pos
        except (AttributeError, IndexError, KeyError):
            return None, None
        return np.asarray(agent, dtype=float), np.asarray(target, dtype=float)

    def _holding(self, agent_id):
        try:
            manager = self.sim.agents_mgr[agent_id].grasp_mgr
            return bool(manager.is_grasped), manager.snap_idx
        except (AttributeError, IndexError, KeyError):
            return None, None

    def _object_id(self, name, agent_id):
        node = self._node(name, agent_id)
        object_id = getattr(node, "sim_obj_id", None)
        if object_id is not None:
            return object_id
        handle = getattr(node, "sim_handle", None)
        if handle and self.sim is not None:
            obj = self.sim.get_rigid_object_manager().get_object_by_handle(handle)
            if obj is None:
                obj = self.sim.get_articulated_object_manager().get_object_by_handle(handle)
            return getattr(obj, "object_id", None)
        return None

    def _visibility(self, target, agent, name, agent_id):
        if not self.visibility_check_enabled:
            return True, {"visibility_check": "disabled_by_config"}
        object_id = self._object_id(name, agent_id)
        if object_id is None:
            return False, {"visibility_check": "missing_object_identity"}
        from habitat.datasets.rearrange.navmesh_utils import snap_point_is_occluded
        import magnum as mn

        ignored = []
        for articulated in self.sim.agents_mgr.articulated_agents_iter:
            ignored.append(articulated.sim_obj.object_id)
            ignored.extend(getattr(articulated.sim_obj, "link_object_ids", {}))
        occluded = snap_point_is_occluded(
            target=mn.Vector3(*target), snap_point=mn.Vector3(*agent), height=1.3,
            sim=self.sim, target_object_ids=[object_id], ignore_object_ids=ignored,
        )
        return not occluded, {"visibility_check": "raycast", "visibility": not occluded}

    def _proximity(self, name, agent_id):
        agent, target = self._positions(name, agent_id)
        if agent is None or target is None:
            return False, {"failure_reason": "unknown_position"}
        distance = float(np.linalg.norm(agent - target))
        if not math.isfinite(distance) or distance > self.pick_distance_thresh:
            return False, {"distance": distance, "failure_reason": "target_out_of_reach"}
        visible, details = self._visibility(target, agent, name, agent_id)
        return visible, {"distance": distance, **details}

    def _navigate(self, arguments, agent_id):
        agent, target = self._positions(arguments[0], agent_id)
        if agent is None or target is None:
            return 0.0, {"failure_reason": "unknown_position"}
        pathfinder = getattr(self.sim, "pathfinder", None)
        if pathfinder is None:
            return 0.0, {"failure_reason": "navigation_mesh_unavailable"}
        import habitat_sim

        path = habitat_sim.ShortestPath()
        path.requested_start = agent
        path.requested_end = pathfinder.snap_point(target)
        if not pathfinder.find_path(path):
            return 0.0, {"reachability": False, "failure_reason": "unreachable_target"}
        distance = float(path.geodesic_distance)
        if not math.isfinite(distance) or distance > self.max_nav_distance:
            return 0.0, {"distance": distance, "failure_reason": "path_exceeds_distance_limit"}
        return math.exp(-0.1 * distance), {"distance": distance, "reachability": True}

    def _pick(self, arguments, agent_id):
        holding, _ = self._holding(agent_id)
        if holding is None or holding:
            return 0.0, {"failure_reason": "grasp_state_unknown" if holding is None else "hands_occupied"}
        possible, details = self._proximity(arguments[0], agent_id)
        return float(possible), details

    def _place(self, arguments, agent_id):
        if len(arguments) < 3:
            return 0.0, {"failure_reason": "place_requires_object_relation_receptacle"}
        object_name, relation, receptacle = arguments[:3]
        holding, held_id = self._holding(agent_id)
        object_id = self._object_id(object_name, agent_id)
        if not holding or object_id is None or held_id != object_id:
            return 0.0, {"failure_reason": "requested_object_is_not_held"}
        possible, details = self._proximity(receptacle, agent_id)
        return float(possible), {**details, "held_object": object_name, "receptacle": receptacle, "relation": relation}

    def _interact(self, arguments, agent_id):
        possible, details = self._proximity(arguments[0], agent_id)
        return float(possible), details
