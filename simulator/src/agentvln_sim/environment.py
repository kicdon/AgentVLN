"""HA-VLN inference environment and online geometry RPCs."""
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Dict, Optional, Union

import habitat
import habitat_sim
import numpy as np
from habitat import Config, Dataset
from habitat.core.simulator import Observations
from habitat.tasks.utils import cartesian_to_polar
from habitat.utils.geometry_utils import quaternion_rotate_vector

from .humans import HAVLNCE


class VLNCEInferenceEnv(habitat.RLEnv):
    def __init__(self, config: Config, dataset: Optional[Dataset] = None):
        super().__init__(config.TASK_CONFIG, dataset)

    def get_reward_range(self):
        return (0.0, 0.0)

    def get_reward(self, observations: Observations):
        return 0.0

    def get_done(self, observations: Observations):
        return self._env.episode_over

    def get_info(self, observations: Observations):
        agent_state = self._env.sim.get_agent_state()
        heading_vector = quaternion_rotate_vector(
            agent_state.rotation.inverse(), np.array([0, 0, -1])
        )
        heading = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]

        return {
            "position": agent_state.position.tolist(),
            "heading": heading,
            "stop": self._env.task.is_stop_called,
        }


class HAVLNCEInferenceEnv(VLNCEInferenceEnv):
    def __init__(self, config: Config, dataset: Optional[Dataset] = None):
        super().__init__(config, dataset)
        if config.TASK_CONFIG.SIMULATOR.ADD_HUMAN:
            # Initialize simulator resources
            self.havlnce_tool = HAVLNCE(config.TASK_CONFIG, self._env._sim)

    def reset(self) -> Observations:
        r"""Resets the environments and returns the initial observations.

        :return: initial observations from the environment.
        """
        self._agentvln_geometry_follower = None
        if self._env._config.SIMULATOR.ADD_HUMAN:
            self.havlnce_tool.reset()

        observations = super().reset()

        return observations
    def get_info(self, observations: Observations):
        # 保留原有 position、heading、stop。
        info = super().get_info(observations)
        state = self._env.sim.get_agent_state()

        def direction(rotation, vector):
            return [
                float(v)
                for v in quaternion_rotate_vector(
                    rotation,
                    np.asarray(vector, dtype=float),
                )
            ]

        # Habitat 中机器人局部前方是 -Z。
        info["agent_forward"] = direction(
            state.rotation, [0.0, 0.0, -1.0]
        )
        info["collided"] = bool(self._env.sim.previous_step_collided)
        if self._env._config.SIMULATOR.ADD_HUMAN:
            info["human_frame"] = int(self.havlnce_tool.frame_id)

        info["camera_pose"] = {}

        for name in ("rgb", "depth"):
            if name not in state.sensor_states:
                raise RuntimeError(
                    "Missing sensor pose: " + name
                    + "; available sensors: "
                    + str(list(state.sensor_states.keys()))
                )

            sensor = state.sensor_states[name]

            info["camera_pose"][name] = {
                "camera_position": [
                    float(v) for v in sensor.position
                ],
                "camera_right": direction(
                    sensor.rotation, [1.0, 0.0, 0.0]
                ),
                "camera_up": direction(
                    sensor.rotation, [0.0, 1.0, 0.0]
                ),
                "camera_forward": direction(
                    sensor.rotation, [0.0, 0.0, -1.0]
                ),
            }

        return info
    def step(
        self, action: Union[int, str, Dict[str, Any]], **kwargs
    ) -> Observations:
        if self._env._config.SIMULATOR.ADD_HUMAN:
            self.havlnce_tool._handle_signals()
        observations = super().step(action, **kwargs)

        return observations

    def agentvln_geometry_candidates(self, points, snap=True):
        """Measure paths to new candidates or to an already selected point."""
        try:
            sim = self._env.sim
            pathfinder = sim.pathfinder
            if not pathfinder.is_loaded:
                return {"candidates": None}
            start = sim.get_agent_state().position
            paths = {}
            rows = []
            for point in np.asarray(points, dtype=np.float32):
                target = point
                if snap:
                    target = np.asarray(pathfinder.snap_point(point), dtype=np.float32)
                if not np.isfinite(target).all():
                    rows.append(None)
                    continue
                key = tuple(target)
                if key not in paths:
                    path = self._agentvln_shortest_path(pathfinder, start, target)
                    paths[key] = None if path is None else {
                        "geodesic_distance": float(path.geodesic_distance),
                        "points": [list(map(float, point)) for point in path.points],
                    }
                rows.append({"snapped": target.tolist(), "path": paths[key]})
            return {"candidates": rows}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def agentvln_geometry_plan(self, goal, new_goal):
        """Plan one primitive on the same human frame as the current observation."""
        try:
            sim = self._env.sim
            result = self._agentvln_geometry_action(sim, goal, new_goal)
            result["observations"] = sim.get_observations_at(keep_agent_at_new_pose=True)
            return result
        except Exception as exc:
            # An unsuccessful planning RPC must leave this vector worker available.
            return {"status": "planning_error", "reason": f"{type(exc).__name__}: {exc}"}

    def _agentvln_geometry_action(self, sim, goal, new_goal):
        pathfinder = sim.pathfinder
        if not pathfinder.is_loaded:
            return {"status": "blocked", "reason": "navmesh_unavailable"}

        if new_goal:
            self._agentvln_geometry_follower = None
        if goal is None:
            return {"status": "blocked", "reason": "no_active_local_goal"}
        goal = np.asarray(goal, dtype=np.float32)
        path = self._agentvln_shortest_path(pathfinder, sim.get_agent_state().position, goal)
        if path is None:
            return {"status": "blocked", "reason": "local_goal_unreachable"}

        if self._agentvln_geometry_follower is None:
            self._agentvln_geometry_follower = sim.make_greedy_follower(
                goal_radius=0.30,
                forward_key="MOVE_FORWARD",
                left_key="TURN_LEFT",
                right_key="TURN_RIGHT",
            )
        try:
            action = self._agentvln_geometry_follower.next_action_along(goal)
        except habitat_sim.errors.GreedyFollowerError:
            return {"status": "blocked", "reason": "greedy_follower_blocked"}
        return {
            "status": "reached" if action is None else "ready",
            "reason": "local_goal_reached" if action is None else None,
            "action": action,
            "goal": goal.tolist(),
            "local_goal_distance_m": float(path.geodesic_distance),
        }

    @staticmethod
    def _agentvln_shortest_path(pathfinder, start, goal):
        path = habitat_sim.ShortestPath()
        path.requested_start = start
        path.requested_end = goal
        if pathfinder.find_path(path) and np.isfinite(path.geodesic_distance):
            return path
        return None

    def agentvln_forward_frame(self, use_motion_filter):
        """Capture the current frame and check whether the next move is clipped."""
        try:
            sim = self._env.sim
            reason = None
            if use_motion_filter:
                from habitat_sim.agent.controls.object_controls import EPS

                node = sim.get_agent(0).scene_node
                start = node.absolute_translation
                amount = float(self._env._config.SIMULATOR.FORWARD_STEP_SIZE)
                desired = start - node.transformation[2].xyz * amount
                filtered = sim.step_filter(start, desired)
                if (filtered - start).dot() + EPS < (desired - start).dot():
                    reason = "simulator_would_clip_forward"
            return {
                "observations": sim.get_observations_at(keep_agent_at_new_pose=True),
                "reason": reason,
            }
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def agentvln_prepared_step(self, action):
        # Time only the Habitat transition in the vector worker.
        started = perf_counter_ns()
        observations, reward, done, info = super().step(action)
        info["habitat_step_time_ns"] = perf_counter_ns() - started
        return observations, reward, done, info

    def agentvln_initial_observation(self):
        if not self._env._config.SIMULATOR.ADD_HUMAN:
            return None

        # Habitat may have loaded a different scene during reset.
        self.havlnce_tool.reset()
        self._load_agentvln_human_navmesh(0)
        return self._env.sim.get_observations_at(keep_agent_at_new_pose=True)

    def agentvln_advance_humans(self, frame_id):
        self.havlnce_tool.refresh_human_model(frame_id)
        self._load_agentvln_human_navmesh(frame_id)
        self.havlnce_tool.frame_id = frame_id
        return self._env.sim.get_observations_at(keep_agent_at_new_pose=True)

    def _load_agentvln_human_navmesh(self, frame_id):
        sim = self._env.sim
        scene = Path(sim._current_scene).parent.name
        navmesh = Path(self.havlnce_tool.nav_mesh_path) / scene / f"{scene}_{frame_id:03d}.navmesh"
        if navmesh.is_file():
            loaded = sim.pathfinder.load_nav_mesh(str(navmesh))
        else:
            settings = habitat_sim.nav.NavMeshSettings()
            settings.set_defaults()
            settings.agent_radius = 0.1
            settings.agent_height = 1.5
            loaded = sim.recompute_navmesh(sim.pathfinder, settings, include_static_objects=True)
        if not loaded:
            raise RuntimeError(f"Cannot prepare the human frame {frame_id} NavMesh for {scene}")

    def get_human_clock(self):
        if not self._env._config.SIMULATOR.ADD_HUMAN:
            return {"enabled": False}

        tool = self.havlnce_tool

        return {
            "enabled": True,
            "total_signals_sent": int(tool.total_signals_sent),
            "last_applied_frame": int(tool.frame_id),
        }
