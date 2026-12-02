"""Visual point navigation for the active HA-VLN worker."""

from dataclasses import replace

import numpy as np
from habitat_contract.navigation import NavigationPath

from agentvln_core.methods.localnav.contracts import NormalizedPoint
from agentvln_core.methods.navigation.havln_learned_safety import HAVLNDepthSafety
from agentvln_core.methods.navigation.havln_learned_tool import HAVLNLearnedNavigateTool
from agentvln_core.methods.navigation.oracle_local_nav.visual_point import (
    _GEO_BASED_EXECUTOR_VISUAL_NAV_HORIZON_M,
    _VISUAL_NAV_DEFAULT_STANDOFF_M,
    _best_visual_candidate,
    _median_depth_near,
    _parse_visual_anchor,
    _unproject_pixel,
    _visual_candidate_failure_status,
    _visual_nav_candidates,
)
from agentvln_core.methods.navigation.tools.base import ToolRegistry, ToolResult


DEFAULT_STOP_DISTANCE_M = 0.75
_MAX_STOP_SNAP_OFFSET_M = 0.30
_MAX_STOP_APPROACH_STEPS = 8


class HAVLNVisualPathfinder:
    """Provide native candidate validation with one worker round trip per point goal."""

    def __init__(self, query):
        self.query = query
        self.available = True
        self.snapped = {}
        self.paths = {}

    def prepare(self, points):
        coordinates = [tuple(point) for point in points]
        rows = self.query([point.tolist() for point in points])
        self.available = rows is not None
        if rows is None:
            return
        if len(rows) != len(points):
            raise RuntimeError("HA-VLN returned an incomplete local goal candidate batch")
        for point, row in zip(coordinates, rows):
            if row is None:
                continue
            snapped = np.asarray(row["snapped"], dtype=np.float32)
            self.snapped[point] = snapped
            path = row["path"]
            if path is not None:
                self.paths[tuple(snapped)] = NavigationPath(**path)

    def snap_point(self, point):
        return self.snapped[tuple(point)]

    def shortest_path(self, start, end):
        return self.paths.get(tuple(end))


class HAVLNGeometryNavigator:
    def __init__(self, *, current, query_candidates, plan, advance, depth_bridge,
                 check_forward_depth=True):
        self.current = current
        self.query_candidates = query_candidates
        self.plan = plan
        self.advance = advance
        self.depth_bridge = depth_bridge
        # Check the space that the next forward action would sweep.
        self.forward_safety = (
            HAVLNDepthSafety(depth_bridge, check_floor=False) if check_forward_depth else None
        )

    def _camera_with_depth(self, obs):
        self.depth_bridge._check_rgb_alignment()
        maximum_depth = float(obs["depth_info"]["max_depth"])
        depth = self.depth_bridge.depth
        return {
            **obs["camera_info"]["rgb"], **obs["camera_pose"]["rgb"],
            "depth": np.where(depth < maximum_depth - 0.02, depth, np.nan),
        }

    def _select_goal(self, obs, point):
        camera = self._camera_with_depth(obs)
        anchor = _parse_visual_anchor({"point": point.as_tuple()}, camera)
        pathfinder = HAVLNVisualPathfinder(
            lambda points: self.query_candidates(points, obs["step_count"]),
        )
        candidates = _visual_nav_candidates(
            image_meta=camera, anchor=anchor,
            current_position=np.asarray(obs["position"], dtype=np.float32),
            pathfinder=pathfinder,
            horizon_m=_GEO_BASED_EXECUTOR_VISUAL_NAV_HORIZON_M,
            standoff_m=_VISUAL_NAV_DEFAULT_STANDOFF_M,
            prepare_candidates=pathfinder.prepare,
        )
        if not pathfinder.available:
            return None, "navmesh_unavailable"
        best = _best_visual_candidate(candidates)
        if best is None:
            return None, _visual_candidate_failure_status(candidates)
        return best["snapped"], None

    def _current_observation(self, observation_id):
        obs = dict(self.current() or {})
        if not obs or obs["observation_id"] != observation_id:
            raise ValueError("Stale observation_id; call havln_observe")
        return obs

    def _assess_stop_point(self, obs, point, stop_distance_m):
        if not 0.5 <= stop_distance_m <= 1.0:
            raise ValueError("stop_distance_m must be in 0.5..1.0 metres")
        remaining_steps = max(0, obs["max_steps"] - obs["step_count"] - 1)
        result = {
            "observation_id": obs["observation_id"],
            "step_count": obs["step_count"],
            "stop_distance_m": stop_distance_m,
            "geodesic_distance_m": None,
            "snap_offset_m": None,
            "reachable": None,
            "suggested_atomic_steps": 0,
        }

        def finish(status, reason, goal=None):
            return {**result, "status": status, "reason": reason}, goal

        if obs["done"] or obs.get("finished"):
            return finish("episode_done", "environment_already_ended")

        camera = self._camera_with_depth(obs)
        width, height = int(camera["width"]), int(camera["height"])
        px, py = point.to_pixel(width, height)
        depth = _median_depth_near(
            camera["depth"], px, py, image_width=width, image_height=height,
        )
        if depth is None:
            return finish("uncertain", "no_depth_near_stop_point")

        # The marked ground point is the target. Stand-off and nearby candidate
        # search could substitute a different floor patch on this side of a door.
        ground_point = _unproject_pixel(camera, px, py, depth)
        rows = self.query_candidates([ground_point.tolist()], obs["step_count"])
        if rows is None:
            return finish("uncertain", "navmesh_unavailable")
        [row] = rows
        if row is None:
            return finish("uncertain", "stop_point_cannot_snap")

        offset = float(np.linalg.norm(np.asarray(row["snapped"]) - ground_point))
        result["snap_offset_m"] = offset
        if offset > _MAX_STOP_SNAP_OFFSET_M:
            return finish("uncertain", "stop_point_snap_too_far")
        if row["path"] is None:
            result["reachable"] = False
            return finish("unreachable", "stop_point_has_no_path")

        distance = float(row["path"]["geodesic_distance"])
        result.update(reachable=True, geodesic_distance_m=distance)
        if distance <= stop_distance_m:
            return finish("ready", "within_stop_distance")
        if remaining_steps == 0:
            return finish("budget_exhausted", "reserve_last_action_for_task_stop")

        result["suggested_atomic_steps"] = min(_MAX_STOP_APPROACH_STEPS, remaining_steps)
        return finish("approach", "stop_point_beyond_tolerance", row["snapped"])

    def check_stop(self, observation_id, point, stop_distance_m=DEFAULT_STOP_DISTANCE_M):
        obs = self._current_observation(observation_id)
        result, _ = self._assess_stop_point(obs, NormalizedPoint.parse(point), stop_distance_m)
        return result

    def _remaining_stop_distance(self, goal, step):
        try:
            rows = self.query_candidates([goal], step, snap=False)
            if rows is None:
                return None, "navmesh_unavailable"
            [row] = rows
            if row is None or row["path"] is None:
                return None, "local_goal_unreachable"
            return float(row["path"]["geodesic_distance"]), None
        except Exception:
            # Preserve the committed actions and observation if the read fails.
            return None, "distance_query_failed"

    def run(self, observation_id, point, expected_step, max_atomic_steps=10, stop_distance_m=None):
        obs = self._current_observation(observation_id)
        if type(expected_step) is not int or expected_step != obs["step_count"]:
            raise ValueError("Stale expected_step; call havln_observe")
        if type(max_atomic_steps) is not int or not 1 <= max_atomic_steps <= 32:
            raise ValueError("max_atomic_steps must be an integer in 1..32")
        point = NormalizedPoint.parse(point)
        session_id = obs["session_id"]
        actions = []
        distance = None
        stop_goal = None

        def finish(status, reason, *, refresh=False, pending=None):
            remaining_distance = distance
            distance_reason = None
            if stop_goal is not None and remaining_distance is None and not refresh:
                remaining_distance, distance_reason = self._remaining_stop_distance(
                    stop_goal, obs["step_count"],
                )
                if (status == "partial_progress" and remaining_distance is not None
                        and remaining_distance <= stop_distance_m):
                    status, reason = "reached", "within_stop_distance"
            return {
                "status": status,
                "reason": reason,
                "actions_executed": actions,
                "local_goal_distance_m": remaining_distance,
                **({"local_goal_distance_reason": distance_reason} if distance_reason else {}),
                "requires_observe": refresh,
                "pending_action": pending,
                **{key: obs[key] for key in (
                    "episode_id", "observation_id", "step_count", "done", "finished",
                ) if key in obs},
            }

        if obs["done"] or obs.get("finished"):
            return finish("episode_done", "environment_already_ended")

        if stop_distance_m is None and obs["step_count"] >= obs["max_steps"] - 1:
            return finish("needs_agent", "reserve_last_action_for_task_stop")
        try:
            if stop_distance_m is None:
                goal, reason = self._select_goal(obs, point)
            else:
                check, goal = self._assess_stop_point(obs, point, stop_distance_m)
        except Exception as exc:
            return finish("planning_error", str(exc), refresh=True)
        if stop_distance_m is not None:
            distance = check["geodesic_distance_m"]
            if check["status"] == "ready":
                return finish("reached", check["reason"])
            if check["status"] != "approach":
                status = "blocked" if check["status"] == "unreachable" else "needs_agent"
                return finish(status, check["reason"])
            stop_goal = goal
            max_atomic_steps = min(max_atomic_steps, check["suggested_atomic_steps"])
        elif goal is None:
            status = "needs_agent" if reason == "no_depth_near_anchor" else "blocked"
            return finish(status, reason)

        for _ in range(max_atomic_steps):
            step = obs["step_count"]
            if step >= obs["max_steps"] - 1:
                return finish("needs_agent", "reserve_last_action_for_task_stop")

            try:
                plan = self.plan(goal, step)
                obs = dict(self.current() or {})
                if obs.get("session_id") != session_id or obs.get("step_count") != step:
                    raise RuntimeError("Geometry plan observation does not match the episode step")
            except Exception as exc:
                return finish("planning_error", str(exc), refresh=True)
            goal = None
            distance = plan.get("local_goal_distance_m")
            if stop_distance_m is not None and distance is not None and distance <= stop_distance_m:
                return finish("reached", "within_stop_distance")
            if plan["status"] != "ready":
                return finish(plan["status"], plan["reason"])

            action = plan["action"]
            if action == "MOVE_FORWARD" and self.forward_safety is not None:
                depth_frame = self.depth_bridge.depth
                h, w = depth_frame.shape
                corridor = depth_frame[h // 3:, w // 3:2 * w // 3]
                if float(np.isfinite(corridor).mean()) < 0.5:
                    return finish("blocked", "forward_depth_unknown")
                reason, _ = self.forward_safety(obs)
                if reason:
                    return finish("blocked", reason)

            before = obs
            try:
                self.advance(plan["revision"], step)
                obs = dict(self.current() or {})
                if obs.get("session_id") != session_id or obs.get("step_count") != step + 1:
                    raise RuntimeError("Unexpected session or step after geometry action")
            except Exception as exc:
                return finish("execution_error", str(exc), refresh=True, pending=action)

            actions.append(action)
            distance = None  # The pre-move distance is no longer current.
            if obs["done"] or obs.get("finished"):
                return finish("episode_done", "environment_ended")
            if obs.get("collided"):
                return finish("blocked", "simulator_collision")
            if action == "MOVE_FORWARD":
                move = np.asarray(obs["position"]) - np.asarray(before["position"])
                if np.linalg.norm(move) < 0.05:
                    return finish("blocked", "insufficient_forward_progress")

        return finish("partial_progress", "atomic_step_limit")


class HAVLNGeometryNavigateTool:
    _schema = HAVLNLearnedNavigateTool.metadata.parameters_schema
    metadata = replace(
        HAVLNLearnedNavigateTool.metadata,
        name="havln_geometry_navigate",
        description=(
            "Mark a visible anchor with point=[x,y] normalized on the latest front RGB. "
            "The controller chooses a reachable spot near the anchor and keeps that spot "
            "fixed for this call. It may turn to face the path before moving and runs "
            "at most max_atomic_steps actions. The ordinary local arrival radius is 0.30 m. "
            "When forward depth checks are enabled, the controller checks refreshed depth "
            "before moving forward. For terminal approach after havln_check_stop, set "
            "stop_distance_m to approach the marked ground point directly and measure "
            "the remaining path distance at the returned observation. "
            "Local arrival leaves the episode active."
        ),
        parameters_schema={
            **_schema,
            "properties": {
                **_schema["properties"],
                "stop_distance_m": {"type": "number", "minimum": 0.5, "maximum": 1.0},
            },
        },
    )

    def execute(self, args, ctx):
        body = ctx.bridge.run(**args)
        failed = body["status"] in {"planning_error", "execution_error"}
        return ToolResult(ok=not failed, body=body, error=body["reason"] if failed else None)


ToolRegistry.register(HAVLNGeometryNavigateTool())
