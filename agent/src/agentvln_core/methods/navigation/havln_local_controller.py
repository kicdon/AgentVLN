from __future__ import annotations

import math
import numpy as np

from agentvln_core.methods.navigation.oracle_local_nav.visual_point import (
    _median_depth_near,
    _unproject_pixel,
)


def _vec(value):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError("Expected a finite 3D vector")
    return array


def _camera(obs, name):
    meta = dict(obs["camera_info"][name])
    meta.update(obs["camera_pose"][name])
    return meta


def _project(meta, world):
    delta = _vec(world) - _vec(meta["camera_position"])
    z = float(delta @ _vec(meta["camera_forward"]))
    if z <= 0.05:
        return None
    w, h = int(meta["width"]), int(meta["height"])
    f = w / (2 * math.tan(math.radians(float(meta["hfov"])) / 2))
    u = (w - 1) / 2 + f * float(delta @ _vec(meta["camera_right"])) / z
    v = (h - 1) / 2 - f * float(delta @ _vec(meta["camera_up"])) / z
    if not (0 <= u <= w - 1 and 0 <= v <= h - 1):
        return None
    return u, v, z


class HAVLNLocalNavigator:
    """Short RGB-D control; no NavMesh, learned policy or task STOP."""

    def __init__(self, current, advance, depth_bridge):
        self.current = current
        self.advance = advance
        self.depth_bridge = depth_bridge

    def call(self, action, payload):
        if action != "havln_local_navigate":
            raise ValueError("Unsupported local controller action")
        return self.run(**payload)

    def _bearing(self, obs, goal):
        pos = _vec(obs["position"])
        forward = _vec(obs["agent_forward"])
        forward[1] = 0
        norm = np.linalg.norm(forward)
        if norm < 0.9:
            raise ValueError("Agent must have a horizontal forward direction")
        forward /= norm
        right = np.cross(forward, [0, 1, 0])
        delta = goal - pos
        delta[1] = 0
        distance = float(np.linalg.norm(delta))
        angle = math.atan2(float(delta @ right), float(delta @ forward))
        return distance, angle, forward, right

    def _visibility(self, obs, goal):
        meta = _camera(obs, "rgb")
        projected = _project(meta, goal)
        if projected is None:
            return "target_out_of_view"
        u, v, expected_z = projected
        measured = _median_depth_near(
            self.depth_bridge.depth, u, v,
            image_width=int(meta["width"]), image_height=int(meta["height"]),
        )
        if measured is None:
            return "target_depth_unknown"
        if measured + 0.25 < expected_z:
            return "target_occluded"
        return None

    def _forward_check(self, obs, forward, right, step_m, radius, height, *, check_floor=True):
        depth = self.depth_bridge.depth
        meta = _camera(obs, "depth")
        h, w = depth.shape
        f = w / (2 * math.tan(math.radians(float(meta["hfov"])) / 2))
        v, u = np.indices((h, w))
        good = np.isfinite(depth)
        y, x = v[good], u[good]
        d = depth[good]
        cloud = (
            _vec(meta["camera_position"])
            + ((x - (w - 1) / 2) * d / f)[:, None]
            * _vec(meta["camera_right"])
            - ((y - (h - 1) / 2) * d / f)[:, None]
            * _vec(meta["camera_up"])
            + d[:, None] * _vec(meta["camera_forward"])
        )
        pos = _vec(obs["position"])
        rel = cloud - pos
        ahead = rel @ forward
        lateral = rel @ right
        margin = 0.12
        lead = step_m + radius + margin
        obstacle = (
            (np.abs(lateral) <= radius + margin)
            & (ahead > 0)
            & (ahead <= lead)
            & (rel[:, 1] > 0.08)
            & (rel[:, 1] < height + 0.05)
        )
        if obstacle.any():
            return "obstacle_in_swept_corridor"
        if not check_floor:
            return None

        # Require floor support across the leading edge of the next footprint.
        for offset in (-radius - 0.04, 0.0, radius + 0.04):
            support = pos + forward * lead + right * offset
            pixel = _project(meta, support)
            if pixel is None:
                return "ground_out_of_view"
            px, py, _ = pixel
            px, py = int(round(px)), int(round(py))
            patch = depth[
                max(0, py - 1):min(h, py + 2),
                max(0, px - 1):min(w, px + 2),
            ]
            valid = patch[np.isfinite(patch)]
            if valid.size < 0.8 * patch.size:
                return "ground_depth_unknown"
            d_m = float(np.median(valid))
            hit = _unproject_pixel(meta, px, py, d_m)
            if abs(float(hit[1] - pos[1])) > 0.15:
                return "ground_not_supported"
        return None

    def run(
        self, observation_id, target_pixel, expected_step,
        target_type="floor", max_atomic_steps=4,
    ):
        if type(max_atomic_steps) is not int or not 1 <= max_atomic_steps <= 8:
            raise ValueError("max_atomic_steps must be in 1..8")
        if target_type not in {"floor", "doorway", "corridor"}:
            raise ValueError("target_type must be floor, doorway or corridor")
        start = dict(self.current() or {})
        if not start or start["observation_id"] != observation_id:
            raise ValueError("Stale observation_id; observe again")
        if type(expected_step) is not int or start["step_count"] != expected_step:
            raise ValueError("Stale expected_step; observe again")

        motion = start["motion_info"]
        step_m = float(motion["forward_step_m"])
        turn_deg = float(motion["turn_angle_deg"])
        radius = float(motion["agent_radius_m"])
        height = float(motion["agent_height_m"])
        if not all(math.isfinite(x) and x > 0 for x in (
            step_m, turn_deg, radius, height,
        )):
            raise ValueError("Invalid motion_info")
        if turn_deg > 45 or step_m > 0.5:
            raise ValueError("This controller requires small discrete actions")

        actions, trace = [], []
        obs = start
        goal = None
        inspected_ground = False
        reach_radius = 0.30

        def finish(status, reason, pending_action=None):
            result = {
                "status": status, "reason": reason,
                "target_type": target_type,
                "actions_executed": list(actions),
                "action_trace": list(trace),
                "requires_observe": pending_action is not None,
                "pending_action": pending_action,
                "local_goal_distance_m": (
                    self._bearing(obs, goal)[0] if goal is not None else None
                ),
            }
            for key in (
                "session_id", "episode_id", "step_count", "observation_id",
                "position", "heading", "done", "finished",
            ):
                if key in obs:
                    result[key] = obs[key]
            return result

        if obs["done"] or obs.get("finished"):
            return finish("episode_done", "environment_already_ended")

        self.depth_bridge._check_rgb_alignment()
        meta = _camera(obs, "rgb")
        point = np.asarray(target_pixel, dtype=float)
        if (
            point.shape != (2,) or not np.isfinite(point).all()
            or not 0 <= point[0] <= int(meta["width"]) - 1
            or not 0 <= point[1] <= int(meta["height"]) - 1
        ):
            raise ValueError("target_pixel must be an in-bounds RGB pixel [u,v]")
        u, v = map(float, point)
        d_m = _median_depth_near(
            self.depth_bridge.depth, u, v,
            image_width=int(meta["width"]), image_height=int(meta["height"]),
        )
        max_depth = float(obs["depth_info"]["max_depth"])
        if d_m is None or d_m >= max_depth - 0.02:
            return finish("needs_agent", "target_depth_unknown_or_clipped")
        goal = _unproject_pixel(meta, u, v, d_m).astype(float)
        if abs(float(goal[1] - obs["position"][1])) > 0.25:
            return finish("needs_agent", "choose_a_floor_pixel")
        goal[1] = float(obs["position"][1])
        if self._bearing(obs, goal)[0] > 4.0:
            return finish("needs_agent", "choose_a_target_within_4m")

        for _ in range(max_atomic_steps):
            distance, angle, forward, right = self._bearing(obs, goal)
            if distance <= reach_radius:
                return finish("reached", "local_floor_point_reached")
            if obs["step_count"] >= int(obs["max_steps"]) - 1:
                return finish("needs_agent", "reserve_last_action_for_task_stop")
            reason = self._visibility(obs, goal)
            if reason:
                return finish("needs_agent", reason)

            if abs(angle) > math.radians(turn_deg) / 2:
                action = "TURN_RIGHT" if angle > 0 else "TURN_LEFT"
            else:
                reason = self._forward_check(
                    obs, forward, right, step_m, radius, height
                )
                if reason == "ground_out_of_view" and not inspected_ground:
                    action = "LOOK_DOWN"
                    inspected_ground = True
                elif reason:
                    status = "blocked" if reason == "obstacle_in_swept_corridor" else "needs_agent"
                    return finish(status, reason)
                else:
                    action = "MOVE_FORWARD"

            if action not in obs["allowed_actions"]:
                return finish("needs_agent", "required_action_unavailable:" + action)
            before = dict(obs)
            try:
                self.advance(action, before["step_count"])
                after = dict(self.current() or {})
                if (
                    after.get("session_id") != start["session_id"]
                    or after.get("step_count") != before["step_count"] + 1
                ):
                    raise RuntimeError("Unexpected session or step after action")
            except Exception as exc:
                return finish(
                    "execution_error",
                    "Action outcome unknown; observe before continuing: " + str(exc),
                    pending_action=action,
                )
            obs = after
            actions.append(action)
            displacement = float(np.linalg.norm(
                _vec(obs["position"])[[0, 2]]
                - _vec(before["position"])[[0, 2]]
            ))
            trace.append({
                "action": action, "step_count": obs["step_count"],
                "displacement_m": displacement,
            })
            if obs["done"] or obs.get("finished"):
                return finish("episode_done", "environment_ended")
            remaining = self._bearing(obs, goal)[0]
            if remaining <= reach_radius:
                return finish("reached", "local_floor_point_reached")
            if action == "MOVE_FORWARD" and (
                displacement < 0.05 or distance - remaining < 0.02
            ):
                return finish("blocked", "insufficient_forward_progress")

        return finish("partial_progress", "atomic_step_limit")
