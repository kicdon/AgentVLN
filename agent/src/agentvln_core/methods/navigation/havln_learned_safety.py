from __future__ import annotations

from collections import deque
import math

import numpy as np

from agentvln_core.methods.navigation.havln_local_controller import HAVLNLocalNavigator


class HAVLNForwardBlocked(RuntimeError):
    """A forward action was rejected before consuming an environment step."""

    def __init__(self, reason, *, requires_observe=False):
        super().__init__(reason)
        self.requires_observe = requires_observe


class HAVLNDepthSafety:
    """Reuse the preceding RGB-D controller only as a per-step safety monitor."""

    def __init__(self, depth_bridge, require_ground_visibility=False, *,
                 check_floor=True, min_valid_fraction=0.0):
        self.depth_bridge = depth_bridge
        self.require_ground_visibility = require_ground_visibility
        self.check_floor = check_floor
        self.min_valid_fraction = min_valid_fraction
        self.geometry = HAVLNLocalNavigator(
            current=None, advance=None, depth_bridge=depth_bridge,
        )

    def __call__(self, obs):
        if self.depth_bridge.observation_id != obs["observation_id"]:
            raise ValueError("Depth cache does not match the current observation")
        if self.min_valid_fraction:
            depth = self.depth_bridge.depth
            h, w = depth.shape
            corridor = depth[h // 3:, w // 3:2 * w // 3]
            if float(np.isfinite(corridor).mean()) < self.min_valid_fraction:
                return "forward_depth_unknown", []
        pos = np.asarray(obs["position"], dtype=float)
        forward = np.asarray(obs["agent_forward"], dtype=float)
        _, _, forward, right = self.geometry._bearing(obs, pos + forward)
        motion = obs["motion_info"]
        reason = self.geometry._forward_check(
            obs, forward, right,
            float(motion["forward_step_m"]),
            float(motion["agent_radius_m"]),
            float(motion["agent_height_m"]),
            check_floor=self.check_floor,
        )
        if reason == "ground_out_of_view" and not self.require_ground_visibility:
            # Explicit configured limitation: never insert LOOK_DOWN into RGB history.
            return None, ["near_ground_not_visible"]
        return reason, []


class HAVLNForwardSafety:
    """Avoid repeating a recent collision direction and apply optional RGB-D checks."""

    def __init__(self, depth_safety):
        self.depth_safety = depth_safety
        self.recent_collisions = deque(maxlen=8)

    def record_collision(self, obs):
        self.recent_collisions.append((
            obs["session_id"], obs.get("human_frame"),
            np.asarray(obs["position"], dtype=float)[[0, 2]], float(obs["heading"]),
        ))

    def __call__(self, obs):
        position = np.asarray(obs["position"], dtype=float)[[0, 2]]
        heading = float(obs["heading"])
        for session, frame, other_pos, other_heading in self.recent_collisions:
            if (session == obs["session_id"] and frame == obs.get("human_frame")
                    and np.linalg.norm(position - other_pos) <= 0.12
                    and abs(math.remainder(heading - other_heading, math.tau)) < math.radians(7.5)):
                return "recent_collision_same_direction", []
        if self.depth_safety is None:
            return None, []
        return self.depth_safety(obs)
