from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import time

import numpy as np

from agentvln_core.methods.localnav.goal import build_goal_snapshot
from agentvln_core.methods.localnav.adapters import (
    HabitatActionAdapter, HabitatActionAdapterConfig,
)
from agentvln_core.methods.localnav.policy_client import (
    LocalNavPolicyClient, select_trajectory, waypoint_deltas_to_actions,
)
from agentvln_core.methods.navigation.havln_learned_safety import HAVLNForwardBlocked
from agentvln_core.runtime.support.blocked_detector import BlockedDetector


@dataclass(frozen=True)
class LearnedConfig:
    policy_url: str = "http://127.0.0.1:18914"
    policy_timeout_s: float = 30.0
    deadline_s: float = 120.0
    control_dt_s: float = 0.5
    execute_actions: int = 2
    num_samples: int = 16
    denoise_steps: int = 10
    done_threshold: float = 0.5
    done_confirmations: int = 2
    confidence_threshold: float = 0.2
    # With depth safety enabled, strict ground visibility is optional.
    require_ground_visibility: bool = False
    use_sim_motion_filter: bool = True

    @classmethod
    def from_file(cls, path, *, policy_url=None):
        options = {}
        if path:
            with open(path, encoding="utf-8") as handle:
                options = json.load(handle)
        if policy_url is not None:
            options["policy_url"] = policy_url
        return cls(**options)

    def __post_init__(self):
        for name in ("policy_timeout_s", "deadline_s", "control_dt_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be positive and finite")
        for name, lo, hi in (
            ("execute_actions", 1, 2), ("num_samples", 1, 64),
            ("denoise_steps", 1, 50), ("done_confirmations", 1, 4),
        ):
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(name + " is out of range")
        for name in ("done_threshold", "confidence_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(name + " must be in [0,1]")
        if type(self.require_ground_visibility) is not bool:
            raise ValueError("require_ground_visibility must be a boolean")
        if type(self.use_sim_motion_filter) is not bool:
            raise ValueError("use_sim_motion_filter must be a boolean")


def expand_havln_actions(payloads, motion):
    """Expand original quantized payloads using the ACTUAL HA-VLN quanta."""
    result = []
    for payload in payloads:
        name = payload["action"]
        if name in {"turn_left", "turn_right"}:
            quantum = float(motion["turn_angle_deg"])
            amount = float(payload["degrees"])
            primitive = "TURN_LEFT" if name == "turn_left" else "TURN_RIGHT"
        elif name == "move_forward":
            quantum = float(motion["forward_step_m"])
            amount = float(payload["distance"])
            primitive = "MOVE_FORWARD"
        else:
            raise ValueError("Unsupported HA-VLN primitive: " + name)
        ratio = amount / quantum
        if not math.isfinite(ratio) or ratio < 0 or not math.isclose(
            ratio, round(ratio), abs_tol=1e-6
        ):
            raise ValueError("Payload is not an integer number of HA-VLN primitives")
        result.extend([primitive] * int(round(ratio)))
    return result


class HAVLNLearnedNavigator:
    """Original policy components + a HA-VLN-specific bounded execution loop."""

    def __init__(
        self, current, advance, read_rgb, safety_check=None,
        config=None, policy_client=None,
    ):
        self.current = current
        self.advance = advance
        self.read_rgb = read_rgb
        self.safety_check = safety_check
        self.config = config or LearnedConfig()
        self.client = policy_client or LocalNavPolicyClient(
            base_url=self.config.policy_url,
            timeout_s=self.config.policy_timeout_s,
        )

    def call(self, action, payload):
        if action != "havln_local_navigate":
            raise ValueError("Unsupported learned action: " + action)
        return self.run(**payload)

    def run(self, observation_id, point, expected_step, max_atomic_steps=10):
        cfg = self.config
        if type(max_atomic_steps) is not int or not 1 <= max_atomic_steps <= 32:
            raise ValueError("max_atomic_steps must be an integer in 1..32")
        obs = dict(self.current() or {})
        if not obs or obs["observation_id"] != observation_id:
            raise ValueError("Stale observation_id; call havln_observe")
        if type(expected_step) is not int or obs["step_count"] != expected_step:
            raise ValueError("Stale expected_step; call havln_observe")
        sid = obs["session_id"]
        actions, trace, predictions, warnings = [], [], [], set()
        health = {}
        started = time.monotonic()
        path_length = 0.0
        goal = None

        def finish(status, reason, pending=None, *, requires_observe=False):
            result = {
                "status": status, "reason": reason,
                "actions_executed": list(actions), "action_trace": list(trace),
                "replans": len(predictions), "predictions": list(predictions),
                "path_length_m": path_length,
                "elapsed_s": time.monotonic() - started,
                "requires_observe": requires_observe or pending is not None,
                "pending_action": pending,
                "safety_notes": sorted(warnings),
                "goal_id": goal.goal_id if goal else None,
                "goal_point": list(goal.point.as_tuple()) if goal else None,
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
        # Validation of point and RGB uses the original GoalSnapshot implementation.
        goal = build_goal_snapshot(
            observation_id, self.read_rgb(), point,
            capture_seq=obs["step_count"], direction="front",
        )
        motion = obs["motion_info"]
        action_adapter = HabitatActionAdapter(HabitatActionAdapterConfig(
            control_dt_s=cfg.control_dt_s,
            forward_step_m=float(motion["forward_step_m"]),
            turn_step_degrees=float(motion["turn_angle_deg"]),
        ))

        try:
            health = self.client.healthz()
        except Exception as exc:
            return finish("policy_error", str(exc))
        if (
            health.get("backend") != "nomad"
            or not health.get("ckpt")
            or health.get("validated_checkpoint") is not True
        ):
            return finish("policy_error", "Requires a NoMaD service with a verified checkpoint")
        mode = health.get("context_mode")
        if mode not in {"fixed", "gca"}:
            return finish("policy_error", "Unknown checkpoint context_mode")
        # GCA must receive the complete per-primitive history since this goal.
        history = deque(maxlen=None if mode == "gca" else 8)
        history.append(goal.rgb)
        detector = BlockedDetector(window_size=12, radius_m=0.35)
        detector.record(tuple(obs["position"]))
        consecutive_done = 0

        while len(actions) < max_atomic_steps:
            if time.monotonic() - started >= cfg.deadline_s:
                return finish("timeout", "local_deadline")
            if obs["step_count"] >= int(obs["max_steps"]) - 1:
                return finish("needs_agent", "reserve_last_action_for_task_stop")
            try:
                if hasattr(self.client, "timeout_s"):
                    self.client.timeout_s = min(
                        cfg.policy_timeout_s,
                        max(0.01, cfg.deadline_s - (time.monotonic() - started)),
                    )
                response = self.client.act(
                    list(history), goal.rgb, goal.point.as_tuple(),
                    cfg.num_samples, cfg.denoise_steps,
                )
                trajectories = np.asarray(response["trajectories"], dtype=float)
                scores = np.asarray(response["scores"], dtype=float)
                done_p = float(response["done_probability"])
                confidence = float(response["confidence"])
                if (
                    trajectories.ndim != 3
                    or trajectories.shape[0] < 1 or trajectories.shape[1] < 1
                    or trajectories.shape[2] != 2
                    or scores.shape != (trajectories.shape[0],)
                    or not np.isfinite(trajectories).all()
                    or not np.isfinite(scores).all()
                    or not 0 <= done_p <= 1 or not 0 <= confidence <= 1
                ):
                    raise ValueError("Invalid policy prediction")
                selected = select_trajectory(trajectories, scores)
                chunk = waypoint_deltas_to_actions(
                    trajectories[selected], cfg.control_dt_s
                )
            except Exception as exc:
                return finish("policy_error", str(exc))
            predictions.append({
                "step_count": obs["step_count"], "history_length": len(history),
                "done_probability": done_p, "confidence": confidence,
                "selected": int(selected),
            })
            if done_p >= cfg.done_threshold:
                consecutive_done += 1
                if consecutive_done >= cfg.done_confirmations:
                    return finish("reached", "policy_local_done")
                # Confirm without moving; never turn local done into task STOP.
                continue
            consecutive_done = 0
            if confidence < cfg.confidence_threshold:
                return finish("needs_agent", "low_policy_confidence")

            before_cycle = len(actions)
            for velocity in chunk[:cfg.execute_actions]:
                try:
                    primitives = expand_havln_actions(
                        action_adapter.to_payloads(velocity), motion
                    )
                except ValueError as exc:
                    return finish("needs_agent", str(exc))
                for action in primitives:
                    if len(actions) >= max_atomic_steps:
                        return finish("partial_progress", "atomic_step_limit")
                    if time.monotonic() - started >= cfg.deadline_s:
                        return finish("timeout", "local_deadline")
                    if obs["step_count"] >= int(obs["max_steps"]) - 1:
                        return finish("needs_agent", "reserve_last_action_for_task_stop")
                    if action not in obs["allowed_actions"]:
                        return finish("needs_agent", "Unavailable action: " + action)
                    if action == "MOVE_FORWARD" and self.safety_check is not None:
                        try:
                            reason, notes = self.safety_check(obs)
                        except Exception as exc:
                            return finish("needs_agent", "safety_unavailable: " + str(exc))
                        warnings.update(notes)
                        if reason:
                            return finish("blocked", reason)
                    before = dict(obs)
                    try:
                        self.advance(action, before["step_count"])
                        after = dict(self.current() or {})
                        if (
                            after.get("session_id") != sid
                            or after.get("step_count") != before["step_count"] + 1
                        ):
                            raise RuntimeError("Unexpected session or atomic step count")
                    except HAVLNForwardBlocked as exc:
                        obs = dict(self.current() or {})
                        return finish("blocked", str(exc), requires_observe=exc.requires_observe)
                    except Exception as exc:
                        return finish(
                            "execution_error", "Action result unknown: " + str(exc),
                            pending=action,
                        )
                    obs = after
                    warnings.update(obs.get("forward_safety_notes", ()))
                    actions.append(action)
                    displacement = float(np.linalg.norm(
                        np.asarray(obs["position"])[[0, 2]]
                        - np.asarray(before["position"])[[0, 2]]
                    ))
                    path_length += displacement
                    trace.append({
                        "action": action, "step_count": obs["step_count"],
                        "displacement_m": displacement,
                        "collided": bool(obs.get("collided", False)),
                    })
                    if obs["done"] or obs.get("finished"):
                        return finish("episode_done", "environment_ended")
                    if obs.get("collided"):
                        return finish("blocked", "simulator_collision")
                    try:
                        history.append(self.read_rgb())
                    except Exception as exc:
                        return finish("policy_error", "RGB unavailable: " + str(exc))
                    if action == "MOVE_FORWARD":
                        # This is a motion proxy, not the official collision metric.
                        if displacement < 0.05:
                            return finish("blocked", "insufficient_forward_displacement")
                        detector.record(tuple(obs["position"]))
                        if detector.is_blocked():
                            return finish("blocked", "bounded_forward_motion")
            if len(actions) == before_cycle:
                return finish("needs_agent", "policy_quantized_to_no_motion")

            # return finish("partial_progress", "velocity_chunk_executed")

        return finish("partial_progress", "atomic_step_limit")
