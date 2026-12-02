"""HA-VLN MCP navigation tools."""
from __future__ import annotations
from typing import Literal

from agentvln_core.backends.habitat.bridge_client import BridgeClient


def main():
    import base64
    import io
    import json
    import os
    import threading
    import time
    from decimal import Decimal
    from pathlib import Path

    from PIL import Image as PILImage
    from mcp.server.fastmcp import FastMCP, Image

    from agentvln_core.methods.navigation.havln_tool_bridge import (
        HAVLNDepthBridge,
    )
    from agentvln_core.methods.navigation.tools.base import (
        RoundState,
        ToolContext,
        ToolRegistry,
    )
    import numpy as np

    from agentvln_core.methods.navigation.havln_learned_controller import (
        HAVLNLearnedNavigator, LearnedConfig,
    )
    from agentvln_core.methods.navigation.havln_learned_safety import (
        HAVLNDepthSafety, HAVLNForwardBlocked, HAVLNForwardSafety,
    )
    from agentvln_core.methods.navigation.havln_learned_tool import (
        HAVLNLearnedNavigateTool,
    )
    from agentvln_core.methods.navigation.havln_route_progress import HAVLNRouteProgress
    # 导入后注册感知工具。
    import agentvln_core.methods.navigation.tools.perception  # noqa: F401

    service = FastMCP("agentvln-havln")
    lock = threading.RLock()
    depth_bridge = HAVLNDepthBridge()
    executor = os.environ.get("NAV_HAVLN_EXECUTOR", "learned")
    if executor not in {"learned", "geometry"}:
        raise ValueError("NAV_HAVLN_EXECUTOR must be learned or geometry")
    init_timeout = float(os.environ.get("NAV_HAVLN_INIT_TIMEOUT_S", "240"))
    bridge = BridgeClient(
        host=os.environ.get("NAV_BRIDGE_HOST", "127.0.0.1"),
        port=int(os.environ.get("NAV_BRIDGE_PORT", "18911")),
        worker_id=int(os.environ.get("NAV_HAVLN_WORKER_ID", "0")),
        lease_id=os.environ.get("NAV_HAVLN_LEASE_ID"),
    )

    save_images = os.environ.get("NAV_HAVLN_SAVE_IMAGES", "0") == "1"
    artifact_dir = Path(os.environ["NAV_ARTIFACTS_DIR"]) / "havln" if save_images else None
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
    step_record_path = os.environ.get("NAV_HAVLN_STEP_RECORD_DIR")
    step_record_dir = Path(step_record_path) if step_record_path else None
    if step_record_dir is not None and (step_record_dir.parent.parent / ".stop_recording").is_file():
        step_record_dir = None
    if step_record_dir is not None:
        (step_record_dir / "rgb").mkdir(parents=True, exist_ok=True)

    ctx = ToolContext(
        bridge=depth_bridge,
        session_id="",
        output_dir=str(artifact_dir) if artifact_dir is not None else "",
        nav_mode="mapless",
        task_type="vln",
        dispatch_source="mcp",
    )

    latest = None
    episode_session = None
    route_progress = HAVLNRouteProgress()
    terminal_check = None

    def visible_observation(body, include_instruction=False):
        if body is None:
            return None
        visible = {
            key: body[key]
            for key in (
                "episode_id", "observation_id", "step_count", "latency_ms", "camera_pitch_deg",
            )
            if key in body
        }
        visible.update(
            position=[round(float(v), 3) for v in body["position"]],
            heading=round(float(body["heading"]), 4),
            done=bool(body["done"]),
            finished=bool(body.get("finished", False)),
        )
        if route_progress.stages:
            visible["route_progress"] = route_progress.summary()
        if include_instruction:
            visible["instruction"] = body["instruction"]
            for key in ("max_steps", "allowed_actions", "motion_info",
                        "rgb_info", "camera_info", "depth_info"):
                if key in body:
                    visible[key] = body[key]
        return visible

    def receive(method, payload):
        nonlocal latest, episode_session

        # 动作失败或观测接收失败后，不继续使用旧缓存。
        started = time.monotonic()
        latest = None
        depth_bridge.invalidate()

        timeout = init_timeout if method == "init_scene" else None
        reply = bridge.call(method, payload, timeout=timeout)
        body = dict(reply["observation"] if method in {"geometry_plan", "prepare_forward"} else reply)

        if body.get("finished") and "session_id" not in body:
            raise ValueError("No active episode")

        sid = str(body["session_id"])

        if episode_session is not None and sid != episode_session:
            raise ValueError(
                "Episode changed; start a new agent run"
            )

        episode_session = sid
        bridge.session_id = sid

        rgb_bytes = base64.b64decode(
            body.pop("rgb_png_base64"), validate=True
        )
        depth_encoded = body.pop("depth_npy_base64")

        with PILImage.open(io.BytesIO(rgb_bytes)) as image:
            rgb_size = image.size

        observation_id = sid + ":" + str(body["step_count"])
        if body.get("geometry_revision"):
            observation_id += ":" + body["geometry_revision"]

        depth_bridge.bind(
            depth_encoded,
            body["depth_info"],
            body.get("camera_info"),
            rgb_size,
            observation_id,
        )


        if artifact_dir is not None:
            rgb_path = artifact_dir / (str(body["step_count"]) + ".png")
            rgb_path.write_bytes(rgb_bytes)

        if step_record_dir is not None and method in {
            "init_scene", "step_action", "geometry_step", "commit_forward", "get_observation",
        }:
            frame = step_record_dir / "rgb" / f"{body['step_count']:04d}.png"
            if not frame.exists():
                frame.write_bytes(rgb_bytes)
                step_record = {
                    key: body[key] for key in (
                        "episode_id", "step_count", "position", "heading", "camera_pitch_deg",
                        "collided", "human_frame", "observation_human_frame", "done", "finished",
                        "simulation_time_ns", "habitat_step_time_ns",
                    ) if key in body
                }
                step_record.update(method=method, observation_id=observation_id)
                with (step_record_dir / "steps.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(step_record, ensure_ascii=False) + "\n")

        body.update(
            observation_id=observation_id,
            rgb_info={
                "width": rgb_size[0],
                "height": rgb_size[1],
            },
            rgb_bytes=rgb_bytes,
        )

        ctx.session_id = sid
        ctx.round_state = RoundState(
            last_visual_metadata={
                "width": rgb_size[0],
                "height": rgb_size[1],
                "original_width": rgb_size[0],
                "original_height": rgb_size[1],
                "downsampled_for_agent": False,
            }
        )
        latency_ms= time.monotonic() - started
        body["latency_ms"] = round(latency_ms * 1000, 3)
        latest = body
        route_progress.observe(body)
        if method == "geometry_plan":
            return {**reply["plan"], "revision": reply["revision"]}
        if method == "prepare_forward":
            return {key: reply[key] for key in ("reason", "revision")}
        return [
            json.dumps(
                visible_observation(
                    body, include_instruction=(method in ("get_observation", "init_scene"))
                ),
                ensure_ascii=False,
                allow_nan=False,
            ),
            Image(data=rgb_bytes, format="png"),
        ]

    def require_latest(observation_id):
        if latest is None:
            raise ValueError("Call havln_observe first")

        if observation_id != latest["observation_id"]:
            raise ValueError(
                "Stale observation_id; use the latest observation"
            )

    @service.tool()
    def init_scene() -> list:
        """Initialize the server-selected HA-VLN episode and return initial RGB and instruction.

        Call this as the first environment tool, after reading navigation skills.
        Repeated calls return the same episode without resetting its human clock.
        """
        with lock:
            return receive("init_scene", {})

    @service.tool()
    def havln_observe() -> list:
        """Read the current real RGB-D observation without advancing simulation."""
        with lock:
            if episode_session is None:
                raise ValueError("Call init_scene first")
            return receive("get_observation", {})

    @service.tool()
    def havln_route_progress(
        operation: Literal["plan", "advance", "rewind", "read"],
        observation_id: str | None = None,
        stages: list[dict[str, str]] | None = None,
        stage_index: int | None = None,
        evidence: str | None = None,
    ) -> str:
        """Record ordered instruction stages or inspect progress without taking actions.

        Plan accepts stages with kind (approach, pass, cross, turn, stairs, stop)
        and condition (landmark, relation and trigger). End with one stop stage.
        Advance confirms the current stage_index using the latest observation_id
        and concise visual evidence. Traversal and turns also need observed motion.
        Rewind revokes confirmations from stage_index onward. Explain the mismatch;
        an optional stages list replaces the remaining suffix from that stage.
        Read returns the current plan and recorded evidence without arguments.
        """
        nonlocal terminal_check
        with lock:
            if operation != "read":
                require_latest(observation_id)
                if latest["done"] or latest.get("finished"):
                    raise ValueError("Episode has ended")
                if operation == "plan":
                    route_progress.start(stages, latest)
                elif operation == "advance":
                    route_progress.advance(stage_index, evidence, latest)
                else:
                    route_progress.rewind(stage_index, evidence, latest, stages)
                terminal_check = None
            return json.dumps(route_progress.report(), ensure_ascii=False, allow_nan=False)

    def havln_step(action: str, expected_step: int, *, source: str = "nomad") -> list:
        """Execute one allowed atomic action; expected_step must equal latest step_count."""
        nonlocal latest
        with lock:
            if latest is None:
                raise ValueError("Call havln_observe first")

            if latest["done"] or latest.get("finished"):
                raise ValueError("Episode has ended")

            if expected_step != latest["step_count"]:
                raise ValueError(
                    "Stale expected_step; observe again"
                )

            if action not in latest["allowed_actions"]:
                raise ValueError(
                    "Action is not in allowed_actions"
                )

            if action in {"LOOK_UP", "LOOK_DOWN"} and expected_step >= latest["max_steps"] - 1:
                raise ValueError("Reserve the last atomic action for havln_stop")

            if executor == "learned" and action == "MOVE_FORWARD":
                try:
                    plan = receive("prepare_forward", {
                        "expected_step": expected_step,
                        "source": source,
                        "use_motion_filter": learned_config.use_sim_motion_filter,
                    })
                except Exception as exc:
                    raise HAVLNForwardBlocked("safety_refresh_failed", requires_observe=True) from exc
                commit = {"expected_step": expected_step, "revision": plan["revision"]}
                reason, notes = plan["reason"], []
                if reason is None:
                    try:
                        reason, notes = forward_safety(latest)
                    except Exception:
                        reason = "safety_unavailable"
                if reason:
                    try:
                        bridge.call("cancel_forward", {**commit, "reason": reason})
                    except Exception as exc:
                        latest = None
                        depth_bridge.invalidate()
                        raise HAVLNForwardBlocked(reason, requires_observe=True) from exc
                    raise HAVLNForwardBlocked(reason)
                content = receive("commit_forward", commit)
                latest["forward_safety_notes"] = notes
                if latest.get("collided"):
                    forward_safety.record_collision(latest)
                return content

            return receive(
                "step_action",
                {
                    "action": action,
                    "expected_step": expected_step,
                },
            )

    def repeat_atomic_action(action, count, command, requested):
        nonlocal latest

        with lock:
            if latest is None:
                raise ValueError("Call havln_observe first")
            if latest["done"] or latest.get("finished"):
                raise ValueError("Episode has ended")
            if action not in latest["allowed_actions"]:
                raise ValueError("Action is not in allowed_actions")

            # The public units must match the simulator's actual action units.
            key, required = (
                ("forward_step_m", 0.25)
                if action == "MOVE_FORWARD"
                else ("turn_angle_deg", 15.0)
            )
            actual = float(latest["motion_info"][key])
            if actual != required:
                raise ValueError(
                    f"Expected motion_info.{key}={required}, got {actual}"
                )

            started = time.monotonic()
            start_step = int(latest["step_count"])
            executed = 0
            error = None
            blocked_reason = None
            refresh_required = False

            for _ in range(count):
                try:
                    havln_step(
                        action, expected_step=int(latest["step_count"]), source=f"manual_{command}",
                    )
                except HAVLNForwardBlocked as exc:
                    blocked_reason = str(exc)
                    refresh_required = exc.requires_observe
                    break
                except Exception as exc:
                    # Some earlier actions may already have succeeded. Do not
                    # retry an action whose response was lost or show old RGB.
                    error = f"{type(exc).__name__}: {exc}"
                    latest = None
                    depth_bridge.invalidate()
                    break

                executed += 1
                if action == "MOVE_FORWARD" and latest.get("collided"):
                    blocked_reason = "simulator_collision"
                    break
                if latest["done"] or latest.get("finished"):
                    break

            status = (
                "execution_error" if error is not None
                else "blocked" if blocked_reason is not None
                else "completed" if executed == count
                else "episode_ended"
            )
            payload = {
                "ok": error is None,
                "command": command,
                "requested": requested,
                "requested_atomic_steps": count,
                "executed_atomic_steps": executed,
                "start_step": start_step,
                "completed": status == "completed",
                "status": status,
                "reason": blocked_reason,
                "requires_observe": refresh_required or error is not None,
                "pending_action": action if error is not None else None,
                "error": error,
                "latency_ms": round(
                    (time.monotonic() - started) * 1000, 3
                ),
                "observation": visible_observation(latest),
            }
            content = [json.dumps(
                payload, ensure_ascii=False, allow_nan=False
            )]
            if latest is not None:
                content.append(Image(data=latest["rgb_bytes"], format="png"))
            return content

    @service.tool()
    def turn(direction: Literal["left", "right"], degrees: int) -> list:
        """Turn left/right by a positive multiple of 15 degrees.

        Example: turn(direction="left", degrees=45) executes 3 atomic turns.
        Only the final observation image is returned. Stops if the episode ends.
        """
        if direction not in ("left", "right"):
            raise ValueError("direction must be left or right")
        if (
            isinstance(degrees, bool)
            or not isinstance(degrees, int)
            or degrees <= 0
            or degrees % 15 != 0
        ):
            raise ValueError("degrees must be a positive integer multiple of 15")

        action = "TURN_LEFT" if direction == "left" else "TURN_RIGHT"
        return repeat_atomic_action(
            action, degrees // 15, "turn",
            {"direction": direction, "degrees": degrees},
        )

    @service.tool()
    def look_vertical(direction: Literal["up", "down"], expected_step: int) -> list:
        """Take one 30-degree pitch action to inspect a stair flight or tread.

        Use near or on stairs when required, or to restore level view afterwards.
        Pass the latest step_count. Returns new RGB and camera_pitch_deg. Positive
        pitch looks up. Each call spends one action and keeps body pose fixed.
        """
        action = {"up": "LOOK_UP", "down": "LOOK_DOWN"}[direction]
        return havln_step(action, expected_step)

    def forward(distance: float) -> list:
        """Move forward by a positive multiple of 0.25 metres.

        Applies configured forward checks at each step. Stops on a blocked path, collision,
        or episode end. Returns the actual step count and latest image.
        """
        amount = Decimal(str(distance))
        if not amount.is_finite() or amount <= 0:
            raise ValueError("distance must be finite and positive")
        count = amount / Decimal("0.25")
        if count != count.to_integral_value():
            raise ValueError("distance must be a multiple of 0.25 metres")

        return repeat_atomic_action(
            "MOVE_FORWARD", int(count), "forward", {"distance": distance},
        )

    if executor == "learned":
        service.tool()(forward)

    @service.tool()
    def havln_stop(
        observation_id: str | None = None,
        outcome: Literal["goal_reached", "blocked"] = "goal_reached",
        evidence: str | None = None,
    ) -> list:
        """Execute STOP after verifying the final landmark and standing position.

        With a registered plan, give the latest observation_id and evidence for
        the landmark, standing side and any required heading. For a genuine
        blocked end, give the remaining condition and obstruction. Use the last
        action for STOP even if the route could not be verified.
        """
        with lock:
            if latest is None:
                raise ValueError("Call havln_observe first")
            planned_end = bool(route_progress.stages) and latest["max_steps"] - latest["step_count"] > 1
            if observation_id is not None or planned_end:
                require_latest(observation_id)
            route_progress.verify_stop(outcome, evidence, latest)
            if planned_end and outcome == "goal_reached" and terminal_check == (
                latest["observation_id"], "approach",
            ):
                raise ValueError("The selected stopping point still needs approach. Recheck or approach it before STOP")
            return havln_step("STOP", expected_step=int(latest["step_count"]))


    def read_current_rgb():
        if latest is None:
            raise ValueError("Call havln_observe first")
        with PILImage.open(io.BytesIO(latest["rgb_bytes"])) as image:
            return np.array(image.convert("RGB"))

    if executor == "geometry":
        from agentvln_core.methods.navigation.havln_geometry_controller import (
            DEFAULT_STOP_DISTANCE_M, HAVLNGeometryNavigator, HAVLNGeometryNavigateTool,
        )

        def query_geometry_candidates(points, expected_step, *, snap=True):
            return bridge.call("geometry_candidates", {
                "points": points, "expected_step": expected_step, "snap": snap,
            })["candidates"]

        def plan_geometry(goal, expected_step):
            return receive("geometry_plan", {
                "goal": goal, "expected_step": expected_step,
            })

        def advance_geometry(revision, expected_step):
            return receive("geometry_step", {
                "revision": revision, "expected_step": expected_step,
            })

        navigation_tool = HAVLNGeometryNavigateTool
        controller = HAVLNGeometryNavigator(
            current=lambda: latest, query_candidates=query_geometry_candidates,
            plan=plan_geometry, advance=advance_geometry, depth_bridge=depth_bridge,
            check_forward_depth=os.environ.get("NAV_HAVLN_GEOMETRY_FORWARD_DEPTH", "0") != "0",
        )

        @service.tool()
        def havln_check_stop(
            observation_id: str,
            point: list[float],
            stop_distance_m: float = DEFAULT_STOP_DISTANCE_M,
        ) -> str:
            """Measure walkable distance to the marked stopping spot without moving.

            Mark the actual desired ground patch on the latest normalized front RGB.
            Distance tolerance is 0.5 to 1.0 m. Ready confirms proximity to that
            patch only. Approach includes a short action budget that reserves STOP.
            """
            nonlocal terminal_check
            with lock:
                require_latest(observation_id)
                result = controller.check_stop(observation_id, point, stop_distance_m)
                terminal_check = observation_id, result["status"]
                return json.dumps({"ok": True, "data": result}, ensure_ascii=False, allow_nan=False)
    else:
        learned_config = LearnedConfig.from_file(
            os.environ.get("NAV_HAVLN_LEARNED_CONFIG"),
            policy_url=os.environ.get("NAV_HAVLN_POLICY_URL"),
        )
        depth_safety = None
        if os.environ.get("NAV_HAVLN_LEARNED_FORWARD_DEPTH", "0") != "0":
            depth_safety = HAVLNDepthSafety(
                depth_bridge,
                require_ground_visibility=learned_config.require_ground_visibility,
                min_valid_fraction=0.5,
            )
        forward_safety = HAVLNForwardSafety(depth_safety)
        navigation_tool = HAVLNLearnedNavigateTool
        controller = HAVLNLearnedNavigator(
            current=lambda: latest,
            advance=havln_step,
            read_rgb=read_current_rgb,
            config=learned_config,
        )

    def dispatch(name, observation_id, args):
        with lock:
            require_latest(observation_id)

            result = ToolRegistry.dispatch(name, args, ctx)

            return json.dumps(
                {
                    "ok": result.ok,
                    "data": result.body,
                    "error": result.error,
                    "latency_ms": result.latency_ms,
                },
                ensure_ascii=False,
                allow_nan=False,
            )

    @service.tool(
        description=ToolRegistry.get(
            "depth_analyze"
        ).metadata.description
    )
    def havln_depth_analyze(observation_id: str) -> str:
        return dispatch(
            "depth_analyze", observation_id, {}
        )

    @service.tool(
        description=ToolRegistry.get(
            "depth_grid"
        ).metadata.description
    )
    def havln_depth_grid(
        observation_id: str,
        rows: int = 5,
        cols: int = 5,
        clearance_threshold: float = 0.5,
    ) -> str:
        return dispatch(
            "depth_grid",
            observation_id,
            {
                "rows": rows,
                "cols": cols,
                "clearance_threshold": clearance_threshold,
            },
        )

    @service.tool(
        description=ToolRegistry.get(
            "query_depth"
        ).metadata.description
    )
    def havln_query_depth(
        observation_id: str,
        points: list[list[int]] | None = None,
        bbox: list[int] | None = None,
        coordinate_space: str = "rgb",
    ) -> str:
        return dispatch(
            "query_depth",
            observation_id,
            {
                "points": points,
                "bbox": bbox,
                "coordinate_space": coordinate_space,
            },
        )

    def local_navigate(observation_id, point, expected_step, max_atomic_steps, **options):
        nonlocal latest, terminal_check

        with lock:
            require_latest(observation_id)

            missing = [
                key for key in ("motion_info", "agent_forward", "camera_pose")
                if key not in latest
            ]
            if missing:
                raise ValueError(
                    "HA-VLN snapshot missing fields: " + ", ".join(missing)
                    + "; update the environment and snapshot first"
                )

            local_ctx = ToolContext(
                bridge=controller,
                session_id=latest["session_id"],
                output_dir=ctx.output_dir,
                nav_mode="mapless",
                task_type="vln",
                dispatch_source="mcp",
            )

            result = ToolRegistry.dispatch(
                navigation_tool.metadata.name,
                {
                    "observation_id": observation_id,
                    "point": point,
                    "expected_step": expected_step,
                    "max_atomic_steps": max_atomic_steps,
                    **options,
                },
                local_ctx,
            )

            if result.body.get("requires_observe"):
                latest = None
                depth_bridge.invalidate()
            tolerance = options.get("stop_distance_m")
            distance = result.body.get("local_goal_distance_m")
            if latest is not None and tolerance is not None and distance is not None:
                terminal_status = "approach" if distance > tolerance else "ready"
                terminal_check = latest["observation_id"], terminal_status

            payload = {
                "ok": result.ok,
                "data": result.body,
                "error": result.error,
                "latency_ms": result.latency_ms,
                "observation": visible_observation(latest),
            }
            content = [
                json.dumps(
                    payload, ensure_ascii=False, allow_nan=False
                )
            ]
            if latest is not None:
                content.append(
                    Image(
                        data=latest["rgb_bytes"],
                        format="png",
                    )
                )
            return content

    if executor == "geometry":
        @service.tool(description=navigation_tool.metadata.description)
        def havln_local_navigate(
            observation_id: str,
            point: list[float],
            expected_step: int,
            max_atomic_steps: int = 10,
            stop_distance_m: float | None = None,
        ) -> list:
            return local_navigate(
                observation_id, point, expected_step, max_atomic_steps,
                stop_distance_m=stop_distance_m,
            )
    else:
        @service.tool(description=navigation_tool.metadata.description)
        def havln_local_navigate(
            observation_id: str,
            point: list[float],
            expected_step: int,
            max_atomic_steps: int = 10,
        ) -> list:
            return local_navigate(observation_id, point, expected_step, max_atomic_steps)

    service.run(transport="stdio")


if __name__ == "__main__":
    main()
