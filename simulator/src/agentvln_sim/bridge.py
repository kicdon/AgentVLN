"""HTTP bridge for independent AgentVLN episodes on Habitat vector workers."""

import base64
import io
import json
import math
import os
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np
from habitat import logger
from PIL import Image

HUMAN_FRAME_PERIOD_NS = 100_000_000
HUMAN_FRAME_COUNT = 120


def configure_agentvln_eval(config):
    """Use the online episode settings for AgentVLN."""
    cfg = config.clone()
    cfg.defrost()
    cfg.TASK_CONFIG.DATASET.SPLIT = cfg.EVAL.SPLIT
    if cfg.EVAL.AGENTVLN_CAMERA_PITCH:
        cfg.TASK_CONFIG.SIMULATOR.ACTION_SPACE_CONFIG = "v1"
        cfg.TASK_CONFIG.SIMULATOR.TILT_ANGLE = 30
        cfg.TASK_CONFIG.TASK.POSSIBLE_ACTIONS = list(dict.fromkeys(
            [*cfg.TASK_CONFIG.TASK.POSSIBLE_ACTIONS, "LOOK_UP", "LOOK_DOWN"]
        ))
    step_limit = cfg.EVAL.MAX_EPISODE_STEPS
    if step_limit != -1:
        if step_limit <= 0:
            raise ValueError("EVAL.MAX_EPISODE_STEPS must be positive or -1")
        cfg.TASK_CONFIG.ENVIRONMENT.MAX_EPISODE_STEPS = step_limit
    cfg.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    cfg.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
    cfg.TASK_CONFIG.TASK.MEASUREMENTS = []
    cfg.TASK_CONFIG.TASK.SENSORS = [
        sensor for sensor in cfg.TASK_CONFIG.TASK.SENSORS if "INSTRUCTION" in sensor
    ]
    cfg.ENV_NAME = "HAVLNCEInferenceEnv"
    cfg.freeze()
    return cfg


@dataclass
class Worker:
    episodes: frozenset
    lock: Lock = field(default_factory=Lock)
    phase: str = "waiting_init"
    lease_id: str = None
    session_id: str = None
    episode: object = None
    obs: dict = None
    info: dict = None
    actions: list = field(default_factory=list)
    simulation_time_ns: int = 0
    attempted: set = field(default_factory=set)
    aborted: int = 0
    done: bool = False
    error: str = None
    geometry_goal: list = None
    prepared_step: tuple = None
    geometry_revision: str = None

    @property
    def finished(self):
        return len(self.attempted) >= len(self.episodes)

    def status(self):
        return {
            "phase": self.phase,
            "initialized": self.phase == "ready",
            "finished": self.finished,
            "episode_id": str(self.episode.episode_id) if self.episode is not None else None,
            "session_id": self.session_id,
            "step_count": len(self.actions),
            "simulation_time_ns": self.simulation_time_ns,
            "done": self.done,
            "initialization_error": self.error if self.session_id is None else None,
            "error": self.error,
        }

    def clear_episode(self):
        self.obs = self.info = self.episode = self.session_id = None
        self.actions = []
        self.simulation_time_ns = 0
        self.done = False
        self.phase = "waiting_init"
        self.geometry_goal = self.prepared_step = None
        self.geometry_revision = None


class ActionResults:
    """Append completed episodes and publish actions with the replay budget."""

    def __init__(self, directory, split, max_steps):
        self.split = split
        self.max_steps = max_steps
        self.output = Path(directory) / (split + ".json")
        self.journal = self.output.with_suffix(".actions.jsonl")
        self.lock = Lock()
        self.started = False

    def append(self, episode_id, actions):
        with self.lock:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            with self.journal.open("a" if self.started else "x", encoding="utf-8") as stream:
                self.started = True
                stream.write(json.dumps({
                    "episode_id": episode_id, "actions": actions,
                }, ensure_ascii=False) + "\n")

    def publish(self, *, complete=False):
        with self.lock:
            if not self.started:
                return
            with self.journal.open(encoding="utf-8") as stream:
                records = [json.loads(line) for line in stream]
            records.sort(key=lambda row: row["episode_id"])
            submission = {"format_version": 1, "split": self.split, "episodes": records}
            if self.max_steps != 500:
                submission["max_episode_steps"] = self.max_steps
            temp = self.output.with_suffix(".json.tmp")
            with temp.open("w", encoding="utf-8") as stream:
                json.dump(submission, stream, ensure_ascii=False)
            temp.replace(self.output)
            if complete:
                self.journal.unlink()
                self.started = False


def encode(array, kind):
    buf = io.BytesIO()
    if kind == "png":
        Image.fromarray(np.asarray(array)[..., :3].astype(np.uint8)).save(buf, format="PNG")
    else:
        np.save(buf, np.asarray(array), allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def sensor_metadata(sensor):
    return {
        "width": int(sensor.WIDTH),
        "height": int(sensor.HEIGHT),
        "hfov": float(sensor.HFOV),
        "position": [float(v) for v in sensor.POSITION],
        "orientation": [float(v) for v in sensor.ORIENTATION],
    }


class AgentVLNBridge:
    def __init__(self, cfg, episode_shards, env_factory):
        self.env_factory = env_factory
        self.env_lock = Lock()
        self.envs = None
        self.env_error = None
        self.workers = [Worker(frozenset(ids)) for _, ids in episode_shards]
        self.allowed = list(cfg.TASK_CONFIG.TASK.POSSIBLE_ACTIONS)
        self.limit = cfg.TASK_CONFIG.ENVIRONMENT.MAX_EPISODE_STEPS
        self.clock_mode = cfg.EVAL.AGENTVLN_CLOCK_MODE
        if self.clock_mode not in {"fixed", "habitat"}:
            raise ValueError("EVAL.AGENTVLN_CLOCK_MODE must be 'fixed' or 'habitat'")
        self.fixed_action_duration_ns = None
        if self.clock_mode == "fixed":
            duration_ns = cfg.EVAL.AGENTVLN_ACTION_DURATION_MS * 1_000_000
            if not math.isfinite(duration_ns) or duration_ns < 1:
                raise ValueError("EVAL.AGENTVLN_ACTION_DURATION_MS must be finite and at least 1 ns")
            self.fixed_action_duration_ns = round(duration_ns)
        self.reserve_stop = os.environ.get("HAVLN_BRIDGE_RESERVE_STOP") == "1"
        self.results = ActionResults(cfg.RESULTS_DIR, cfg.EVAL.SPLIT, self.limit)
        self.log_collisions = os.environ.get("HAVLN_BRIDGE_LOG_COLLISIONS") == "1"
        self.step_trace_dir = (
            self.results.output.parent / "online-steps"
            if os.environ.get("HAVLN_BRIDGE_STEP_TRACE") == "1" else None
        )
        sim = cfg.TASK_CONFIG.SIMULATOR
        self.motion = {
            "forward_step_m": float(sim.FORWARD_STEP_SIZE),
            "turn_angle_deg": float(sim.TURN_ANGLE),
            "look_angle_deg": float(sim.TILT_ANGLE),
            "agent_radius_m": float(sim.AGENT_0.RADIUS),
            "agent_height_m": float(sim.AGENT_0.HEIGHT),
        }
        self.cameras = {
            "rgb": sensor_metadata(sim.RGB_SENSOR),
            "depth": sensor_metadata(sim.DEPTH_SENSOR),
        }
        self.depth = sim.DEPTH_SENSOR

    def environments(self):
        with self.env_lock:
            if self.env_error is not None:
                raise RuntimeError(self.env_error)
            if self.envs is None:
                try:
                    self.envs = self.env_factory()
                    if list(self.envs.number_of_episodes) != [len(w.episodes) for w in self.workers]:
                        raise RuntimeError("Habitat episode counts differ from the planned shards")
                except Exception as exc:
                    self.env_error = "Cannot create episode workers: " + str(exc)
                    raise
            return self.envs

    def snapshot(self, worker):
        camera_pose = worker.info["camera_pose"]
        camera_forward_y = camera_pose["rgb"]["camera_forward"][1]
        camera_pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, camera_forward_y))))
        return {
            **worker.status(),
            "instruction": worker.episode.instruction.instruction_text,
            "max_steps": self.limit,
            "allowed_actions": self.allowed,
            "position": [float(v) for v in worker.info["position"]],
            "heading": float(worker.info["heading"]),
            "agent_forward": [float(v) for v in worker.info["agent_forward"]],
            "camera_pose": camera_pose,
            "camera_pitch_deg": round(camera_pitch_deg, 3),
            "collided": worker.info.get("collided", False),
            "human_frame": worker.info.get("human_frame"),
            "observation_human_frame": worker.info.get("observation_human_frame", worker.info.get("human_frame")),
            "habitat_step_time_ns": worker.info.get("habitat_step_time_ns", 0),
            "geometry_revision": worker.geometry_revision,
            "motion_info": self.motion,
            "rgb_png_base64": encode(worker.obs["rgb"], "png"),
            "depth_npy_base64": encode(worker.obs["depth"], "npy"),
            "camera_info": self.cameras,
            "depth_info": {
                "shape": list(np.asarray(worker.obs["depth"]).shape),
                "dtype": str(np.asarray(worker.obs["depth"]).dtype),
                "normalized": bool(self.depth.NORMALIZE_DEPTH),
                "min_depth": float(self.depth.MIN_DEPTH),
                "max_depth": float(self.depth.MAX_DEPTH),
            },
        }

    def init_scene(self, index, worker):
        if worker.phase == "ready":
            return self.snapshot(worker)
        if worker.phase != "waiting_init" or worker.finished:
            raise ValueError("Cannot initialize worker in phase " + worker.phase)

        try:
            envs = self.environments()
            worker.obs = envs.reset_at(index)[0]
            worker.episode = envs.call_at(index, "current_episode", {})
            episode_id = str(worker.episode.episode_id)
            if episode_id not in worker.episodes or episode_id in worker.attempted:
                raise RuntimeError("Habitat returned an unexpected episode: " + episode_id)
            initial = envs.call_at(index, "agentvln_initial_observation", {})
            if initial is not None:
                worker.obs = initial
            worker.info = envs.call_at(index, "get_info", {"observations": {}})
            worker.session_id = uuid.uuid4().hex
            self.record_step(worker, None)
            worker.phase = "ready"
            return self.snapshot(worker)
        except Exception as exc:
            worker.phase = "failed"
            worker.error = type(exc).__name__ + ": " + str(exc)
            raise

    def record_step(self, worker, action):
        if self.step_trace_dir is None:
            return
        self.step_trace_dir.mkdir(parents=True, exist_ok=True)
        episode_id = str(worker.episode.episode_id)
        info = worker.info
        frame = info.get("human_frame")
        row = {
            "episode_id": episode_id, "step": len(worker.actions), "action": action,
            "human_frame": frame, "observation_human_frame": info.get("observation_human_frame", frame),
            "position": [float(value) for value in info["position"]],
            "collided": bool(info.get("collided", False)) if action is not None else False,
            "simulation_time_ns": worker.simulation_time_ns,
            "habitat_step_time_ns": info.get("habitat_step_time_ns", 0),
        }
        with (self.step_trace_dir / f"{episode_id}.jsonl").open("x" if action is None else "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    def geometry_candidates(self, index, payload):
        points = np.asarray(payload.get("points"), dtype=np.float32)
        snap = payload.get("snap", True)
        # Five depth samples, each with up to fifty native candidate points.
        if (points.ndim != 2 or points.shape[1] != 3
                or not 1 <= len(points) <= 250 or not np.isfinite(points).all()):
            raise ValueError("Invalid visual NavMesh candidate batch")
        if type(snap) is not bool:
            raise ValueError("Invalid visual NavMesh snap option")
        result = self.envs.call_at(index, "agentvln_geometry_candidates", {
            "points": points.tolist(), "snap": snap,
        })
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def plan_geometry(self, index, worker, payload):
        # Invalidate any earlier unconsumed plan before refreshing people.
        worker.prepared_step = None
        goal = payload.get("goal")
        new_goal = goal is not None
        if new_goal:
            goal = np.asarray(goal, dtype=np.float32)
            if goal.shape != (3,) or not np.isfinite(goal).all():
                raise ValueError("Invalid visual NavMesh goal")
            worker.geometry_goal = goal.tolist()
        plan = self.envs.call_at(index, "agentvln_geometry_plan", {
            "goal": worker.geometry_goal,
            "new_goal": new_goal,
        })
        worker.geometry_goal = plan.pop("goal", None)
        obs = plan.pop("observations", None)
        if obs is None:
            raise RuntimeError(plan.get("reason") or "Geometry did not return an observation")
        worker.obs = obs
        revision = uuid.uuid4().hex
        worker.geometry_revision = revision
        primitive = plan.get("action")
        if plan["status"] == "ready":
            if primitive not in self.allowed or primitive == "STOP":
                raise ValueError("Geometry proposed an invalid local action")
            worker.prepared_step = (revision, primitive, "geometry", None)
        return {"plan": plan, "revision": revision, "observation": self.snapshot(worker)}

    def prepare_forward(self, index, worker, payload):
        worker.geometry_goal = worker.prepared_step = None
        source = payload.get("source")
        use_filter = payload.get("use_motion_filter")
        if source not in {"nomad", "manual_forward"} or type(use_filter) is not bool:
            raise ValueError("Invalid forward preparation")
        frame = self.envs.call_at(index, "agentvln_forward_frame", {
            "use_motion_filter": use_filter,
        })
        if frame.get("observations") is None:
            raise RuntimeError(frame.get("error") or "Forward check did not return an observation")
        worker.obs = frame["observations"]
        revision = uuid.uuid4().hex
        worker.geometry_revision = revision
        worker.prepared_step = (revision, "MOVE_FORWARD", source, frame["reason"])
        return {"reason": frame["reason"], "revision": revision, "observation": self.snapshot(worker)}

    @staticmethod
    def log_forward_event(worker, source, reason, displacement=None):
        frame = worker.info.get("human_frame")
        if displacement is None:
            frame = worker.info.get("observation_human_frame", frame)
        logger.info(
            "AgentVLN forward episode=%s step=%d source=%s human_frame=%s reason=%s displacement_m=%s",
            worker.episode.episode_id, len(worker.actions), source, frame, reason, displacement,
        )

    def dispatch(self, request):
        action = request["action"]
        payload = request.get("payload") or {}
        if action == "get_workers":
            return {
                "workers": [
                    {"worker_id": index, "episode_count": len(worker.episodes)}
                    for index, worker in enumerate(self.workers)
                ]
            }
        if action == "publish_results":
            completed = aborted = unattempted = 0
            for worker in self.workers:
                with worker.lock:
                    completed += len(worker.attempted) - worker.aborted
                    aborted += worker.aborted
                    unattempted += len(worker.episodes) - len(worker.attempted)
            self.results.publish(complete=unattempted == 0)
            return {"completed": completed, "aborted": aborted, "unattempted": unattempted}

        index = request.get("worker_id", 0)
        if type(index) is not int or not 0 <= index < len(self.workers):
            raise ValueError("Invalid worker_id")
        worker = self.workers[index]
        lease = request.get("lease_id")

        with worker.lock:
            if action == "get_status":
                return worker.status()
            if action == "claim_episode":
                if not isinstance(lease, str) or not lease:
                    raise ValueError("claim_episode requires a lease_id")
                if worker.finished or worker.phase == "failed":
                    return worker.status()
                if worker.lease_id != lease and (
                    worker.lease_id is not None or worker.phase != "waiting_init"
                ):
                    raise ValueError("Worker already has an active episode")
                worker.lease_id = lease
                return worker.status()
            if worker.lease_id != lease or (len(self.workers) > 1 and not lease):
                raise ValueError("Episode lease does not match this worker")

            if action == "release_episode":
                if not lease:
                    raise ValueError("release_episode requires an active lease")
                if worker.phase == "ready" and not worker.done:
                    if payload.get("abort") is not True:
                        raise ValueError("The episode is still running")
                if worker.episode is not None:
                    episode_id = str(worker.episode.episode_id)
                    if episode_id in worker.episodes and episode_id not in worker.attempted:
                        worker.attempted.add(episode_id)
                        worker.aborted += 1
                status = worker.status()
                worker.lease_id = None
                if worker.phase != "failed":
                    worker.clear_episode()
                return status

            if action == "init_scene":
                return self.init_scene(index, worker)
            if worker.phase != "ready":
                raise ValueError("Call init_scene first")
            if action == "get_observation":
                if lease and request.get("session_id") != worker.session_id:
                    raise ValueError("session_id does not match this episode")
                return self.snapshot(worker)
            if request.get("session_id") != worker.session_id:
                raise ValueError("session_id does not match this episode")

            if action == "next_episode":
                if lease or not worker.done:
                    raise ValueError("next_episode is for a finished single-agent run")
                if not worker.finished:
                    worker.clear_episode()
                return worker.status()
            if action not in {
                "step_action", "geometry_candidates", "geometry_plan", "geometry_step",
                "prepare_forward", "commit_forward", "cancel_forward",
            }:
                raise ValueError("Unknown HA-VLN request: " + action)

            measure_final_goal = action == "geometry_candidates" and payload.get("snap") is False
            if worker.done and not measure_final_goal:
                raise ValueError("The episode has ended")
            expected_step = payload.get("expected_step")
            if type(expected_step) is not int or expected_step != len(worker.actions):
                raise ValueError("Stale expected_step; observe again")
            if action == "geometry_candidates":
                return self.geometry_candidates(index, payload)
            if action == "geometry_plan":
                return self.plan_geometry(index, worker, payload)
            if action == "prepare_forward":
                return self.prepare_forward(index, worker, payload)
            prepared = action != "step_action"
            source = None
            if prepared:
                if worker.prepared_step is None or payload.get("revision") != worker.prepared_step[0]:
                    scope = "geometry plan" if action == "geometry_step" else "forward plan"
                    raise ValueError(f"Stale {scope}; observe again")
                _, primitive, source, preflight_reason = worker.prepared_step
                if (source == "geometry") != (action == "geometry_step"):
                    raise ValueError("Prepared action belongs to a different executor")
                if action == "cancel_forward":
                    reason = payload.get("reason")
                    if not isinstance(reason, str) or not reason.isidentifier() or len(reason) > 64:
                        raise ValueError("Invalid forward rejection reason")
                    worker.prepared_step = None
                    self.log_forward_event(worker, source, reason)
                    return {"cancelled": True}
                if preflight_reason:
                    raise ValueError(preflight_reason)
            else:
                primitive = payload.get("action")
                if primitive not in self.allowed:
                    raise ValueError("Invalid HA-VLN action: " + str(primitive))
                if primitive in {"LOOK_UP", "LOOK_DOWN"} and expected_step >= self.limit - 1:
                    raise ValueError("Reserve the last atomic action for STOP")
                worker.geometry_goal = None
            worker.prepared_step = None
            if self.reserve_stop and expected_step == self.limit - 1:
                # Short runs need a real STOP to be accepted by official replay.
                primitive = "STOP"

            try:
                action_index = self.allowed.index(primitive)
                before = worker.info["position"]
                worker.obs, _, worker.done, worker.info = self.envs.call_at(
                    index, "agentvln_prepared_step", {"action": action_index}
                )
                worker.geometry_revision = None
                worker.actions.append(primitive)
                worker.simulation_time_ns += (
                    self.fixed_action_duration_ns if self.clock_mode == "fixed"
                    else worker.info["habitat_step_time_ns"]
                )
                if self.log_collisions and worker.info.get("collided"):
                    movement = np.asarray(worker.info["position"]) - np.asarray(before)
                    logger.info("AgentVLN online collision %s", json.dumps({
                        "episode_id": str(worker.episode.episode_id),
                        "step": len(worker.actions),
                        "action": primitive,
                        "human_frame": worker.info.get("human_frame"),
                        "displacement_m": round(float(np.linalg.norm(movement)), 4),
                    }))
                if source in {"nomad", "manual_forward"} and worker.info.get("collided"):
                    move = np.asarray(worker.info["position"]) - np.asarray(before)
                    self.log_forward_event(
                        worker, source, "simulator_collision", round(float(np.linalg.norm(move[[0, 2]])), 4)
                    )
                if not worker.done and worker.info.get("human_frame") is not None:
                    next_frame = worker.simulation_time_ns // HUMAN_FRAME_PERIOD_NS
                    if worker.info["human_frame"] < next_frame < HUMAN_FRAME_COUNT:
                        # Keep the action's frame in info and publish RGB-D for the next action.
                        worker.obs = self.envs.call_at(
                            index, "agentvln_advance_humans", {"frame_id": next_frame}
                        )
                        worker.info["observation_human_frame"] = next_frame
                self.record_step(worker, primitive)
                if worker.done:
                    episode_id = str(worker.episode.episode_id)
                    self.results.append(episode_id, worker.actions)
                    worker.attempted.add(episode_id)
                    if not lease:
                        self.results.publish(complete=worker.finished)
            except Exception as exc:
                worker.phase = "failed"
                worker.error = type(exc).__name__ + ": " + str(exc)
                raise
            return self.snapshot(worker)

    def close(self):
        try:
            self.results.publish(complete=True)
        finally:
            if self.envs is not None:
                self.envs.close()


def serve_agentvln_bridge(cfg, episode_shards, env_factory):
    bridge = AgentVLNBridge(cfg, episode_shards, env_factory)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/healthz":
                info = {"worker_count": len(bridge.workers)}
                if len(bridge.workers) == 1:
                    info.update(bridge.dispatch({"action": "get_status"}))
                self.reply(200, {"ok": True, **info})
            else:
                self.reply(404, {"ok": False})

        def do_POST(self):
            if self.path != "/v1/request":
                self.reply(404, {"ok": False})
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                response = {"ok": True, "result": bridge.dispatch(request)}
            except Exception as exc:
                logger.warning("AgentVLN bridge request failed: %s", exc)
                response = {"ok": False, "error": {"message": str(exc)}}
            self.reply(200, response)

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = False
        request_queue_size = 64

    host = os.environ.get("HAVLN_BRIDGE_HOST", "127.0.0.1")
    port = int(os.environ.get("HAVLN_BRIDGE_PORT", "18911"))
    try:
        with Server((host, port), Handler) as server:
            logger.info("AgentVLN HA-VLN bridge: http://%s:%d, %d workers",
                        host, port, len(episode_shards))
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
