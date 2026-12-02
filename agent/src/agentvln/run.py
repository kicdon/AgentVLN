import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event
from uuid import uuid4

from agentvln_core.backends.habitat.bridge_client import BridgeClient
from agentvln_core.experiments.config import load_experiment_config
from agentvln_core.runtime.agents import (
    get_agent_backend,
    run_agent,
    save_command,
    selected_agent_config,
)
from agentvln_core.runtime.skill_runtime import create_skill_snapshot
from agentvln_core.runtime.support.config import load_dotenv_from_project


EXECUTOR_SKILLS = {
    "learned": ["havln-learned-navigation", "havln-navigation"],
    "geometry": ["havln-geometry-navigation", "havln-navigation"],
}


def build_prompt(project, observe_only, executor="learned"):
    installed_skills = project / ".codex_home" / "skills"
    skill_paths = [installed_skills / name / "SKILL.md" for name in EXECUTOR_SKILLS[executor]]
    for path in skill_paths:
        if not path.is_file():
            raise RuntimeError(f"Skill 未安装成功: {path}")

    skill_list = "\n".join(f"- {path}" for path in skill_paths)
    reading_requirement = (
        "首次环境工具调用前，完整读取下列执行器 Skill 和通用导航 Skill。"
        "按需阅读其中引用的说明。\n"
        f"{skill_list}\n"
        "尽量在初始化前完成必要阅读；"
        "之后不必每步重复读取。\n"
        "HA-VLN 尚未初始化。"
        "首次环境工具调用必须是 init_scene()。\n"
        "它按服务端配置初始化 episode，并返回路线指令、"
        "episode_id、初始步数、位姿、"
        "动作/相机参数与前向 RGB。\n"
        "使用返回的真实信息，不猜测路线或 episode_id。"
        "init_scene 成功后无需立即重复 observe；"
        "之后需要刷新观测时使用 havln_observe。\n"
        "重复 init_scene 不会重置 episode "
        "或重新启动人物计时。\n"
    )

    if observe_only:
        task_requirement = (
            "本次为 observe_only，只调用初始化、观察和深度查询工具。\n"
            "调用 init_scene 获取初始图像与路线，"
            "再使用返回的 observation_id 调用 "
            "havln_depth_analyze 和 havln_depth_grid。\n"
            "用中文描述画面、复述路线指令"
            "并简述深度结果，完成后结束。"
        )
    else:
        task_requirement = (
            "根据 init_scene 返回的路线和初始观测完成当前 episode。"
            "按已加载的 Skill 选点、恢复并调用 havln_stop 结束任务，"
            "根据最后确认的状态报告路线是否完成。"
        )

    return reading_requirement + "\n" + task_requirement


def run_episode(args, config, snapshot, run_dir, client, policy_url=None, cancel=None):
    root = Path.cwd().resolve()
    name, agent_cfg, model_cfg = selected_agent_config(config)
    capture = cancel is not None and args.capture_dir is not None
    lean = cancel is not None and not capture
    environment = {
        "NAV_ENVIRONMENT": "havln",
        "NAV_BRIDGE_HOST": client.host,
        "NAV_BRIDGE_PORT": str(client.port),
        "NAV_HAVLN_WORKER_ID": str(client.worker_id or 0),
        "NAV_HAVLN_EXECUTOR": args.executor,
        "NAV_HAVLN_SAVE_IMAGES": "0" if cancel is not None else "1",
        "NAV_HAVLN_LEARNED_CONFIG": str(args.learned_config.resolve()),
        "NAV_HAVLN_GEOMETRY_FORWARD_DEPTH": "1" if args.geometry_depth_guard else "0",
        "NAV_HAVLN_LEARNED_FORWARD_DEPTH": "1" if args.learned_depth_guard else "0",
        "NAV_ARTIFACTS_DIR": str(run_dir / "visuals"),
        "PYTHONPATH": os.pathsep.join(filter(None, [
            str(root / "src"), os.environ.get("PYTHONPATH", ""),
        ])),
        "NO_PROXY": os.environ["NO_PROXY"],
        "no_proxy": os.environ["no_proxy"],
    }
    if capture:
        environment["NAV_HAVLN_STEP_RECORD_DIR"] = str(run_dir / "online")
    if client.lease_id is not None:
        environment["NAV_HAVLN_LEASE_ID"] = client.lease_id
    if policy_url is not None:
        environment["NAV_HAVLN_POLICY_URL"] = policy_url

    cfg = {
        **config,
        "agent_instructions": "",
        "agent_policy": "",
        "mcp": {
            "name": "havln",
            "command": sys.executable,
            "args": ["-m", "agentvln.mcp"],
            "environment": environment,
        },
    }
    arm = {
        "skill_mode": "native",
        "skill_name": EXECUTOR_SKILLS[args.executor][0],
        "skill_names": EXECUTOR_SKILLS[args.executor],
        "_skill_snapshot_root": str(snapshot.snapshot_root),
        "prompt_mode": "minimal",
        "_agent_backend": name,
    }
    agent = get_agent_backend(name)
    project = agent.prepare_project(
        run_dir=run_dir, workspace_root=root, config=cfg, arm_cfg=arm,
        agent_cfg=agent_cfg, model_cfg=model_cfg,
    )
    agent.validate_environment(agent_cfg=agent_cfg)
    prompt = build_prompt(project, args.observe_only, args.executor)
    if cancel is not None:
        agent_cfg.update(_ephemeral=lean, _cancel_event=cancel)
    if not lean:
        (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    result = run_agent(
        agent, prompt=prompt, run_dir=run_dir, project_dir=project,
        agent_cfg=agent_cfg, model_cfg=model_cfg,
        timeout_s=int(agent_cfg.get("timeout_s", 3600)),
    )
    if not lean:
        save_command(run_dir, result)
        if result.raw_path.is_file():
            events = agent.parse(result.raw_path, run_dir / "canonical.jsonl")
            if not capture:
                for event in events:
                    if event.get("type") == "assistant_text":
                        print(event.get("text") or event.get("content") or "")
    return result


def skill_snapshot(directory):
    return create_skill_snapshot(
        source_root=Path(__file__).parent / "skills",
        run_root=directory,
        skill_set_id="havln-native-v2",
    )


def run_worker(args, config, snapshot, temp_root, worker_id, policy_url, cancel):
    client = BridgeClient(args.bridge_host, args.bridge_port, worker_id=worker_id)
    while not cancel.is_set():
        client.lease_id = uuid4().hex
        status = client.call("claim_episode")
        if status["phase"] == "failed":
            print(f"worker {worker_id}: {status['error']}", file=sys.stderr, flush=True)
            break
        if status["finished"]:
            break

        result = None
        launch_error = None
        run_dir = None
        try:
            with ExitStack() as cleanup:
                prefix = f"worker-{worker_id}-"
                if args.capture_dir is None:
                    temp = cleanup.enter_context(TemporaryDirectory(prefix=prefix, dir=temp_root))
                else:
                    temp = mkdtemp(prefix=prefix, dir=args.capture_dir)
                run_dir = Path(temp)
                result = run_episode(
                    args, config, snapshot, run_dir, client, policy_url, cancel,
                )
        except Exception as exc:
            launch_error = f"{type(exc).__name__}: {exc}"
        finally:
            status = client.call("release_episode", {"abort": True})

        if args.capture_dir is not None and run_dir is not None:
            record = {
                **status,
                "executor": args.executor,
                "worker_id": worker_id,
                "returncode": result.returncode if result else None,
                "timed_out": result.timed_out if result else False,
                "duration_s": result.duration_s if result else None,
                "launch_error": launch_error,
            }
            pending = run_dir / "run.json.tmp"
            pending.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            pending.replace(run_dir / "run.json")

        if status["done"] and status["phase"] == "ready":
            continue

        episode_id = status["episode_id"]
        if status.get("error"):
            reason = status["error"]
        elif launch_error:
            reason = launch_error
        elif result.timed_out:
            reason = "agent timeout"
        else:
            reason = f"agent exited with code {result.returncode} before episode completion"
        print(f"worker {worker_id}, episode {episode_id}: {reason}", file=sys.stderr, flush=True)
        if status["phase"] != "ready":
            break


def run_batch(args, config, client):
    workers = client.call("get_workers")["workers"]
    total = sum(worker["episode_count"] for worker in workers)
    parallelism = min(args.workers or len(workers), len(workers))
    urls = args.policy_url or [None]
    start = time.monotonic()
    interrupted = False

    print(f"HA-VLN: {total} episodes, {len(workers)} slots, {parallelism} parallel agents", flush=True)
    with TemporaryDirectory(prefix="agentvln-havln-") as temp:
        root = Path(temp)
        snapshot = skill_snapshot(root)
        cancel = Event()
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            futures = {
                pool.submit(
                    run_worker, args, config, snapshot, root, worker["worker_id"],
                    urls[index % len(urls)], cancel,
                ): worker["worker_id"]
                for index, worker in enumerate(workers)
            }
            try:
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as exc:
                        print(f"worker {futures[future]}: {exc}", file=sys.stderr, flush=True)
            except KeyboardInterrupt:
                cancel.set()
                interrupted = True

    summary = client.call("publish_results")
    print(json.dumps({
        "planned": total,
        "executor": args.executor,
        **summary,
        "duration_s": round(time.monotonic() - start, 2),
    }), flush=True)
    if interrupted:
        return 130
    return 0 if summary["completed"] == total else 1


def run_single(args, config, client):
    if len(client.call("get_workers")["workers"]) != 1:
        raise RuntimeError("单集调试需要 1 个桥接 worker。多 worker 请使用 --batch。")
    status = client.call("get_status")
    if status["phase"] != "waiting_init" or status["finished"]:
        raise RuntimeError(f"HA-VLN 当前无法启动新 episode: {status}")

    run_dir = args.output_dir.resolve() / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    )
    run_dir.mkdir(parents=True)
    snapshot = skill_snapshot(run_dir)
    print("运行目录:", run_dir, flush=True)
    result = run_episode(
        args, config, snapshot, run_dir, client, (args.policy_url or [None])[0],
    )
    ending = client.call("get_status")
    summary = {
        "mode": "observe_only" if args.observe_only else "navigate",
        "executor": args.executor,
        "episode_id": ending["episode_id"],
        "session_id": ending["session_id"],
        "returncode": result.returncode,
        "timed_out": result.timed_out,
        "initialized": ending["initialized"],
        "environment_phase": ending["phase"],
        "episode_ended": ending["done"],
        "executed_steps": ending["step_count"],
        "initialization_error": ending["initialization_error"],
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (run_dir / "run.json").write_text(text, encoding="utf-8")
    print(text)
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--learned-config", type=Path, default=Path("config/nomad.json"))
    parser.add_argument("--observe-only", action="store_true")
    parser.add_argument("--executor", choices=EXECUTOR_SKILLS, default="geometry",
                        help="Local navigation executor")
    parser.add_argument(
        "--geometry-depth-guard", action=argparse.BooleanOptionalAction, default=None,
        help="Enable geometry forward-depth checks (disabled by default)",
    )
    parser.add_argument(
        "--learned-depth-guard", action=argparse.BooleanOptionalAction, default=None,
        help="Enable learned forward-depth checks (disabled by default)",
    )
    parser.add_argument("--batch", action="store_true", help="Evaluate all bridge shards in parallel without saving agent artifacts")
    parser.add_argument("--workers", type=int, help="Maximum simultaneous agents in batch mode")
    parser.add_argument(
        "--capture-dir", type=Path,
        help="New directory to stage complete batch transcripts and atomic RGB frames for later case selection",
    )
    parser.add_argument("--bridge-host", default=os.environ.get("HAVLN_BRIDGE_HOST", "127.0.0.1"))
    parser.add_argument("--bridge-port", type=int, default=os.environ.get("HAVLN_BRIDGE_PORT", "18911"))
    parser.add_argument("--policy-url", action="append", help="Verified NoMaD endpoint; repeat to distribute workers across replicas")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("runs/debug"),
        help="Single-agent debug artifact directory. Batch action results use HA-VLN RESULTS_DIR.",
    )
    args = parser.parse_args()
    if args.workers is not None and (not args.batch or args.workers <= 0):
        parser.error("--workers requires --batch and a positive count")
    if args.batch and args.observe_only:
        parser.error("--observe-only is for single-agent debugging")
    if args.geometry_depth_guard is not None and args.executor != "geometry":
        parser.error("Geometry depth guard options require --executor geometry")
    if args.learned_depth_guard is not None and args.executor != "learned":
        parser.error("Learned depth guard options require --executor learned")
    if args.capture_dir is not None:
        if not args.batch:
            parser.error("--capture-dir requires --batch")
        args.capture_dir = args.capture_dir.resolve()
        args.capture_dir.mkdir(parents=True, mode=0o700)

    load_dotenv_from_project()
    for key in ("NO_PROXY", "no_proxy"):
        os.environ[key] = ",".join(filter(None, (
            os.environ.get(key), "127.0.0.1", "localhost", args.bridge_host,
        )))
    config = load_experiment_config(args.config)
    name, _, _ = selected_agent_config(config)
    if name not in {"codex", "codex_profile"}:
        parser.error("HA-VLN's native skill runner requires the Codex backend")

    client = BridgeClient(args.bridge_host, args.bridge_port)
    if args.batch:
        return run_batch(args, config, client)
    return run_single(args, config, client)


if __name__ == "__main__":
    raise SystemExit(main())
