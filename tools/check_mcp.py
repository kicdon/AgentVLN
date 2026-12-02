"""Run a fresh episode through the local MCP server without a model."""

import argparse
import asyncio
import json
import sys
from uuid import uuid4

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from agentvln_core.backends.habitat.bridge_client import BridgeClient


def reply(result):
    if result.isError:
        raise RuntimeError(result.content)
    return json.loads(next(block.text for block in result.content if block.type == "text"))


async def run(args):
    lease = uuid4().hex
    bridge = BridgeClient("127.0.0.1", args.port, worker_id=args.worker, lease_id=lease)
    status = bridge.call("claim_episode")
    if status["finished"] or status["phase"] == "failed":
        raise RuntimeError("The requested worker must have a fresh episode")
    settings = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentvln.mcp"],
        env={
            "NAV_BRIDGE_HOST": "127.0.0.1",
            "NAV_BRIDGE_PORT": str(args.port),
            "NAV_HAVLN_WORKER_ID": str(args.worker),
            "NAV_HAVLN_LEASE_ID": lease,
            "NAV_HAVLN_EXECUTOR": args.executor,
            "NAV_HAVLN_POLICY_URL": args.policy_url,
            "NAV_HAVLN_LEARNED_FORWARD_DEPTH": "0",
            "NAV_HAVLN_GEOMETRY_FORWARD_DEPTH": "0",
            "NAV_HAVLN_SAVE_IMAGES": "0",
        },
    )
    try:
        async with stdio_client(settings) as (receive, send):
            async with ClientSession(receive, send) as session:
                await session.initialize()
                names = {tool.name for tool in (await session.list_tools()).tools}
                expected = {"init_scene", "havln_observe", "havln_route_progress", "havln_depth_grid",
                            "look_vertical", "turn", "havln_local_navigate", "havln_stop"}
                if args.executor == "geometry":
                    expected.add("havln_check_stop")
                if not expected <= names:
                    raise RuntimeError(f"Missing tool names: {sorted(expected - names)}")
                initial = await session.call_tool("init_scene", {})
                current = reply(initial)
                if not any(block.type == "image" for block in initial.content):
                    raise RuntimeError("MCP initialization did not return a camera frame")
                print(json.dumps({key: current[key] for key in ("episode_id", "step_count")}))
                point = args.point or ((0.5, 0.8) if args.executor == "learned" else None)
                if point is not None:
                    requested = await session.call_tool("havln_local_navigate", {
                        "observation_id": current["observation_id"],
                        "expected_step": current["step_count"],
                        "point": list(point),
                        "max_atomic_steps": 2,
                    })
                    result = reply(requested)
                    data = result["data"]
                    if not result["ok"] or (
                        args.executor == "learned"
                        and (data.get("replans", 0) < 1 or data.get("status") == "policy_error")
                    ):
                        raise RuntimeError(result)
                    print(json.dumps({
                        key: data[key]
                        for key in ("status", "reason", "replans", "actions_executed") if key in data
                    }))
                    if data.get("requires_observe"):
                        reply(await session.call_tool("havln_observe", {}))
                stopped = await session.call_tool("havln_stop", {})
                reply(stopped)
    finally:
        ended = bridge.call("release_episode", {"abort": True})
    if not ended["done"]:
        raise RuntimeError("The smoke episode did not complete")
    bridge.call("publish_results")
    print(f"MCP {args.executor} tools, RGB, STOP, and action export passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18911)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--executor", choices=("geometry", "learned"), default="geometry")
    parser.add_argument("--policy-url", default="http://127.0.0.1:18914")
    parser.add_argument("--point", nargs=2, type=float, help="Normalized x y for a local navigation smoke check")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
