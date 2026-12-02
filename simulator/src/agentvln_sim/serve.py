"""Start independently leased HA-VLN Habitat workers."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from habitat import Config
from habitat_extensions.config.default import get_extended_config
from .bridge import configure_agentvln_eval, serve_agentvln_bridge
from .environment import HAVLNCEInferenceEnv
from .workers import construct_envs_auto_reset_false, plan_evaluation_shards


def config_from_args(args):
    data = args.data_dir.resolve()
    task = get_extended_config(str(Path(__file__).with_name("task.yaml")))
    task.defrost()
    task.DATASET.DATA_PATH = str(data / "HA-R2R/{split}/{split}.json.gz")
    task.DATASET.SCENES_DIR = str(data / "scene_datasets") + "/"
    task.SIMULATOR.HUMAN_GLB_PATH = str(data / "HAPS2_0")
    task.SIMULATOR.HUMAN_INFO_PATH = str(data / "Multi-Human-Annotations/human_motion.json")
    task.SIMULATOR.RECOMPUTE_NAVMESH_PATH = str(data / "recompute_navmesh")
    if args.episode_ids is not None:
        ids = json.loads(args.episode_ids.read_text(encoding="utf-8"))
        if (not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("--episode-ids must contain a nonempty JSON array of unique string IDs")
        task.DATASET.EPISODES_ALLOWED = ids
    task.freeze()
    return configure_agentvln_eval(Config({
        "TASK_CONFIG": task,
        "SIMULATOR_GPU_IDS": args.gpu_ids,
        "NUM_ENVIRONMENTS": args.envs_per_gpu,
        "RESULTS_DIR": str(args.output.resolve()),
        "SENSORS": ["RGB_SENSOR", "DEPTH_SENSOR"],
        "EVAL": {
            "SPLIT": args.split,
            "MAX_EPISODE_STEPS": args.max_steps,
            "AGENTVLN_CAMERA_PITCH": args.camera_pitch,
            "AGENTVLN_CLOCK_MODE": args.clock,
            "AGENTVLN_ACTION_DURATION_MS": 20.0,
        },
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val_seen", "val_unseen", "test"), default="val_unseen")
    parser.add_argument("--episode-ids", type=Path)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--envs-per-gpu", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--clock", choices=("habitat", "fixed"), default="habitat")
    parser.add_argument("--no-camera-pitch", dest="camera_pitch", action="store_false")
    args = parser.parse_args()
    if (not 2 <= args.max_steps <= 500 or args.envs_per_gpu < 1
            or min(args.gpu_ids) < 0 or len(set(args.gpu_ids)) != len(args.gpu_ids)):
        parser.error("Use 2–500 atomic actions, unique nonnegative GPU IDs, and at least one environment per GPU")
    cfg = config_from_args(args)
    random.seed(cfg.TASK_CONFIG.SEED)
    np.random.seed(cfg.TASK_CONFIG.SEED)
    shards = plan_evaluation_shards(cfg, -1)
    if args.episode_ids is not None:
        expected = set(cfg.TASK_CONFIG.DATASET.EPISODES_ALLOWED)
        actual = {episode_id for _, shard in shards for episode_id in shard}
        if actual != expected:
            parser.error("Unknown episode IDs: " + ", ".join(sorted(expected - actual)))
    serve_agentvln_bridge(
        cfg, shards, lambda: construct_envs_auto_reset_false(cfg, HAVLNCEInferenceEnv, episode_shards=shards)
    )


if __name__ == "__main__":
    main()
