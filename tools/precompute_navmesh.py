"""Precompute missing per-frame NavMeshes for a HA-VLN split."""

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import habitat_extensions  # Register the released Habitat extensions.
import habitat_sim
from habitat.sims import make_sim
from HASimulator.environments import HAVLNCE
from vlnce_baselines.config.default import get_config


def build_scene(task, scene, cache):
    scan = scene.parent.name
    paths = [cache / scan / f"{scan}_{frame:03d}.navmesh" for frame in range(120)]
    missing = [(frame, path) for frame, path in enumerate(paths) if not path.is_file()]
    if not missing:
        return 0
    paths[0].parent.mkdir(parents=True, exist_ok=True)

    task = task.clone()
    task.defrost()
    task.SIMULATOR.SCENE = str(scene)
    task.freeze()
    sim = make_sim(id_sim=task.SIMULATOR.TYPE, config=task.SIMULATOR)
    try:
        humans = HAVLNCE(task, sim)
        settings = habitat_sim.nav.NavMeshSettings()
        settings.set_defaults()
        settings.agent_radius = 0.1
        settings.agent_height = 1.5
        created = 0
        for frame, path in missing:
            humans.refresh_human_model(frame)
            if not sim.recompute_navmesh(sim.pathfinder, settings, include_static_objects=True):
                raise RuntimeError(f"Could not compute {path}")
            with NamedTemporaryFile(dir=path.parent, suffix=".navmesh") as pending:
                if not sim.pathfinder.save_nav_mesh(pending.name):
                    raise RuntimeError(f"Could not save {path}")
                if not habitat_sim.PathFinder().load_nav_mesh(pending.name):
                    raise RuntimeError(f"Could not reload {path}")
                os.chmod(pending.name, 0o644)
                try:
                    os.link(pending.name, path)
                except FileExistsError:
                    continue  # Another process saved this frame while it was being computed.
                created += 1
        return created
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "val_seen", "val_unseen"), required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()

    data = args.data_dir.resolve()
    dataset = data / "HA-R2R" / args.split / f"{args.split}.json.gz"
    with gzip.open(dataset, "rt", encoding="utf-8") as stream:
        scenes = sorted({episode["scene_id"] for episode in json.load(stream)["episodes"]})
    if not scenes:
        parser.error(f"No scenes found in {dataset}")
    cache = data / "recompute_navmesh"
    task = get_config("/app/config/challenge_submission.yaml").TASK_CONFIG.clone()
    task.defrost()
    task.SIMULATOR.HUMAN_GLB_PATH = str(data / "HAPS2_0")
    task.SIMULATOR.HUMAN_INFO_PATH = str(data / "Multi-Human-Annotations/human_motion.json")
    task.SIMULATOR.RECOMPUTE_NAVMESH_PATH = str(cache)
    task.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = args.gpu_id
    task.freeze()
    for scene_id in scenes:
        scene = data / "scene_datasets" / scene_id
        created = build_scene(task, scene, cache)
        print(f"{scene.parent.name}: {created} new NavMeshes", flush=True)


if __name__ == "__main__":
    main()
