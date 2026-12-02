import random
from typing import List, Optional, Tuple, Type, Union

import habitat
from habitat import Config, Env, RLEnv, VectorEnv, make_dataset
from habitat.core.dataset import ALL_SCENES_MASK



def make_env_fn(config, env_class):
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    env = env_class(config=config, dataset=dataset)
    env.seed(config.TASK_CONFIG.SEED)
    return env


def plan_evaluation_shards(config: Config, episode_limit: int, sample_seed: int = -1):
    """Split a deterministic episode selection into disjoint, scene-ordered shards."""
    gpus = config.SIMULATOR_GPU_IDS
    num_gpus = len(gpus) if isinstance(gpus, list) else 1
    capacity = num_gpus * config.NUM_ENVIRONMENTS
    if capacity <= 0:
        raise ValueError("At least one simulator worker is required")

    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    episodes = dataset.episodes
    if episode_limit > 0:
        if sample_seed >= 0:
            episodes = random.Random(sample_seed).sample(episodes, min(episode_limit, len(episodes)))
        else:
            episodes = episodes[:episode_limit]
    if not episodes:
        raise ValueError("Dataset contains no selected episodes")
    if len({str(ep.episode_id) for ep in episodes}) != len(episodes):
        raise ValueError("Selected episode IDs must be unique for action submission")

    grouped = sorted(episodes, key=lambda ep: ep.scene_id)
    worker_count = min(capacity, len(grouped))
    base, extra = divmod(len(grouped), worker_count)
    shards = []
    start = 0
    for worker in range(worker_count):
        end = start + base + (worker < extra)
        shard = grouped[start:end]
        shards.append((
            sorted({dataset.scene_from_scene_path(ep.scene_id) for ep in shard}),
            [str(ep.episode_id) for ep in shard],
        ))
        start = end
    return shards


def construct_envs(
    config: Config,
    env_class: Type[Union[Env, RLEnv]],
    workers_ignore_signals: bool = False,
    auto_reset_done: bool = True,
    episodes_allowed: Optional[List[str]] = None,
    episode_shards: Optional[List[Tuple[List[str], Optional[List[str]]]]] = None,
) -> VectorEnv:
    """Create VectorEnv object with specified config and env class type.
    To allow better performance, dataset are split into small ones for
    each individual env, grouped by scenes.
    :param config: configs that contain num_environments as well as information
    :param necessary to create individual environments.
    :param env_class: class type of the envs to be created.
    :param workers_ignore_signals: Passed to :ref:`habitat.VectorEnv`'s constructor
    :param auto_reset_done: Whether or not to automatically reset the env on done

    :return: VectorEnv object created according to specification.
    """

    num_envs_per_gpu = config.NUM_ENVIRONMENTS
    if isinstance(config.SIMULATOR_GPU_IDS, list):
        gpus = config.SIMULATOR_GPU_IDS
    else:
        gpus = [config.SIMULATOR_GPU_IDS]
    num_gpus = len(gpus)
    num_envs = num_gpus * num_envs_per_gpu

    if episodes_allowed is not None:
        config.defrost()
        config.TASK_CONFIG.DATASET.EPISODES_ALLOWED = episodes_allowed
        config.freeze()

    if episode_shards is None:
        dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE)
        scenes = config.TASK_CONFIG.DATASET.CONTENT_SCENES
        if ALL_SCENES_MASK in config.TASK_CONFIG.DATASET.CONTENT_SCENES:
            scenes = dataset.get_scenes_to_load(config.TASK_CONFIG.DATASET)

        if num_envs > 1:
            if len(scenes) == 0:
                raise RuntimeError(
                    "No scenes to load, multi-process logic relies on being able"
                    " to split scenes uniquely between processes"
                )

            if len(scenes) < num_envs and len(scenes) != 1:
                raise RuntimeError(
                    "reduce the number of GPUs or envs as there"
                    " aren't enough number of scenes"
                )

            random.shuffle(scenes)

        if len(scenes) == 1:
            scene_splits = [[scenes[0]] for _ in range(num_envs)]
        else:
            scene_splits = [[] for _ in range(num_envs)]
            for idx, scene in enumerate(scenes):
                scene_splits[idx % len(scene_splits)].append(scene)

            assert sum(map(len, scene_splits)) == len(scenes)
        episode_shards = [(split, None) for split in scene_splits]

    configs = []
    for proc_id, (scenes, ids) in enumerate(episode_shards):
        proc_config = config.clone()
        proc_config.defrost()

        task_config = proc_config.TASK_CONFIG
        task_config.SEED += proc_id
        if scenes or ids is not None:
            task_config.DATASET.CONTENT_SCENES = scenes
        if ids is not None:
            task_config.DATASET.EPISODES_ALLOWED = ids
        gpu_index = proc_id // num_envs_per_gpu
        task_config.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = gpus[gpu_index]
        task_config.SIMULATOR.AGENT_0.SENSORS = config.SENSORS

        proc_config.freeze()
        configs.append(proc_config)

    return habitat.VectorEnv(
        make_env_fn=make_env_fn,
        env_fn_args=tuple((cfg, env_class) for cfg in configs),
        auto_reset_done=auto_reset_done,
        workers_ignore_signals=workers_ignore_signals,
    )


def construct_envs_auto_reset_false(
    config: Config, env_class: Type[Union[Env, RLEnv]], *, episode_shards=None
) -> VectorEnv:
    return construct_envs(
        config, env_class, auto_reset_done=False, episode_shards=episode_shards
    )
