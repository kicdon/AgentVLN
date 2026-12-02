#!/usr/bin/env python3
"""Replay a selected validation sample with the released HA-VLN scorer."""

import argparse
from pathlib import Path

from havln_scoring.coordinator import coordinate_replay
from havln_scoring.eval_utils import write_json_atomic, write_jsonl_atomic
from havln_scoring.navmesh_cache import parse_policy
from havln_scoring.replay import (
    DATA_ROOT,
    RUNTIME_ROOT,
    VALIDATION_SPLITS,
    build_validation_manifest,
    sha256_file,
)
from havln_scoring.submission_contract import (
    ContractError,
    SplitSpec,
    load_json_no_duplicates,
    validate_split_payload,
)
from havln_scoring.worker import native_adapter


def read_sample(path, requested):
    payload = load_json_no_duplicates(path)
    if not isinstance(payload, dict) or payload.get("split") not in VALIDATION_SPLITS:
        raise ContractError("Expected a val_seen or val_unseen action file")

    online_budget = payload.pop("max_episode_steps", None)
    rows = payload.get("episodes")
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and isinstance(row.get("episode_id"), str) for row in rows
    ):
        raise ContractError("episodes must be a list of objects with string episode_id values")

    wanted = frozenset(requested or (row["episode_id"] for row in rows))
    payload["episodes"] = [row for row in rows if row["episode_id"] in wanted]
    spec = SplitSpec(path.name, payload["split"], wanted)
    return validate_split_payload(payload, spec), online_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", required=True, type=Path, help="A bridge validation action JSON")
    parser.add_argument("--episode-id", action="append", help="Replay this ID. Repeat to select several.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the sample results")
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0], help="Container-visible ordinals")
    args = parser.parse_args()

    try:
        sample, online_budget = read_sample(args.actions, args.episode_id)
    except ContractError as exc:
        parser.error(str(exc))

    config = RUNTIME_ROOT / "config/challenge_submission.yaml"
    manifest = build_validation_manifest(
        {split: DATA_ROOT / "HA-R2R" / split / f"{split}_bertidx.json.gz"
         for split in VALIDATION_SPLITS},
        DATA_ROOT / "HA-R2R-tools",
        gpu_ids=args.gpu_ids,
        exp_config=config,
    )
    trusted = manifest["splits"][sample.split]["episodes"]
    unknown = sample.episodes.keys() - trusted.keys()
    if unknown:
        parser.error(f"Episode IDs outside the released {sample.split} split: {sorted(unknown)}")
    expected = {(sample.split, eid): trusted[eid]["scan_id"] for eid in sample.episodes}
    actions = {(sample.split, eid): episode.actions for eid, episode in sample.episodes.items()}

    output = args.output_dir.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output directory already exists: {output}")

    rows, audit = coordinate_replay(manifest, expected, actions, output, native_adapter, exp_config=config)
    write_jsonl_atomic(output / "episode_metrics.jsonl", rows)
    write_json_atomic(output / "run_metadata.json", {
        **audit,
        "evaluation": "official_runtime_validation_sample",
        "split": sample.split,
        "episode_count": len(rows),
        "action_file": str(args.actions.resolve()),
        "action_file_sha256": sha256_file(args.actions),
        "online_max_episode_steps": online_budget,
        "official_max_episode_steps": 500,
        "runtime_profile": manifest["runtime_profile"],
        "source_hashes": manifest["hashes"],
        "seed": manifest["seed"],
        "navmesh_policy": parse_policy(),
    })
    # The scorer's atomic writes start at 0600. Make the reports readable from
    # the host when Docker maps the container user to a different UID.
    for name in ("episode_metrics.jsonl", "run_metadata.json"):
        (output / name).chmod(0o644)
    print(f"Replayed {len(rows)} {sample.split} episodes with the released scorer.")
    print(output / "episode_metrics.jsonl")


if __name__ == "__main__":
    main()
