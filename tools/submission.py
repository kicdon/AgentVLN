#!/usr/bin/env python3
"""Prepare action archives from per-episode navigation runs."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ACTIONS = {"STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN"}
PHASE_SPLITS = {"phase1": ("val_seen", "val_unseen"), "phase2": ("test",)}


def public_episodes(data_dir, split):
    path = data_dir / "HA-R2R" / split / f"{split}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)["episodes"]


def read_actions(payload):
    if payload["format_version"] != 1:
        raise ValueError("Expected action format_version 1")
    actions = {}
    for row in payload["episodes"]:
        episode_id, sequence = row["episode_id"], row["actions"]
        if (not isinstance(episode_id, str) or episode_id in actions
                or not isinstance(sequence, list) or not 1 <= len(sequence) <= 500
                or any(not isinstance(action, str) or action not in ACTIONS for action in sequence)
                or "STOP" in sequence[:-1]
                or (len(sequence) < 500 and sequence[-1] != "STOP")):
            raise ValueError(f"Invalid action sequence for {episode_id}")
        actions[episode_id] = sequence
    return payload["split"], actions


def read_archive(path, splits):
    entries = {}
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(f"{split}.json" for split in splits):
            raise ValueError("Unexpected archive members")
        for split in splits:
            actual, entries[split] = read_actions(json.loads(archive.read(f"{split}.json")))
            if actual != split:
                raise ValueError(f"Invalid split in {split}.json")
    return entries


def write_archive(path, entries, data_dir):
    path.parent.mkdir(parents=True, exist_ok=True)
    path = path.resolve()
    for split, actions in entries.items():
        expected = {str(row["episode_id"]) for row in public_episodes(data_dir, split)}
        if actions.keys() != expected:
            raise ValueError(
                f"{split}: {len(expected - actions.keys())} missing and "
                f"{len(actions.keys() - expected)} unknown episode IDs"
            )
    with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as stream:
        draft = Path(stream.name)
    try:
        with ZipFile(draft, "w", compression=ZIP_DEFLATED) as archive:
            for split, actions in entries.items():
                payload = {"format_version": 1, "split": split, "episodes": [
                    {"episode_id": i, "actions": actions[i]} for i in sorted(actions, key=int)
                ]}
                archive.writestr(f"{split}.json", json.dumps(payload, separators=(",", ":")))
        if read_archive(draft, entries) != entries:
            raise RuntimeError("Archive round-trip failed")
        draft.chmod(0o644)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)
    print(path)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASE_SPLITS, default="phase2")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Full submission to update")
    parser.add_argument("--actions", type=Path, nargs="+", required=True)
    parser.add_argument("--fill-stop", action="store_true",
                        help="Use STOP where neither an input nor the base provides an episode")
    args = parser.parse_args()

    splits = PHASE_SPLITS[args.phase]
    entries = read_archive(args.base, splits) if args.base else {split: {} for split in splits}
    for path in args.actions:
        split, update = read_actions(json.loads(path.read_bytes()))
        if split not in entries:
            parser.error(f"{split} is not part of {args.phase}")
        entries[split].update(update)
    if args.fill_stop:
        for split, actions in entries.items():
            for episode in public_episodes(args.data_dir, split):
                actions.setdefault(str(episode["episode_id"]), ["STOP"])
    write_archive(args.output, entries, args.data_dir)


if __name__ == "__main__":
    main()
