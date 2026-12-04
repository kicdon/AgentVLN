"""Select episodes without collision-free success from a HA-VLN scoring archive."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def failed_episodes(scoring_zip, split):
    seen = set()
    failed = []
    with ZipFile(scoring_zip) as archive, archive.open("episode_metrics.jsonl") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != split or row["completion_state"] != "complete":
                continue
            episode_id = row["episode_id"]
            if not isinstance(episode_id, str) or not episode_id or episode_id in seen:
                raise ValueError(f"Invalid or duplicate {split} episode ID: {episode_id!r}")
            seen.add(episode_id)
            if row["success"] != 1 or row["adjusted_collision_count"] > 0:
                failed.append(episode_id)
    if not seen:
        raise ValueError(f"The scoring archive contains no completed {split} episodes")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scoring_zip", type=Path)
    parser.add_argument("--split", choices=("test", "val_seen", "val_unseen"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        ids = failed_episodes(args.scoring_zip, args.split)
    except (OSError, BadZipFile, KeyError, ValueError) as exc:
        parser.error(f"{args.scoring_zip}: {exc}")
    if not ids:
        parser.error(f"All completed {args.split} episodes achieved collision-free success")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(ids)} {args.split} episodes: {args.output}")


if __name__ == "__main__":
    main()
