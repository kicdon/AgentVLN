"""Sample unique episode IDs from a public HA-VLN split with a recorded seed."""

import argparse
import gzip
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "val_seen", "val_unseen"), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.data_dir / "HA-R2R" / args.split / f"{args.split}.json.gz"
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        ids = [str(row["episode_id"]) for row in json.load(stream)["episodes"]]
    if len(ids) != len(set(ids)):
        parser.error("Dataset contains duplicate episode IDs")
    excluded = set()
    for path in args.exclude:
        rows = json.loads(path.read_bytes())
        if not isinstance(rows, list) or any(not isinstance(row, (str, int)) for row in rows):
            parser.error(f"{path}: expected a JSON list of episode IDs")
        excluded.update(map(str, rows))
    eligible = [item for item in ids if item not in excluded]
    if not 1 <= args.count <= len(eligible):
        parser.error(f"Sample count must be between 1 and {len(eligible)}")
    selected = random.Random(args.seed).sample(eligible, args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
