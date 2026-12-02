#!/usr/bin/env python3
"""Check a Phase 2 archive with the scorer's submission contract."""

import argparse
import gzip
import json
from pathlib import Path

from havln_scoring.submission_contract import SplitSpec, SubmissionManifest
from havln_scoring.validate_submission import validate_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("/data/havln2"))
    args = parser.parse_args()
    with gzip.open(args.data_dir / "HA-R2R/test/test.json.gz", "rt", encoding="utf-8") as stream:
        ids = frozenset(str(row["episode_id"]) for row in json.load(stream)["episodes"])
    manifest = SubmissionManifest(
        1, "phase2", (SplitSpec("test.json", "test", ids),),
        ("score_test", "test_sr", "test_ne", "test_cr", "test_tcr"),
    )
    validate_archive(args.archive, manifest)
    print(f"PASS: Phase 2 format and coverage for {len(ids)} episodes")


if __name__ == "__main__":
    main()
