# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path


def request_count(summary: dict, metric: str) -> int:
    if metric not in summary:
        return 0

    stats = summary[metric]
    value = stats.get("avg") if isinstance(stats, dict) else None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if type(value) is not int or value < 0:
        raise ValueError(f"{metric}.avg must be a non-negative integer")
    return value


def main(artifact_dir: Path) -> int:
    summary_path = artifact_dir / "profile_export_aiperf.json"
    csv_path = artifact_dir / "profile_export_aiperf.csv"
    missing = [path for path in (summary_path, csv_path) if not path.is_file()]
    if missing:
        for path in missing:
            print(f"ERROR: Missing AIPerf export: {path}", file=sys.stderr)
        return 1

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            raise ValueError("expected a JSON object")
        metadata = summary.get("metadata")
        if not isinstance(metadata, dict) or metadata.get("submission_valid") is not True:
            raise ValueError("metadata.submission_valid must be true")
        successful = request_count(summary, "request_count")
        failed = request_count(summary, "error_request_count")
    except (OSError, ValueError) as exc:
        print(f"ERROR: Invalid AIPerf summary {summary_path}: {exc}", file=sys.stderr)
        return 1

    total = successful + failed
    if total == 0:
        print(f"ERROR: No completed requests in {summary_path}", file=sys.stderr)
        return 1
    if 100 * failed >= 3 * total:
        print(f"ERROR: {failed} of {total} requests failed (at or above 3%)", file=sys.stderr)
        return 1

    print(f"{failed} of {total} requests failed")
    print("SUCCESS")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
