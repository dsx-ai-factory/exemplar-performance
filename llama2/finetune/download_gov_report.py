#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download packed SCROLLS GovReport data from a public Hugging Face dataset.

Pulls ``regisss/scrolls_gov_report_preprocessed_mlperf_2`` and writes:

    <data_dir>/train.npy
    <data_dir>/validation.npy

Usage:
    python download_gov_report.py --data_dir /data/gov_report
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)

HF_DATASET = "regisss/scrolls_gov_report_preprocessed_mlperf_2"
HF_REVISION = "21ff1233ee3e87bc780ab719c755170148aba1cb"
SPLITS = ("train", "validation")


def packed_artifact_path(data_dir: Path, split: str) -> Path:
    """Return the packed ``.npy`` path for one split."""
    return data_dir / f"{split}.npy"


def parquet_source_path(data_dir: Path, split: str) -> Path:
    """Return the downloaded parquet path for one split."""
    return data_dir / "data" / f"{split}-00000-of-00001.parquet"


def gov_report_artifacts_exist(data_dir: Path) -> bool:
    """Return whether both packed GovReport artifacts are already present."""
    return all(packed_artifact_path(data_dir, split).is_file() for split in SPLITS)


def rows_from_gov_report_parquet(parquet_path: Path) -> list[dict[str, object]]:
    """Convert one GovReport parquet split into packed ``.npy`` records."""
    table = pq.read_table(parquet_path, columns=["input_ids", "labels"])
    records: list[dict[str, object]] = []
    for input_ids, labels in zip(
        table.column("input_ids").to_pylist(),
        table.column("labels").to_pylist(),
        strict=True,
    ):
        if input_ids is None or labels is None:
            raise ValueError(f"GovReport parquet is missing input_ids or labels: {parquet_path}")
        records.append(
            {
                "input_ids": input_ids,
                "loss_mask": [int(token != -100) for token in labels],
                "seq_start_id": [0],
            }
        )
    if not records:
        raise ValueError(f"GovReport parquet contained no rows: {parquet_path}")
    return records


def convert_split(data_dir: Path, split: str) -> Path:
    """Convert one downloaded parquet split into a packed ``.npy`` artifact."""
    input_file = parquet_source_path(data_dir, split)
    if not input_file.is_file():
        raise FileNotFoundError(f"Downloaded GovReport parquet not found: {input_file}")

    output_file = packed_artifact_path(data_dir, split)
    logger.info("Converting %s split to %s", split, output_file)
    records = rows_from_gov_report_parquet(input_file)

    # Write to a temp file in the destination directory and atomically replace the
    # final name only after the write is flushed and closed. The temp name does not
    # end in ``.npy`` so retry/launcher checks never mistake partial output for a
    # complete artifact, and an existing complete artifact survives a failed write.
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_file.parent, prefix=f".{split}.", suffix=".tmp", delete=False
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            np.save(tmp_file, records, allow_pickle=True)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, output_file)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return output_file


def download_and_process(data_dir: Path, *, force: bool = False) -> None:
    """Download the public GovReport snapshot and write packed ``.npy`` files."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if gov_report_artifacts_exist(data_dir) and not force:
        logger.info("GovReport packed files already exist in %s; skipping download.", data_dir)
        return

    logger.info("Downloading %s@%s into %s", HF_DATASET, HF_REVISION, data_dir)
    snapshot_download(
        HF_DATASET,
        revision=HF_REVISION,
        allow_patterns="*.parquet",
        local_dir=str(data_dir),
        max_workers=8,
        repo_type="dataset",
    )

    for split in SPLITS:
        convert_split(data_dir, split)

    shutil.rmtree(data_dir / "data", ignore_errors=True)
    if not gov_report_artifacts_exist(data_dir):
        raise FileNotFoundError(f"GovReport conversion did not produce packed files in {data_dir}")
    logger.info("GovReport dataset is ready at %s", data_dir)


def main() -> None:
    """Download and convert packed SCROLLS GovReport artifacts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Directory that will contain train.npy and validation.npy.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing packed files.",
    )
    args = parser.parse_args()
    download_and_process(args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
