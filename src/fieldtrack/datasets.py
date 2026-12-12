"""Public benchmark data: labelled GNSS tracks of agricultural machinery.

The *Field-road mode mining* dataset (AgriMachineryBigData on GitHub) contains 100
harvester trajectories recorded every 2 s in Shandong province, China, each point
labelled as field work (1) or road / off-field (0). It ships as a RAR archive of Excel
files, so extracting it needs one of: ``unar`` (``apt install unar`` / ``brew install unar``),
``unrar`` or ``bsdtar``, via the ``rarfile`` package (``pip install 'fieldtrack[benchmark]'``).

The data is downloaded on demand and not redistributed with this project; see the
upstream repository for terms of use.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from .io import standardize

ARCHIVE_URL = ("https://raw.githubusercontent.com/AgriMachineryBigData/"
               "Field-road_mode_mining/main/rawData.rar")
DEFAULT_CACHE = Path.home() / ".cache" / "fieldtrack"


def download_field_road_benchmark(cache_dir: str | Path = DEFAULT_CACHE, force: bool = False) -> pd.DataFrame:
    """Download, extract and standardise the benchmark (cached as Parquet after the first run).

    Returns a standard table with ``machine`` = track number and ``label`` = field/road.
    Tracks that fail to extract are skipped with a warning.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    parquet = cache / "field_road_benchmark.parquet"
    if parquet.exists() and not force:
        return pd.read_parquet(parquet)

    archive = cache / "rawData.rar"
    if not archive.exists() or force:
        urllib.request.urlretrieve(ARCHIVE_URL, archive)

    import rarfile  # optional dependency

    frames = []
    with rarfile.RarFile(archive) as rf:
        for info in rf.infolist():
            if not info.filename.endswith(".xlsx"):
                continue
            try:
                with rf.open(info) as fh:
                    raw = pd.read_excel(fh, engine="openpyxl")
            except Exception as exc:  # corrupted members exist in the upstream archive
                print(f"skipping {info.filename}: {exc}")
                continue
            raw.insert(0, "track_id", Path(info.filename).stem)
            frames.append(raw)
    df = standardize(pd.concat(frames, ignore_index=True))
    df.to_parquet(parquet)
    return df
