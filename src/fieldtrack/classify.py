"""Field-work vs. road-transport classification of GPS tracks.

Idea: **fields are covered in two dimensions, roads in one.** A harvester or tractor
working a field drives pass after pass a few metres apart, so around any field point
the surrounding area is densely "painted" by the track. On a road the track is a thin
line, and when the machine is parked it is a single spot.

For every machine the track is (1) projected to metres, (2) densified so the GPS sampling
rate doesn't matter, (3) rasterised onto a fine grid, and (4) for each GPS fix we measure
**coverage**: the share of grid cells in a square window around it that the machine ever
visited. Coverage above a threshold means field work. A short centred moving vote then
removes isolated flips.

Tuned on 90 labelled harvester tracks (1.05 M points) from the public
*Field-road mode mining* dataset, this single transparent rule reaches 97.7 % accuracy
in track-grouped cross-validation, on par with a gradient-boosting model on six features
and well above a speed-band heuristic (85 %). See ``examples/benchmark_real_data.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geo import densify, to_local_xy


@dataclass(frozen=True)
class ClassifierParams:
    """Parameters of the coverage rule (defaults tuned on the public benchmark).

    The only setting most users need is ``implement_width_m``: the working width of the
    implement (cutting width of a combine, width of a plough, seeder or sprayer boom). For
    straight passes, coverage is roughly *cell size / pass spacing*, so the grid is scaled
    with the implement and the same threshold works from 2 m harvesters to wide sprayers.

    Attributes:
        implement_width_m: Working width in metres (2.5 m = the benchmark's harvesters).
        threshold: Coverage share above which a point counts as field work.
        smooth_s: Width (seconds) of the centred majority vote over time; 0 disables it.
        max_gap_m: Segments longer than this are GPS gaps and are not interpolated.
        idle_kmh: Speeds below this count as standing still.
        cell_m: Override the grid cell size (default ``0.8 x implement width``).
        window_m: Override the neighbourhood half-width (default ``8.4 x implement width``).
    """

    implement_width_m: float = 2.5
    threshold: float = 0.25
    smooth_s: float = 60.0
    max_gap_m: float = 300.0
    idle_kmh: float = 0.5
    cell_m: float | None = None
    window_m: float | None = None

    def __post_init__(self) -> None:
        if self.implement_width_m <= 0:
            raise ValueError("implement_width_m must be positive")
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be between 0 and 1")

    @property
    def cell(self) -> float:
        return self.cell_m if self.cell_m is not None else 0.8 * self.implement_width_m

    @property
    def window(self) -> float:
        return self.window_m if self.window_m is not None else 8.4 * self.implement_width_m

    @property
    def half_cells(self) -> int:
        return max(1, int(round((self.window - self.cell / 2) / self.cell)))


def coverage(x: np.ndarray, y: np.ndarray, params: ClassifierParams | None = None) -> np.ndarray:
    """Share of visited grid cells in the window around each point of a single track."""
    params = params or ClassifierParams()
    c, h = params.cell, params.half_cells
    xd, yd = densify(x, y, spacing=c / 2, max_gap=params.max_gap_m)
    x0, y0 = min(xd.min(), x.min()), min(yd.min(), y.min())

    def cells(a, b):
        return np.floor((a - x0) / c).astype(np.int64) + h + 1, np.floor((b - y0) / c).astype(np.int64) + h + 1

    gx, gy = cells(xd, yd)
    grid = np.zeros((gx.max() + h + 2, gy.max() + h + 2), dtype=np.int32)
    grid[gx, gy] = 1
    S = grid.cumsum(0).cumsum(1)  # summed-area table -> O(1) window sums
    px, py = cells(x, y)
    total = S[px + h, py + h] - S[px - h - 1, py + h] - S[px + h, py - h - 1] + S[px - h - 1, py - h - 1]
    return total / (2 * h + 1) ** 2


def _moving_vote(flag: np.ndarray, t: pd.Series, seconds: float) -> np.ndarray:
    if seconds <= 0 or len(flag) < 3:
        return flag
    s = pd.Series(flag.astype(float), index=pd.DatetimeIndex(t))
    s = s[~s.index.duplicated()]
    voted = s.rolling(pd.Timedelta(seconds=seconds), center=True, min_periods=1).mean() > 0.5
    return voted.reindex(pd.DatetimeIndex(t), method="nearest").to_numpy()


def classify_track(track: pd.DataFrame, params: ClassifierParams | None = None) -> pd.DataFrame:
    """Classify one machine's track (standardised table, sorted by time).

    Adds ``x``/``y`` (m), ``step_m``, ``dt_s``, ``gps_speed_kmh``, ``coverage``, ``mode``
    (``field``/``road``) and ``moving``.
    """
    params = params or ClassifierParams()
    df = track.copy()
    x, y = to_local_xy(df["lat"].to_numpy(), df["lon"].to_numpy())
    df["x"], df["y"] = x, y
    step = np.r_[0.0, np.hypot(np.diff(x), np.diff(y))]
    dt = np.r_[0.0, np.diff(df["time"].to_numpy()).astype("timedelta64[ms]").astype(float) / 1000]
    df["step_m"], df["dt_s"] = step, dt
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(dt > 0, step / dt * 3.6, 0.0)
    # median over ~5 fixes suppresses GPS jitter spikes
    df["gps_speed_kmh"] = pd.Series(v).rolling(5, center=True, min_periods=1).median().to_numpy()
    speed = df["speed_kmh"] if "speed_kmh" in df else df["gps_speed_kmh"]
    df["moving"] = speed.to_numpy() >= params.idle_kmh

    df["coverage"] = coverage(x, y, params)
    field = _moving_vote(df["coverage"].to_numpy() > params.threshold, df["time"], params.smooth_s)
    df["mode"] = np.where(field, "field", "road")
    return df


def classify(df: pd.DataFrame, params: ClassifierParams | None = None) -> pd.DataFrame:
    """Classify every machine in a standardised telemetry table."""
    params = params or ClassifierParams()
    parts = [classify_track(g, params) for _, g in df.groupby("machine", sort=False)]
    return pd.concat(parts, ignore_index=True) if parts else df.assign(mode=pd.Series(dtype=str))


def accuracy(df: pd.DataFrame) -> float:
    """Share of points whose predicted ``mode`` equals the ground-truth ``label``."""
    m = df["label"].notna()
    return float((df.loc[m, "mode"] == df.loc[m, "label"]).mean())
