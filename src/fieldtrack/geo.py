"""Small geodesy helpers: distances, local metric coordinates and track densification."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in metres (vectorised)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def to_local_xy(lat, lon, lat0: float | None = None, lon0: float | None = None):
    """Project to a flat local frame in metres (equirectangular around the centre).

    Accurate to well under 1 % over the tens of kilometres a farm machine covers in a day,
    which is plenty for grid-based analysis.
    """
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat0 = float(np.nanmean(lat)) if lat0 is None else lat0
    lon0 = float(np.nanmean(lon)) if lon0 is None else lon0
    x = np.radians(lon - lon0) * EARTH_RADIUS_M * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * EARTH_RADIUS_M
    return x, y


def densify(x: np.ndarray, y: np.ndarray, spacing: float, max_gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Insert points every ``spacing`` metres along each segment shorter than ``max_gap``.

    Makes grid coverage independent of the GPS sampling rate. Longer segments are
    signal gaps and are not interpolated.
    """
    dx, dy = np.diff(x), np.diff(y)
    seg = np.hypot(dx, dy)
    n = np.where(seg < max_gap, np.ceil(seg / spacing).astype(int), 1)
    n = np.maximum(n, 1)
    start = np.repeat(np.arange(len(seg)), n)
    offsets = np.repeat(np.cumsum(n) - n, n)
    frac = (np.arange(n.sum()) - offsets) / np.repeat(n, n)
    xs = np.r_[x[start] + frac * dx[start], x[-1:]]
    ys = np.r_[y[start] + frac * dy[start], y[-1:]]
    return xs, ys
