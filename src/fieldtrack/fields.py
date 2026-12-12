"""Group field-work points into individual fields and measure them."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .geo import to_local_xy


def find_fields(
    df: pd.DataFrame,
    cell_m: float = 5.0,
    join_m: float = 15.0,
    min_area_ha: float = 0.05,
) -> pd.DataFrame:
    """Assign a ``field_id`` to field-work points (``-1`` for road points / tiny patches).

    Field outlines are approximated by convex hulls (see :func:`hull_area_ha`), so strongly
    concave plots (L-shapes) are reported somewhat larger than they are.

    All machines are pooled, so several machines working the same field share an id.
    Field points are rasterised, grown by ``join_m`` so neighbouring passes connect, and
    split into connected components. Components smaller than ``min_area_ha`` are ignored.

    Args:
        df: Output of :func:`fieldtrack.classify`.
        cell_m: Raster resolution.
        join_m: Gaps up to this size between passes are bridged.
        min_area_ha: Minimum worked area for a field.
    """
    from scipy import ndimage

    out = df.copy()
    out["field_id"] = -1
    is_field = (out["mode"] == "field").to_numpy()
    if not is_field.any():
        return out

    x, y = to_local_xy(out["lat"].to_numpy(), out["lon"].to_numpy())
    ix = np.floor((x - x.min()) / cell_m).astype(int)
    iy = np.floor((y - y.min()) / cell_m).astype(int)
    grid = np.zeros((ix.max() + 1, iy.max() + 1), dtype=bool)
    grid[ix[is_field], iy[is_field]] = True

    r = max(1, int(round(join_m / cell_m)))
    grown = ndimage.binary_dilation(grid, structure=np.ones((2 * r + 1, 2 * r + 1), bool))
    labels, n = ndimage.label(grown)
    worked = np.bincount(labels[grid], minlength=n + 1) * cell_m**2 / 1e4  # rough size, for filtering
    keep = np.flatnonzero(worked >= min_area_ha)
    keep = keep[keep > 0]

    lab = np.where(is_field, labels[ix, iy], 0)
    lat, lon = out["lat"].to_numpy(), out["lon"].to_numpy()
    size = {k: hull_area_ha(lat[lab == k], lon[lab == k]) for k in keep}
    remap = np.full(n + 1, -1)
    for new_id, k in enumerate(sorted(keep, key=lambda k: -size[k]), start=1):  # largest field = 1
        remap[k] = new_id
    out["field_id"] = np.where(is_field, remap[lab], -1)
    return out


def hull_area_ha(lat: np.ndarray, lon: np.ndarray) -> float:
    """Area (ha) of the convex hull around a set of points: the outline of a worked field."""
    from scipy.spatial import ConvexHull, QhullError

    x, y = to_local_xy(lat, lon)
    pts = np.unique(np.c_[np.round(x, 1), np.round(y, 1)], axis=0)
    if len(pts) < 3:
        return 0.0
    try:
        return float(ConvexHull(pts).volume / 1e4)  # in 2-D, "volume" is the area
    except QhullError:  # all points on a line
        return 0.0
