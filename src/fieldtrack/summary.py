"""Per-machine and per-field summaries of classified telemetry."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _durations(df: pd.DataFrame, max_gap_s: float) -> np.ndarray:
    """Seconds attributed to each fix: time until the next fix, capped to skip data gaps."""
    nxt = df.groupby("machine")["time"].shift(-1)
    d = (nxt - df["time"]).dt.total_seconds().to_numpy()
    d = np.nan_to_num(d, nan=0.0)
    return np.where(d > max_gap_s, 0.0, d)


def machine_summary(df: pd.DataFrame, max_gap_s: float = 600.0) -> pd.DataFrame:
    """Hours, distance and (if available) fuel per machine, split into field and road.

    Gaps longer than ``max_gap_s`` (engine off, no signal) are not counted as time.
    """
    d = df.copy()
    d["_h"] = _durations(d, max_gap_s) / 3600
    d["_km"] = d.groupby("machine")["step_m"].shift(-1).fillna(0).to_numpy() / 1000
    d.loc[d["_h"] == 0, "_km"] = 0.0  # no distance across gaps
    field, road = d["mode"] == "field", d["mode"] == "road"
    moving = d["moving"]

    g = d.groupby("machine")
    out = pd.DataFrame({
        "total_h": g["_h"].sum(),
        "field_h": d[field].groupby("machine")["_h"].sum(),
        "road_h": d[road].groupby("machine")["_h"].sum(),
        "idle_h": d[~moving].groupby("machine")["_h"].sum(),
        "field_km": d[field].groupby("machine")["_km"].sum(),
        "road_km": d[road].groupby("machine")["_km"].sum(),
    }).fillna(0.0)
    out["field_share"] = np.where(out["total_h"] > 0, out["field_h"] / out["total_h"], np.nan)
    if "field_id" in d:
        out["fields"] = d[d["field_id"] > 0].groupby("machine")["field_id"].nunique()
        out["fields"] = out["fields"].fillna(0).astype(int)
    if "fuel_lph" in d and d["fuel_lph"].notna().any():
        d["_l"] = d["fuel_lph"].fillna(0) * d["_h"]
        out["fuel_field_l"] = d[field].groupby("machine")["_l"].sum()
        out["fuel_road_l"] = d[road].groupby("machine")["_l"].sum()
        out = out.fillna(0.0)
    if "label" in d and d["label"].notna().any():
        lab = d[d["label"].notna()]
        out["accuracy"] = (lab["mode"] == lab["label"]).groupby(lab["machine"]).mean()
    return out


def field_summary(df: pd.DataFrame, implement_width_m: float | None = None, max_gap_s: float = 600.0) -> pd.DataFrame:
    """One row per detected field.

    Columns: ``size_ha`` (convex-hull outline of the field), ``worked_ha`` (distance driven
    while working x implement width; needs ``implement_width_m``; exceeds ``size_ha`` when
    passes overlap or the field is worked twice), ``hours``, ``machines``, centre and times.
    """
    from .fields import hull_area_ha

    cols = ["field_id", "size_ha", "worked_ha", "hours", "machines", "lat", "lon", "first_seen", "last_seen"]
    if "field_id" not in df or not (df["field_id"] > 0).any():
        return pd.DataFrame(columns=cols)
    hours = _durations(df, max_gap_s) / 3600
    km = df.groupby("machine")["step_m"].shift(-1).fillna(0).to_numpy() / 1000
    km = np.where(hours > 0, km, 0.0)
    d = df.assign(_h=hours, _km=km)
    d = d[d["field_id"] > 0]
    g = d.groupby("field_id")
    out = pd.DataFrame({
        "size_ha": pd.Series({fid: hull_area_ha(f["lat"].to_numpy(), f["lon"].to_numpy()) for fid, f in g}),
        "worked_ha": (d[d["moving"]].groupby("field_id")["_km"].sum() * 1000 * implement_width_m / 1e4
                      if implement_width_m else np.nan),
        "hours": g["_h"].sum(),
        "machines": g["machine"].nunique(),
        "lat": g["lat"].mean(),
        "lon": g["lon"].mean(),
        "first_seen": g["time"].min(),
        "last_seen": g["time"].max(),
    })
    return out.rename_axis("field_id").reset_index()[cols]
