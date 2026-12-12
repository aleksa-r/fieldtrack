"""Reading telemetry files and normalising column names.

Every analysis function works on a *standard* table with these columns:

==============  ==========================================================
``machine``     machine / vehicle identifier (string)
``time``        timestamp (``datetime64``)
``lat``         latitude in degrees (WGS84)
``lon``         longitude in degrees
``speed_kmh``   optional: reported ground speed
``fuel_lph``    optional: fuel rate in litres per hour
``label``       optional: ground-truth mode (``field`` / ``road``) for evaluation
==============  ==========================================================

:func:`standardize` recognises common spellings (``GpsLatitude``, ``latitude``, ``DateTime``,
``SerialNumber``, ``long`` ...), so most exports work without renaming anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ALIASES: dict[str, tuple[str, ...]] = {
    "machine": ("machine", "machine_id", "serialnumber", "serial_number", "vehicle", "vehicle_id",
                "unit", "unit_id", "device", "device_id", "track_id", "id"),
    "time": ("time", "timestamp", "datetime", "date_time", "gps_time", "utc", "date"),
    "lat": ("lat", "latitude", "gpslatitude", "gps_latitude", "y"),
    "lon": ("lon", "lng", "long", "longitude", "gpslongitude", "gps_longitude", "x"),
    "speed_kmh": ("speed_kmh", "speedgearbox_km_h", "speed_km_h", "speed", "gps_speed", "ground_speed"),
    "fuel_lph": ("fuel_lph", "fuelconsumption_l_h", "fuel_rate", "fuel_l_h", "fuel"),
    "label": ("label", "mode", "type", "class"),
}
REQUIRED = ("time", "lat", "lon")


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum() or ch == "_")


def standardize(df: pd.DataFrame, columns: dict[str, str] | None = None) -> pd.DataFrame:
    """Return a copy with standard column names, parsed times and sorted rows.

    Args:
        df: Raw telemetry table.
        columns: Optional explicit mapping ``{standard_name: your_column}`` that overrides
            the automatic detection, e.g. ``{"lat": "Breite", "lon": "Laenge"}``.
    """
    lookup = {_norm(c): c for c in df.columns}
    mapping: dict[str, str] = {}
    for std, names in ALIASES.items():
        for n in names:
            if _norm(n) in lookup and lookup[_norm(n)] not in mapping.values():
                mapping[std] = lookup[_norm(n)]
                break
    mapping.update(columns or {})
    missing = [c for c in REQUIRED if c not in mapping]
    if missing:
        raise ValueError(f"could not find column(s) for {missing}; found {list(df.columns)}. "
                         "Pass columns={'lat': 'your_lat_column', ...}.")

    out = pd.DataFrame({std: df[col].to_numpy() for std, col in mapping.items()})
    out["machine"] = out["machine"].astype(str) if "machine" in out else "machine-1"
    out["time"] = _parse_time(out["time"], out["machine"])
    for c in ("lat", "lon", "speed_kmh", "fuel_lph"):
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if "label" in out:
        out["label"] = _parse_label(out["label"])
    out = out.dropna(subset=["time", "lat", "lon"])
    out = out[(out["lat"].abs() <= 90) & (out["lon"].abs() <= 180) & ~((out["lat"] == 0) & (out["lon"] == 0))]
    return out.sort_values(["machine", "time"], kind="mergesort").reset_index(drop=True)


def _parse_time(t: pd.Series, machine: pd.Series) -> pd.Series:
    """Parse timestamps; time-of-day only values (``08:15:02``) are unrolled per machine so
    that passing midnight does not reorder the track."""
    if pd.api.types.is_datetime64_any_dtype(t):
        return pd.to_datetime(t)
    s = t.astype(str)
    if s.str.fullmatch(r"\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?").all():
        secs = pd.to_timedelta(s.where(s.str.count(":") == 2, s + ":00")).dt.total_seconds().to_numpy()
        out = np.empty_like(secs)
        for m in pd.unique(machine):
            idx = np.flatnonzero(machine.to_numpy() == m)
            day = np.cumsum(np.r_[0, np.diff(secs[idx]) < -12 * 3600])  # wrapped past midnight
            out[idx] = secs[idx] + day * 86400
        return pd.Timestamp("2000-01-01") + pd.to_timedelta(out, unit="s")
    return pd.to_datetime(s, errors="coerce", format="mixed")


def _parse_label(lbl: pd.Series) -> pd.Series:
    mapping = {"1": "field", "field": "field", "f": "field", "work": "field",
               "0": "road", "road": "road", "r": "road", "transport": "road"}
    return lbl.astype(str).str.strip().str.lower().map(mapping)


def read_telemetry(path: str | Path, columns: dict[str, str] | None = None) -> pd.DataFrame:
    """Read CSV / Excel / Parquet telemetry and :func:`standardize` it."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        raw = pd.read_excel(path)
    elif suffix == ".parquet":
        raw = pd.read_parquet(path)
    else:
        raw = pd.read_csv(path, sep=None, engine="python")
    return standardize(raw, columns)
