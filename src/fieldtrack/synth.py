"""Synthetic fleet telemetry with ground-truth labels (for demos, tests and the web app).

Each machine leaves a farmyard, drives along roads to a few rectangular fields, works each
one in back-and-forth passes (with headland turns and short unloading stops), and drives
back. Output columns mirror typical telematics exports (``SerialNumber``, ``DateTime``,
``GpsLatitude``, ``GpsLongitude``, ``SpeedGearbox_km_h``, ``FuelConsumption_l_h``) plus the
true ``label``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .geo import EARTH_RADIUS_M


def _drive(p0, p1, speed_kmh, dt, rng, jitter=0.0):
    """Points from p0 to p1 at roughly constant speed."""
    dist = float(np.hypot(*(np.asarray(p1) - p0)))
    step = speed_kmh / 3.6 * dt
    n = max(2, int(dist / step))
    f = np.linspace(0, 1, n)[1:]
    pts = np.asarray(p0) + f[:, None] * (np.asarray(p1) - np.asarray(p0))
    if jitter:
        pts += rng.normal(0, jitter, pts.shape)
    return pts


def _field_passes(origin, width, height, angle, swath, speed, dt, rng):
    """Boustrophedon passes over a rotated rectangle; returns (points, stop_flags)."""
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    pts, stops = [], []
    xs = np.arange(swath / 2, width, swath)
    for k, xpos in enumerate(xs):
        a, b = (0.0, height) if k % 2 == 0 else (height, 0.0)
        line = _drive((xpos, a), (xpos, b), speed * rng.uniform(0.9, 1.1), dt, rng)
        pts.append(line)
        stops.append(np.zeros(len(line), bool))
        if k % 6 == 5:  # unloading stop of ~1-3 min
            n = int(rng.uniform(60, 180) / dt)
            pts.append(np.repeat(line[-1:], n, axis=0))
            stops.append(np.ones(n, bool))
    local = np.vstack(pts)
    return local @ rot.T + origin, np.concatenate(stops)


def simulate_fleet(
    n_machines: int = 3,
    fields_per_machine: int = 3,
    dt_s: float = 5.0,
    gps_noise_m: float = 1.0,
    seed: int = 0,
    center: tuple[float, float] = (45.2671, 19.8335),
    start: str = "2024-07-15 06:00",
    implement_width_m: float = 6.0,
) -> pd.DataFrame:
    """Simulate a day of work for a small fleet.

    ``center`` is the (lat, lon) of the farmyard; ``implement_width_m`` the spacing of passes.
    The true field sizes are returned in ``df.attrs["true_fields"]``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    true_fields = []
    for m in range(n_machines):
        yard = rng.normal(0, 200, 2)
        pos = yard.copy()
        segs: list[tuple[np.ndarray, str, np.ndarray]] = []
        for _ in range(fields_per_machine):
            corner = rng.uniform(-4000, 4000, 2)
            w, h = rng.uniform(150, 400), rng.uniform(200, 600)
            ang = rng.uniform(0, np.pi)
            true_fields.append({"machine": f"T{m + 1:03d}", "size_ha": w * h / 1e4})
            # road: L-shaped route along the grid of country roads
            via = np.array([corner[0], pos[1]])
            for a, b in ((pos, via), (via, corner)):
                road = _drive(a, b, rng.uniform(18, 30), dt_s, rng)
                segs.append((road, "road", np.zeros(len(road), bool)))
            field, stops = _field_passes(corner, w, h, ang, swath=implement_width_m * rng.uniform(0.95, 1.05),
                                         speed=rng.uniform(5, 9), dt=dt_s, rng=rng)
            segs.append((field, "field", stops))
            pos = field[-1]
            wait = int(rng.uniform(5, 20) * 60 / dt_s)  # break at the field edge, on the road
            segs.append((np.repeat(pos[None], wait, axis=0), "road", np.ones(wait, bool)))
        for a, b in ((pos, np.array([yard[0], pos[1]])), (np.array([yard[0], pos[1]]), yard)):
            road = _drive(a, b, rng.uniform(18, 30), dt_s, rng)
            segs.append((road, "road", np.zeros(len(road), bool)))

        xy = np.vstack([s[0] for s in segs]) + rng.normal(0, gps_noise_m, (sum(len(s[0]) for s in segs), 2))
        label = np.concatenate([[s[1]] * len(s[0]) for s in segs])
        stopped = np.concatenate([s[2] for s in segs])
        t = pd.Timestamp(start) + pd.to_timedelta(np.arange(len(xy)) * dt_s, unit="s")
        step = np.r_[0, np.hypot(*np.diff(xy, axis=0).T)]
        speed = np.where(stopped, 0.0, step / dt_s * 3.6)
        fuel = np.where(stopped, 3.0, np.where(label == "field", 28.0, 14.0)) * rng.uniform(0.9, 1.1, len(xy))
        lat = center[0] + np.degrees(xy[:, 1] / EARTH_RADIUS_M)
        lon = center[1] + np.degrees(xy[:, 0] / (EARTH_RADIUS_M * np.cos(np.radians(center[0]))))
        rows.append(pd.DataFrame({
            "SerialNumber": f"T{m + 1:03d}", "DateTime": t, "GpsLatitude": lat, "GpsLongitude": lon,
            "SpeedGearbox_km_h": speed.round(1), "FuelConsumption_l_h": fuel.round(1), "label": label,
        }))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["true_fields"] = pd.DataFrame(true_fields)
    return out
