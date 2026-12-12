"""Maps and charts of classified telemetry (matplotlib)."""

from __future__ import annotations

import numpy as np
import pandas as pd

MODE_COLORS = {"field": "#3b8e3b", "road": "#d08770"}


def plot_map(df: pd.DataFrame, ax=None, title: str = "", show_fields: bool = True):
    """Track points coloured by mode, with field ids at field centres."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    for mode, color in MODE_COLORS.items():
        d = df[df["mode"] == mode]
        ax.scatter(d["lon"], d["lat"], s=1.5, c=color, label=mode, rasterized=True, lw=0)
    if show_fields and "field_id" in df:
        centres = df[df["field_id"] > 0].groupby("field_id")[["lon", "lat"]].mean()
        for fid, row in centres.iterrows():
            ax.annotate(str(fid), (row["lon"], row["lat"]), ha="center", va="center", fontsize=9,
                        weight="bold", bbox={"boxstyle": "circle", "fc": "white", "ec": "#3b8e3b"})
    ax.set_aspect(1 / np.cos(np.radians(df["lat"].mean())))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.legend(markerscale=8, frameon=True, loc="best")
    ax.set_title(title, loc="left")
    ax.ticklabel_format(useOffset=False)
    ax.figure.tight_layout()
    return ax.figure


def plot_hexbin(df: pd.DataFrame, value: str, ax=None, gridsize: int = 80, title: str | None = None):
    """Spatial heat map of any numeric column (e.g. fuel rate, speed, coverage)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    hb = ax.hexbin(df["lon"], df["lat"], C=df[value], gridsize=gridsize, cmap="viridis",
                   reduce_C_function=np.mean, mincnt=1)
    ax.figure.colorbar(hb, ax=ax, label=value, shrink=0.8)
    ax.set_aspect(1 / np.cos(np.radians(df["lat"].mean())))
    ax.set_title(title or f"mean {value}", loc="left")
    ax.ticklabel_format(useOffset=False)
    ax.figure.tight_layout()
    return ax.figure


def plot_time_split(machines: pd.DataFrame, ax=None):
    """Stacked bars of field vs. road hours per machine."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(2.5, 0.45 * len(machines))))
    m = machines.sort_values("total_h")
    ax.barh(m.index, m["field_h"], color=MODE_COLORS["field"], label="field work")
    ax.barh(m.index, m["road_h"], left=m["field_h"], color=MODE_COLORS["road"], label="road / transport")
    for i, (_, r) in enumerate(m.iterrows()):
        ax.text(r["total_h"], i, f"  {r['field_share']:.0%} field", va="center", fontsize=8)
    ax.set_xlabel("hours")
    ax.set_xlim(0, m["total_h"].max() * 1.18)  # room for the share labels
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.tight_layout()
    return ax.figure
