"""fieldtrack - split farm-machinery GPS tracks into field work and road transport."""

from .classify import ClassifierParams, accuracy, classify, classify_track, coverage
from .fields import find_fields
from .io import read_telemetry, standardize
from .summary import field_summary, machine_summary
from .synth import simulate_fleet


def analyze(df, params: ClassifierParams | None = None, standardized: bool = False):
    """One-call pipeline: standardise -> classify -> detect fields.

    Returns ``(points, machines, fields)``: the classified points plus the two summary tables.
    """
    params = params or ClassifierParams()
    pts = df if standardized else standardize(df)
    pts = find_fields(classify(pts, params))
    return pts, machine_summary(pts), field_summary(pts, implement_width_m=params.implement_width_m)


__all__ = [
    "ClassifierParams",
    "accuracy",
    "analyze",
    "classify",
    "classify_track",
    "coverage",
    "field_summary",
    "find_fields",
    "machine_summary",
    "read_telemetry",
    "simulate_fleet",
    "standardize",
]
__version__ = "1.0.0"
