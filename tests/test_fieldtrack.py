import numpy as np
import pandas as pd
import pytest

from fieldtrack import (
    ClassifierParams,
    accuracy,
    analyze,
    classify,
    coverage,
    find_fields,
    machine_summary,
    simulate_fleet,
    standardize,
)
from fieldtrack.cli import main
from fieldtrack.geo import densify, haversine_m, to_local_xy


@pytest.fixture(scope="module")
def fleet():
    return simulate_fleet(n_machines=2, fields_per_machine=2, seed=3)


def test_haversine_known_distance():
    # one degree of latitude is ~111.2 km
    assert haversine_m(0, 0, 1, 0) == pytest.approx(111_195, rel=1e-3)


def test_local_xy_matches_haversine():
    lat, lon = np.array([45.0, 45.01]), np.array([19.0, 19.02])
    x, y = to_local_xy(lat, lon)
    flat = np.hypot(np.diff(x), np.diff(y))[0]
    assert flat == pytest.approx(float(haversine_m(lat[0], lon[0], lat[1], lon[1])), rel=1e-3)


def test_densify_spacing_and_gaps():
    x, y = np.array([0.0, 10.0, 1000.0]), np.zeros(3)
    xs, _ = densify(x, y, spacing=1.0, max_gap=100.0)
    assert np.allclose(np.diff(xs[:11]), 1.0)  # first segment filled
    assert xs[-1] == 1000.0 and (np.diff(xs) > 100).sum() == 1  # long gap kept as a jump


def test_coverage_field_vs_road():
    p = ClassifierParams(implement_width_m=3)
    # road: a straight line; field: 20 parallel passes 3 m apart
    road_x, road_y = np.linspace(0, 500, 500), np.zeros(500)
    passes = [np.c_[np.full(100, i * 3.0), np.linspace(0, 200, 100)[:: 1 if i % 2 == 0 else -1]] for i in range(20)]
    f = np.vstack(passes)
    road_cov = coverage(road_x, road_y, p)[50:-50].mean()
    field_cov = coverage(f[:, 0], f[:, 1], p)[500:1500].mean()
    assert road_cov < 0.15 < p.threshold < field_cov


def test_standardize_aliases_and_time_of_day():
    raw = pd.DataFrame({
        "SerialNumber": ["A", "A", "A"],
        "timestamp": ["23:59:58", "00:00:00", "00:00:02"],
        "long": [19.0, 19.0001, 19.0002],
        "GpsLatitude": [45.0, 45.0, 45.0],
        "type": [1, 0, 1],
    })
    s = standardize(raw)
    assert list(s.columns[:4]) == ["machine", "time", "lat", "lon"]
    assert s["time"].is_monotonic_increasing  # midnight wrap handled
    assert s["label"].tolist() == ["field", "road", "field"]
    with pytest.raises(ValueError):
        standardize(pd.DataFrame({"a": [1], "b": [2]}))


def test_classifier_on_synthetic_fleet(fleet):
    pts = classify(standardize(fleet), ClassifierParams(implement_width_m=6))
    assert accuracy(pts) > 0.9
    assert set(pts["mode"]) == {"field", "road"}


def test_fields_and_summaries(fleet):
    pts, machines, fields = analyze(fleet, ClassifierParams(implement_width_m=6))
    assert len(fields) == 4  # 2 machines x 2 fields
    true = np.sort(fleet.attrs["true_fields"]["size_ha"].to_numpy())
    est = np.sort(fields["size_ha"].to_numpy())
    assert np.allclose(est, true, rtol=0.15)  # outline within 15 % of the true rectangle
    assert (fields["worked_ha"] > 0.5 * fields["size_ha"]).all()
    assert machines["fields"].tolist() == [2, 2]
    tot = machines["field_h"] + machines["road_h"]
    assert np.allclose(tot, machines["total_h"])
    assert {"fuel_field_l", "fuel_road_l", "accuracy"} <= set(machines.columns)


def test_summary_skips_data_gaps():
    t = pd.to_datetime(["2024-01-01 08:00", "2024-01-01 08:01", "2024-01-01 12:00", "2024-01-01 12:01"])
    df = pd.DataFrame({"machine": "m", "time": t, "lat": 45.0, "lon": [19.0, 19.001, 19.002, 19.003],
                       "mode": "road", "moving": True, "step_m": [0, 78, 78, 78]})
    m = machine_summary(df)
    assert m.loc["m", "total_h"] == pytest.approx(2 / 60)  # the 4-hour gap is not counted


def test_find_fields_without_field_points():
    df = pd.DataFrame({"lat": [45.0], "lon": [19.0], "mode": ["road"]})
    assert find_fields(df)["field_id"].tolist() == [-1]


def test_param_validation():
    with pytest.raises(ValueError):
        ClassifierParams(implement_width_m=0)
    assert ClassifierParams(implement_width_m=2.5).cell == pytest.approx(2.0)


def test_cli(tmp_path, capsys):
    csv = tmp_path / "fleet.csv"
    assert main(["simulate", "--machines", "1", "--fields", "1", "--out", str(csv)]) == 0
    assert main(["analyze", str(csv), "--width", "6", "--out", str(tmp_path / "res")]) == 0
    assert "fields detected" in capsys.readouterr().out
    assert (tmp_path / "res" / "map.png").exists() and (tmp_path / "res" / "fields.csv").exists()
