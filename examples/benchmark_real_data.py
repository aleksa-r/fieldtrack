"""Benchmark on the public *Field-road mode mining* harvester dataset (behind the README tables).

    pip install -e ".[benchmark]"        # rarfile, openpyxl, scikit-learn
    python examples/benchmark_real_data.py              # downloads ~19 MB on first run
    python examples/benchmark_real_data.py data.parquet # or use an already standardised copy

Everything is evaluated with 5-fold cross-validation **grouped by track**: parameters are
chosen on some machines' tracks and scored on other machines' tracks.

1. Speed band (classic heuristic: field work = slow but moving).
2. Coverage rule (this package).
3. Gradient boosting on six features (coverage at three scales, speed, mean speed, turning).
4. Robustness of the coverage rule when GPS fixes arrive every 10 / 30 / 60 s instead of 2 s.
"""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from fieldtrack import ClassifierParams, coverage
from fieldtrack.classify import _moving_vote
from fieldtrack.geo import to_local_xy

THRESHOLDS = np.round(np.arange(0.10, 0.41, 0.025), 3)
WINDOWS_M = (15.0, 21.0, 31.0)
SMOOTH_S = (0.0, 30.0, 60.0, 120.0)


def load(argv) -> pd.DataFrame:
    if len(argv) > 1:
        return pd.read_parquet(argv[1])
    from fieldtrack.datasets import download_field_road_benchmark

    return download_field_road_benchmark()


def track_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-point features used by the baselines and the ML comparison."""
    parts = []
    for _, g in df.groupby("machine", sort=False):
        x, y = to_local_xy(g["lat"].to_numpy(), g["lon"].to_numpy())
        dt = g["time"].diff().dt.total_seconds().fillna(0).to_numpy()
        step = np.r_[0, np.hypot(np.diff(x), np.diff(y))]
        v = np.where(dt > 0, step / np.maximum(dt, 1e-9) * 3.6, 0)
        heading = np.arctan2(np.r_[0, np.diff(y)], np.r_[0, np.diff(x)])
        turn = np.abs(np.angle(np.exp(1j * np.diff(heading, prepend=heading[0]))))
        turn[step < 0.5] = 0
        f = pd.DataFrame(index=g.index)
        f["speed"] = pd.Series(v).rolling(15, center=True, min_periods=1).median().to_numpy()
        f["speed_mean"] = pd.Series(v).rolling(61, center=True, min_periods=1).mean().to_numpy()
        f["turn"] = pd.Series(turn).rolling(31, center=True, min_periods=1).mean().to_numpy()
        for w in WINDOWS_M:
            f[f"cov_{int(w)}"] = coverage(x, y, ClassifierParams(cell_m=2.0, window_m=w))
        parts.append(f)
    return df.join(pd.concat(parts))


def smooth(df: pd.DataFrame, flag: np.ndarray, seconds: float) -> np.ndarray:
    out = np.empty(len(df), bool)
    pos = 0
    for _, g in df.groupby("machine", sort=False):
        n = len(g)
        out[pos:pos + n] = _moving_vote(flag[pos:pos + n], g["time"], seconds)
        pos += n
    return out


def folds(df: pd.DataFrame, k: int = 5):
    tracks = np.array(sorted(df["machine"].unique()))
    rng = np.random.default_rng(0)
    rng.shuffle(tracks)
    for part in np.array_split(tracks, k):
        test = df["machine"].isin(part).to_numpy()
        yield ~test, test


def acc(y_true, pred) -> float:
    return float((y_true == pred).mean())


def main(argv) -> None:
    df = load(argv)
    df = df.sort_values(["machine", "time"], kind="mergesort").reset_index(drop=True)
    print(f"{df['machine'].nunique()} tracks, {len(df):,} points, "
          f"{(df['label'] == 'field').mean():.1%} labelled field\n")
    f = track_features(df)
    y = (f["label"] == "field").to_numpy()

    scores: dict[str, list[float]] = {"majority class": [], "speed band": [], "coverage rule": []}
    chosen = []
    for tr, te in folds(f):
        scores["majority class"].append(acc(y[te], np.full(te.sum(), y[tr].mean() > 0.5)))
        bands = [(lo, hi) for lo in (0.3, 0.5, 1, 2) for hi in (8, 10, 12, 15)]
        lo, hi = max(bands, key=lambda b: acc(y[tr], (f["speed"][tr] > b[0]) & (f["speed"][tr] < b[1])))
        scores["speed band"].append(acc(y[te], (f["speed"][te] > lo) & (f["speed"][te] < hi)))

        ftr, fte = f[tr], f[te]
        best = max(
            ((w, t) for w in WINDOWS_M for t in THRESHOLDS),
            key=lambda wt: acc(y[tr], ftr[f"cov_{int(wt[0])}"].to_numpy() > wt[1]),
        )
        w, t = best
        s = max(SMOOTH_S, key=lambda s: acc(y[tr], smooth(ftr, ftr[f"cov_{int(w)}"].to_numpy() > t, s)))
        chosen.append((float(w), float(t), float(s)))
        scores["coverage rule"].append(acc(y[te], smooth(fte, fte[f"cov_{int(w)}"].to_numpy() > t, s)))

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier

        cols = ["speed", "speed_mean", "turn"] + [f"cov_{int(w)}" for w in WINDOWS_M]
        scores["gradient boosting (6 features)"] = []
        for tr, te in folds(f):
            clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(f.loc[tr, cols], y[tr])
            scores["gradient boosting (6 features)"].append(acc(y[te], clf.predict(f.loc[te, cols])))
    except ImportError:
        print("(scikit-learn not installed: skipping the gradient-boosting comparison)")

    print("Accuracy, 5-fold cross-validation grouped by track")
    for name, v in scores.items():
        print(f"  {name:32s} {np.mean(v):.1%}  (folds: {', '.join(f'{x:.3f}' for x in v)})")
    print("  coverage parameters chosen per fold (window m, threshold, smoothing s):", chosen)

    # robustness to sparser GPS sampling, using the package defaults
    print("\nCoverage rule with package defaults at lower sampling rates")
    from fieldtrack import classify

    for every in (1, 5, 15, 30):  # source is 2 s -> 2, 10, 30, 60 s
        sub = df[df.groupby("machine").cumcount() % every == 0]
        p = ClassifierParams()
        p = replace(p, smooth_s=max(p.smooth_s, 4 * 2 * every))
        pred = classify(sub, p)
        print(f"  one fix every {2 * every:>2d} s: accuracy {acc(pred['label'], pred['mode']):.1%} "
              f"({len(sub):,} points)")


if __name__ == "__main__":
    main(sys.argv)
