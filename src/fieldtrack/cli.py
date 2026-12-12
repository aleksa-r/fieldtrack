"""Command line interface.

    fieldtrack analyze telemetry.csv --out results/
    fieldtrack simulate --machines 5 --out fleet.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import ClassifierParams, analyze, read_telemetry, simulate_fleet


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fieldtrack",
                                description="Split farm-machinery GPS tracks into field work and road transport.")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="classify a telemetry file and summarise it")
    a.add_argument("file", help="CSV / Excel / Parquet with time, latitude, longitude (+ machine id)")
    a.add_argument("--out", help="folder for points.csv, machines.csv, fields.csv and map.png")
    a.add_argument("--threshold", type=float, default=ClassifierParams.threshold,
                   help="coverage threshold for field work (default %(default)s)")
    a.add_argument("--width", type=float, default=ClassifierParams.implement_width_m,
                   help="implement working width in metres (default %(default)s)")

    s = sub.add_parser("simulate", help="write a synthetic fleet with ground-truth labels")
    s.add_argument("--machines", type=int, default=3)
    s.add_argument("--fields", type=int, default=3, help="fields per machine")
    s.add_argument("--interval", type=float, default=5.0, help="seconds between GPS fixes")
    s.add_argument("--width", type=float, default=6.0, help="implement width / pass spacing in m")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="synthetic_fleet.csv")
    args = p.parse_args(argv)

    if args.cmd == "simulate":
        df = simulate_fleet(args.machines, args.fields, args.interval, seed=args.seed,
                           implement_width_m=args.width)
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df):,} rows to {args.out}")
        return 0

    params = ClassifierParams(implement_width_m=args.width, threshold=args.threshold)
    pts, machines, fields = analyze(read_telemetry(args.file), params, standardized=True)
    print("Per machine (hours, km):")
    print(machines.round(2).to_string())
    print(f"\n{len(fields)} fields detected")
    if len(fields):
        print(fields[["field_id", "size_ha", "worked_ha", "hours", "machines"]].round(2).to_string(index=False))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        pts.drop(columns=["x", "y"]).to_csv(out / "points.csv", index=False)
        machines.to_csv(out / "machines.csv")
        fields.to_csv(out / "fields.csv", index=False)
        from .plotting import plot_map

        plot_map(pts, title=Path(args.file).name).savefig(out / "map.png", dpi=120)
        print(f"\nsaved results to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
