"""End-to-end demo on a simulated fleet (offline).  Run:  python examples/demo.py [telemetry.csv]

Answers the two classic telematics questions:
1. What share of operating time is field work vs. transport?
2. How many fields were worked, and how big are they?
Charts and tables are written to demo_output/.
"""

import sys
from pathlib import Path

from fieldtrack import ClassifierParams, analyze, read_telemetry, simulate_fleet
from fieldtrack.plotting import plot_hexbin, plot_map, plot_time_split

out = Path("demo_output")
out.mkdir(exist_ok=True)

if len(sys.argv) > 1:
    data, width = read_telemetry(sys.argv[1]), 3.0
else:
    width = 6.0
    raw = simulate_fleet(n_machines=3, fields_per_machine=3, implement_width_m=width, seed=0)
    raw.to_csv(out / "synthetic_fleet.csv", index=False)
    data = raw
    print(f"Simulated {raw['SerialNumber'].nunique()} machines, {len(raw):,} GPS fixes")

points, machines, fields = analyze(data, ClassifierParams(implement_width_m=width))

print("\n1) Time split per machine")
print(machines[["total_h", "field_h", "road_h", "idle_h", "field_share", "fields"]].round(2).to_string())
print("\n2) Fields")
print(fields[["field_id", "size_ha", "worked_ha", "hours", "machines"]].round(2).to_string(index=False))
if "accuracy" in machines:
    print(f"\nAgreement with ground-truth labels: {(points['mode'] == points['label']).mean():.1%}")

plot_map(points, title="Field work (green) vs road transport (orange)").savefig(out / "map.png", dpi=120)
plot_time_split(machines).savefig(out / "time_split.png", dpi=120)
if "fuel_lph" in points:
    plot_hexbin(points, "fuel_lph", title="Mean fuel rate (l/h)").savefig(out / "fuel_heatmap.png", dpi=120)
machines.to_csv(out / "machines.csv")
fields.to_csv(out / "fields.csv", index=False)
print(f"\nSaved charts and tables to {out}/")
