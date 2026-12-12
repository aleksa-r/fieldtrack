# 🚜 FieldTrack

[![CI](https://github.com/aleksa-r/tractors-telemetry-playground/actions/workflows/ci.yml/badge.svg)](https://github.com/aleksa-r/tractors-telemetry-playground/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fieldtrack.streamlit.app)

**How much of a tractor's day is real field work, and how much is driving between fields?**
FieldTrack answers that from plain GPS telemetry. It splits every track into *field work*
and *road transport*, finds the individual fields that were worked, measures them, and
summarises hours, kilometres and fuel per machine.

* No map services, API keys or reverse geocoding: it works offline from latitude / longitude / time.
* **97 % accurate** on a public benchmark of 90 labelled harvester tracks (1 million GPS points).
* Web app for non-programmers, CLI, and a small Python API.

**▶ Try it online, no installation: [fieldtrack.streamlit.app](https://fieldtrack.streamlit.app)**

![Web app](docs/app_screenshot.png)

## Quick start

```bash
git clone https://github.com/aleksa-r/tractors-telemetry-playground.git
cd tractors-telemetry-playground
pip install -e ".[app]"              # or: conda env create -f environment.yml
streamlit run app/streamlit_app.py   # web app: upload a CSV or try the example fleet
python examples/demo.py              # offline demo on a simulated fleet -> demo_output/
```

### Your data

Any CSV / Excel / Parquet with a **time**, **latitude** and **longitude** column works.
Optional columns: machine id, speed, fuel rate. Common telematics names
(`DateTime`, `GpsLatitude`, `GpsLongitude`, `SerialNumber`, `SpeedGearbox_km_h`,
`FuelConsumption_l_h`, `lat`, `long`, `timestamp`, ...) are recognised automatically. Anything
else can be mapped in the app or with `standardize(df, columns={...})`.

### Command line

```bash
fieldtrack analyze telemetry.csv --width 6 --out results/   # points, machines, fields, map.png
fieldtrack simulate --machines 5 --out fleet.csv            # synthetic data with true labels
```

### Python

```python
from fieldtrack import ClassifierParams, analyze, read_telemetry

points, machines, fields = analyze(read_telemetry("telemetry.csv"),
                                   ClassifierParams(implement_width_m=6))
print(machines[["total_h", "field_h", "road_h", "field_share", "fields"]])
print(fields[["field_id", "size_ha", "worked_ha", "hours"]])
```

`implement_width_m` is the working width of the implement (combine header, plough, seeder,
sprayer boom). It is the one setting that matters: it sets the scale at which the tool judges
whether an area is being covered.

## How it works

**Fields are covered in two dimensions, roads in one.** A machine working a field drives
pass after pass next to each other, so the area around any GPS fix is densely "painted"
by its own track. On a road the track is a thin line, and a parked machine is a dot.

1. Each machine's track is projected to metres and **densified** (points every half grid cell),
   so results don't depend on the GPS sampling rate.
2. The track is rasterised onto a grid scaled to the implement (cell = 0.8 × width).
3. For every fix, **coverage** is the share of painted cells in a ±8.4 × width window,
   computed in O(1) per point with a summed-area table. Coverage > 0.25 means field work.
4. A 60-second centred **majority vote** removes isolated flips.
5. Field-work points are grouped into **fields** (connected components after bridging the gaps
   between passes). Each field gets a size (convex-hull outline) and a worked area (distance
   driven while working × width).

Classifying a million GPS points takes about 1.5 s on a 2-core machine.

## Results on public data

Benchmark: the **Field-road mode mining** dataset
([AgriMachineryBigData](https://github.com/AgriMachineryBigData/Field-road_mode_mining)).
It has 100 harvester trajectories from Shandong, China, sampled every 2 s, with every point
labelled field or road. 90 tracks extract cleanly (1,046,608 points, 75.9 % field). The rule's
parameters were tuned on this data with **5-fold cross-validation grouped by track**, so every
score below is on machines the method never saw while tuning.

| method | accuracy |
|---|---|
| majority class ("always field") | 76.1 % |
| speed band (slow but moving = field), best band per fold | 85.1 % |
| **FieldTrack coverage rule** | **97.3 %** |
| gradient boosting on 6 features (coverage ×3, speed, mean speed, turning) | 97.3 % |

One transparent threshold matches a machine-learning model, and needs no training or
model file. Parked machines are the main failure of speed-based rules: 69 % of the
"road" points in this dataset are machines standing still off-field.

**Sampling rate.** Many telematics units log far less often than every 2 s. Thinning the
benchmark tracks with the package defaults:

| one fix every | 2 s | 10 s | 30 s | 60 s |
|---|---|---|---|---|
| accuracy | 97.5 % | 97.2 % | 96.4 % | 92.5 % |

![Real track](docs/real_track.png)

Remaining errors sit mostly where a road runs right along a field edge, as above.

Reproduce everything with:

```bash
pip install -e ".[benchmark]"    # plus `unar` or `unrar` on the system to open the RAR archive
python examples/benchmark_real_data.py
```

**Synthetic fleet** (`simulate_fleet`, used by the demo, tests and app): 3 machines, 9 fields.
All fields are found, estimated field sizes are within ~3 % of the true rectangles, and
94.8 % of points agree with the true labels.

<p align="center"><img src="docs/map.png" width="49%"> <img src="docs/fuel_heatmap.png" width="49%"></p>

## Data

| dataset | used for | source / licence |
|---|---|---|
| Field-road mode mining (90 harvester tracks) | tuning and evaluating the classifier | [github.com/AgriMachineryBigData/Field-road_mode_mining](https://github.com/AgriMachineryBigData/Field-road_mode_mining). Downloaded on demand by `fieldtrack.datasets.download_field_road_benchmark()`, **not redistributed**. See upstream for terms. |
| simulated fleet | demo, tests, web-app example | generated by `fieldtrack.simulate_fleet()` (yours to use freely) |

## Project layout

```
src/fieldtrack/
    io.py         reading files, column detection, time parsing (incl. time-of-day only data)
    geo.py        haversine, local metric projection, track densification
    classify.py   coverage feature and field/road classification
    fields.py     field detection and outline areas
    summary.py    per-machine and per-field summaries (hours, km, fuel)
    synth.py      synthetic fleet with ground truth
    datasets.py   public benchmark downloader
    plotting.py   maps, heat maps, time-split charts
    cli.py        `fieldtrack` command
app/streamlit_app.py      web app (map, machines, fields, heat maps, CSV downloads)
examples/                 demo.py, benchmark_real_data.py
tests/                    unit tests incl. geometry checks, field-size accuracy and a headless app test
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest
```

## Background

This project started as an analysis notebook that estimated the field/transport ratio by
reverse-geocoding every GPS point through OpenStreetMap's Nominatim service: a point was
"transport" if the returned address contained a road. That was slow (one web request per
point), rate-limited, and dependent on how well roads are mapped. It also mislabels parked
machines. The geometry-based approach here replaces it and was validated on public labelled data.

## License

[MIT](LICENSE)
