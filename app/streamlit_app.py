"""FieldTrack web app - run with:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fieldtrack import ClassifierParams, analyze, simulate_fleet, standardize  # noqa: E402
from fieldtrack.plotting import MODE_COLORS, plot_hexbin, plot_time_split  # noqa: E402

st.set_page_config(page_title="FieldTrack", page_icon="🚜", layout="wide")
st.title("🚜 FieldTrack")
st.write(
    "Upload GPS telemetry from tractors, combines or other farm machines and see **how much time "
    "each machine spends working fields vs. driving on roads**, which fields were worked and how big "
    "they are. No coding, no map API keys; your file stays on this page."
)


@st.cache_data(show_spinner=False)
def _example(width: float) -> pd.DataFrame:
    return simulate_fleet(n_machines=3, fields_per_machine=3, implement_width_m=width, seed=0)


@st.cache_data(show_spinner=False)
def _read(data: bytes, name: str) -> pd.DataFrame:
    import io

    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data), sep=None, engine="python")


@st.cache_data(show_spinner=False)
def _analyze(df: pd.DataFrame, width: float, threshold: float):
    return analyze(df, ClassifierParams(implement_width_m=width, threshold=threshold), standardized=True)


with st.sidebar:
    st.header("Data")
    source = st.radio("Telemetry", ["Example fleet (simulated)", "Upload my file"])
    upload = None
    if source == "Upload my file":
        upload = st.file_uploader("CSV or Excel with time, latitude and longitude", type=["csv", "xlsx", "txt"])
        st.caption("Optional columns: machine / serial number, speed, fuel rate. "
                   "Common names such as `GpsLatitude`, `DateTime`, `SerialNumber` are recognised.")
    st.header("Machine")
    width = st.slider("Implement working width (m)", 1.5, 36.0, 6.0 if upload is None else 3.0, 0.5,
                      help="Cutting width of the combine or width of the plough / seeder / sprayer. "
                           "Sets the scale at which 'covering an area' is judged.")
    with st.expander("Advanced"):
        threshold = st.slider("Coverage threshold", 0.05, 0.6, ClassifierParams.threshold, 0.01,
                              help="Higher = stricter about what counts as field work.")

if source == "Upload my file":
    if upload is None:
        st.info("Upload a file in the sidebar, or switch to the example fleet.")
        st.stop()
    raw = _read(upload.getvalue(), upload.name)
    try:
        data = standardize(raw)
    except ValueError:
        st.warning("Couldn't recognise the columns automatically; please map them:")
        cols = list(raw.columns)
        c1, c2, c3, c4 = st.columns(4)
        mapping = {
            "time": c1.selectbox("Time", cols),
            "lat": c2.selectbox("Latitude", cols),
            "lon": c3.selectbox("Longitude", cols),
        }
        machine = c4.selectbox("Machine (optional)", ["-"] + cols)
        if machine != "-":
            mapping["machine"] = machine
        data = standardize(raw, mapping)
else:
    data = standardize(_example(width))
    st.caption("Example: three machines, one simulated harvest day near Novi Sad, with ground-truth labels.")

with st.spinner("Analysing tracks..."):
    pts, machines, fields = _analyze(data, width, threshold)

k = st.columns(5)
k[0].metric("Machines", f"{pts['machine'].nunique()}")
k[1].metric("Operating hours", f"{machines['total_h'].sum():.1f} h")
k[2].metric("Field work share", f"{machines['field_h'].sum() / max(machines['total_h'].sum(), 1e-9):.0%}")
k[3].metric("Fields worked", f"{len(fields)}")
k[4].metric("Field area", f"{fields['size_ha'].sum():.1f} ha",
            help="Sum of field outlines (convex hulls). Worked area per field is in the Fields tab.")
if "accuracy" in machines:
    st.success(f"Ground-truth labels found: classification agrees on **{(pts['mode'] == pts['label']).mean():.1%}** "
               "of points.")

tab_map, tab_mach, tab_fields, tab_heat = st.tabs(["🗺️ Map", "🚜 Machines", "🌾 Fields", "🔥 Heat maps"])

with tab_map:
    show = pts.sample(min(len(pts), 40_000), random_state=0) if len(pts) > 40_000 else pts
    show = show.assign(color=show["mode"].map(MODE_COLORS))
    st.map(show, latitude="lat", longitude="lon", color="color", size=4)
    st.caption("🟢 field work   🟠 road / transport")

with tab_mach:
    st.pyplot(plot_time_split(machines), use_container_width=False)
    st.dataframe(machines.round(2), use_container_width=True)

with tab_fields:
    if fields.empty:
        st.info("No fields detected. Check the implement width.")
    else:
        rounded = fields.round({"size_ha": 2, "worked_ha": 2, "hours": 2, "lat": 5, "lon": 5})
        st.dataframe(rounded, use_container_width=True, hide_index=True)

with tab_heat:
    numeric = [c for c in ("speed_kmh", "gps_speed_kmh", "fuel_lph", "coverage") if c in pts]
    value = st.selectbox("Colour by", numeric)
    st.pyplot(plot_hexbin(pts, value), use_container_width=False)

st.subheader("Download results")
d1, d2, d3 = st.columns(3)
d1.download_button("Points with labels (CSV)", pts.drop(columns=["x", "y"]).to_csv(index=False),
                   "points.csv", "text/csv", use_container_width=True)
d2.download_button("Per-machine summary (CSV)", machines.to_csv(), "machines.csv", "text/csv",
                   use_container_width=True)
d3.download_button("Fields (CSV)", fields.to_csv(index=False), "fields.csv", "text/csv",
                   use_container_width=True)

with st.expander("How does it work?"):
    st.markdown(
        """
        **Fields are covered in two dimensions, roads in one.** While working a field the machine drives
        pass after pass next to each other, so the area around any point is densely "painted" by its
        track. On a road the track is a thin line; when parked it is a dot.

        For every GPS point FieldTrack measures this *coverage* on a grid scaled to the implement width.
        High coverage means field work. A one-minute majority vote removes isolated flips, and connected
        patches of field work become fields, whose worked area is measured from the painted grid.

        On 90 labelled harvester tracks (1 million points) from a public dataset this simple rule is
        **97 % accurate**, as good as a machine-learning model and far better than speed-based rules (85 %).
        """
    )
