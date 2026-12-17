"""Explore historical component memberships. No event labels or crisis forecasts."""
import os
import sys
import subprocess
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import altair as alt
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PIPELINE_PATH = BASE_DIR / "pipeline.py"
DATA_PATH = BASE_DIR.parent / "data" / "gmm_predictions_dashboard.csv"


if not DATA_PATH.exists(): #runs pipeline on load
    st.warning("Data not found — running pipeline automatically.")
    subprocess.run([sys.executable, str(BASE_DIR / "pipeline.py")], check=True)

# ------------------------------
# RUN PIPELINE ON DEMAND
# ------------------------------
st.sidebar.subheader("⚙ Data Generation")

if st.sidebar.button("Run Full Pipeline (Refresh Data)"):
    with st.spinner("Running pipeline... generating model outputs..."):
        subprocess.run([sys.executable, str(PIPELINE_PATH)], check=True)
    st.success("Pipeline complete — data refreshed! Please reload the dashboard.")


# ------------------------------------
# 1. LOAD DATA
# ------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df

df = load_data()

DISPLAY = {"crisis_prob":"component_2_membership", "risk_level":"score_band", "crisis_prob_smooth":"smoothed_membership"}
st.title("Economic stress explorer")
with st.expander("What do these scores mean?"):
    st.write("The four groups are learned from historical data. Group numbers have no built-in severity order and can change after refitting. Missing inputs were filled. Compare dated observations and check the underlying indicators before drawing conclusions.")
    st.write("A separate two-indicator monthly check matched 283 of 899 future cluster labels with a forest, versus 300 for the most frequent training label. Neither measures actual crisis events.")
st.caption("Historical data • Scores show membership in mixture component 2. Colors are exploratory thresholds, not calibrated crisis forecasts.")

# ------------------------------------
# 2. SIDEBAR FILTERS
# ------------------------------------
st.sidebar.header("Filters")
countries = df["country"].unique()
selected_countries = st.sidebar.multiselect("Select countries", countries, default=countries[:4])

risk_filter = st.sidebar.radio(
    "Filter by score band",
    ["ALL", "GREEN", "YELLOW", "RED"]
)

df_filtered = df[df["country"].isin(selected_countries)]
if risk_filter != "ALL":
    df_filtered = df_filtered[df_filtered["risk_level"] == risk_filter]

st.sidebar.button("Reload dashboard", on_click=lambda: st.rerun())

# ------------------------------------
# 3. HIGHEST CURRENT RISK (Insight)
# ------------------------------------
latest_data = df.dropna(subset=["date"]).sort_values("date").groupby("country").tail(1)
st.subheader("Ten highest scores among latest dated observations · dates vary")
st.dataframe(
    latest_data.sort_values("crisis_prob", ascending=False)[
        ["country", "date", "crisis_prob", "risk_level"]
    ].head(10).rename(columns=DISPLAY)
)

# ------------------------------------
# 4. DATA TABLE
# ------------------------------------
st.subheader("Filtered Observations")
st.dataframe(
    df_filtered[
        ["country", "date", "crisis_prob", "regime", "risk_level"]
    ].sort_values(["country", "date"], ascending=[True, False]).head(25).rename(columns=DISPLAY)
)

# ------------------------------------
# 5. TREND PLOT (RAW vs SMOOTHED)
# ------------------------------------
st.subheader("Component 2 membership Over Time")

country_sel = st.selectbox("Select country for trend plot", countries)
subset = df[df["country"] == country_sel].copy()

# Select visualization type
plot_type = st.radio(
    "Choose component score visualization",
    ["Raw (original)", "Smoothed (6-month rolling mean)"]
)

fig, ax = plt.subplots(figsize=(8, 4))

if plot_type == "Raw (original)":
    ax.plot(subset["date"], subset["crisis_prob"], marker="o")
    ax.set_title(f"Component 2 membership Trend (Raw): {country_sel}")
else:
    if "crisis_prob_smooth" in subset.columns:
        ax.plot(subset["date"], subset["crisis_prob_smooth"], marker="o")
        ax.set_title(f"Component 2 membership Trend (Smoothed): {country_sel}")
    else:
        st.warning("Smoothed values not found. Run train_model.py again.")
        ax.plot(subset["date"], subset["crisis_prob"], marker="o")

ax.set_xlabel("Date")
ax.set_ylabel("Component 2 membership")
plt.xticks(rotation=45)
st.pyplot(fig)

# -------------------------------
# 6. TRAFFIC LIGHT VIEW
# -------------------------------
st.subheader("Highest membership band by year")

df["year"] = df["date"].dt.year

severity_map = {"GREEN": 0, "YELLOW": 1, "RED": 2}
inv_map      = {0: "GREEN", 1: "YELLOW", 2: "RED"}
df["severity"] = df["risk_level"].map(severity_map)

# Choose worst value (max severity) per year
year_severity = (
    df.groupby(["country", "year"])["severity"]
      .max()
      .unstack()
)

# Convert to numeric matrix
heatmap_data = np.ma.masked_invalid(year_severity.to_numpy(dtype=float))

# CUSTOM COLOR PALETTE (exact match)
from matplotlib.colors import ListedColormap
cmap = ListedColormap(["#2ecc71", "#f1c40f", "#e74c3c"])  # green, yellow, red

# Create figure
fig, ax = plt.subplots(figsize=(14, 7))
cmap.set_bad("#cccccc")
st.caption("Gray cells have no dated observation. Colors show the highest band observed that year, not an event count.")
im = ax.imshow(heatmap_data, cmap=cmap, vmin=0, vmax=2, aspect="equal")  # square cells

# Axis fix
ax.set_yticks(range(len(year_severity.index)))
ax.set_yticklabels(year_severity.index)

ax.set_xticks(range(len(year_severity.columns)))
ax.set_xticklabels(year_severity.columns.astype(int), rotation=45)

# Add thin gridlines to define cells
ax.set_xticks(np.arange(-.5, len(year_severity.columns), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(year_severity.index), 1), minor=True)
ax.grid(which="minor", color='gray', linestyle='-', linewidth=0.3)

# Legend
cbar = plt.colorbar(im, ticks=[0, 1, 2])
cbar.ax.set_yticklabels(["GREEN", "YELLOW", "RED"])

# Titles
plt.title("Score bands by country and year (traffic light view)")
plt.xlabel("Year")
plt.ylabel("Country")

# Display
st.pyplot(fig)

# ------------------------------------
# 7. FEATURE IMPORTANCE (Predictive Model Insight)
# ------------------------------------
feature_path = BASE_DIR.parent / "data" / "feature_importance.csv"
if feature_path.exists():
    st.subheader("Which features help classify the next observed regime?")
    feature_imp = pd.read_csv(feature_path)

    fig, ax = plt.subplots(figsize=(6, 3))
    sns.barplot(data=feature_imp, x="feature", y="importance", ax=ax)
    ax.set_title("Forest impurity importance · next observed cluster")
    st.pyplot(fig)
else:
    st.warning("Feature importance file not found. Run train_model.py first.")

# ------------------------------------
# 8. DOWNLOAD DATA
# ------------------------------------
st.subheader("Export Filtered Dataset")
csv = df_filtered.rename(columns=DISPLAY).to_csv(index=False).encode()
st.download_button(
    label="Download CSV",
    data=csv,
    file_name="historical_membership.csv"
)

st.caption("Importance measures how the fitted forest splits observations. It cannot establish causality.")

# ------------------------------------
# 9. STATIC MODEL VISUALS (optional)
# ------------------------------------
st.subheader("Model Visual Outputs")

image_dir = BASE_DIR.parent / "data"

images = [
    "greece_gmm_trend_yearly.png",
    "contagion_matrix.png",
    "gmm_regimes.png",
    "regime_timeline.png"
]

for img in images:
    img_path = image_dir / img
    if img_path.exists():
        st.image(str(img_path), caption=img.replace(".png", "").replace("_", " ").title())



if __name__ == "__main__":
    """
    Explore historical cluster scores.
    Run with:
        streamlit run dashboard_app.py
    """
    pass