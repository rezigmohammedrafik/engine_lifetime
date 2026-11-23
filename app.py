import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Turbofan RUL Predictor (FD001)", layout="centered")

DATA_DIR = "CMaps" if os.path.exists("CMaps/test_FD001.txt") else "data"
MODEL_PATH = "models/rul_rf_fd001.joblib"
BENCHMARK_PATH = "results/benchmark_results.csv"

col_names = (
    ["unit_number", "time_in_cycles", "setting_1", "setting_2", "setting_3"]
    + [f"s_{i}" for i in range(1, 22)]
)


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_test_data():
    df_test = pd.read_csv(
        os.path.join(DATA_DIR, "test_FD001.txt"),
        sep=r"\s+",
        header=None,
        names=col_names,
    )
    y_test = pd.read_csv(
        os.path.join(DATA_DIR, "RUL_FD001.txt"),
        sep=r"\s+",
        header=None,
        names=["RUL"],
    )
    return df_test, y_test["RUL"]


if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run `python train_fd001.py` first.")
    st.stop()

bundle = load_bundle()
df_test, y_test_raw = load_test_data()

selected_features = bundle["selected_features"]
scaler = bundle["scaler"]

# Direction each sensor drifts as an engine wears down (+1 or -1)
wear_direction = (
    np.sign(df_test[selected_features].corrwith(df_test["time_in_cycles"]))
    .fillna(1.0)
    .values
)

# ==============================================================================
# SIDEBAR: ENGINE PICKER + 1 WEAR SLIDER
# ==============================================================================
st.sidebar.header("Controls")
engine_ids = sorted(df_test["unit_number"].unique())
selected_engine = st.sidebar.selectbox("Select Test Engine (1–100)", engine_ids, index=0)

added_cycles = st.sidebar.slider(
    "Add Engine Wear (Simulated Cycles)",
    min_value=0,
    max_value=150,
    value=0,
    step=5,
)

# ==============================================================================
# SIMULATE TRAJECTORY & PREDICT RUL
# ==============================================================================
df_eng = df_test[df_test["unit_number"] == selected_engine].copy()
X_hist_scaled = scaler.transform(df_eng[selected_features])
last_cycle = int(df_eng["time_in_cycles"].iloc[-1])

if added_cycles > 0:
    z_last = X_hist_scaled[-1]
    extra_steps = np.arange(1, added_cycles + 1)[:, None]
    z_future = z_last[None, :] + (extra_steps * 0.028 * wear_direction[None, :])
    X_all_scaled = np.vstack([X_hist_scaled, z_future])
    all_cycles = np.arange(1, last_cycle + added_cycles + 1)
else:
    X_all_scaled = X_hist_scaled
    all_cycles = df_eng["time_in_cycles"].values

all_preds = bundle["model"].predict(
    pd.DataFrame(X_all_scaled, columns=selected_features)
)

pred_rul = float(all_preds[-1])
true_rul = int(min(y_test_raw.iloc[selected_engine - 1], bundle["r_early"]))

# ==============================================================================
# MAIN PAGE
# ==============================================================================
st.title("Jet Engine RUL Predictor (FD001)")
st.caption("NASA CMAPSS • Sea-Level Cruise • HPC Degradation")

col1, col2 = st.columns(2)
col1.metric("Predicted Remaining Life", f"{pred_rul:.1f} cycles")
col2.metric("Actual Remaining Life (Original)", f"{true_rul} cycles")

if pred_rul > 70:
    st.success("Status: HEALTHY — Normal operation.")
elif pred_rul > 30:
    st.warning("Status: WARNING — Schedule maintenance soon.")
else:
    st.error("Status: CRITICAL — Immediate inspection required!")

# RUL Trajectory Chart (goes down as you add wear)
st.subheader(f"Engine #{selected_engine} — RUL Trajectory")
traj_df = pd.DataFrame(
    {"Predicted RUL (Cycles)": all_preds},
    index=all_cycles,
)
traj_df.index.name = "Flight Cycle"
st.line_chart(traj_df)

# Model Comparison Bar Chart
if os.path.exists(BENCHMARK_PATH):
    st.subheader("Model RMSE Comparison")
    df_bench = pd.read_csv(BENCHMARK_PATH).set_index("Model")
    st.bar_chart(df_bench["Val_RMSE"])