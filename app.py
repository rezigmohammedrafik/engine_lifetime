import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# 1. Configure the browser tab title and wide dashboard layout
st.set_page_config(page_title="NASA Turbofan RUL Monitor", layout="wide")

# 2. Load the saved ML pipeline bundle (cached so it only loads once)
@st.cache_resource
def load_pipeline():
    return joblib.load('models/rul_rf_pipeline.joblib')

# 3. Load the raw dataset and compute True Clipped RUL for comparison
@st.cache_data
def load_data(r_early):
    index_cols = ['unit_number', 'time_in_cycles']
    setting_cols = ['setting_1', 'setting_2', 'setting_3']
    sensor_cols = [f's_{i}' for i in range(1, 22)]
    col_names = index_cols + setting_cols + sensor_cols

    df = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=col_names)
    
    # Calculate True Clipped RUL: min(max(C_i) - c_{i,t}, r_early)
    max_cycles = df.groupby('unit_number')['time_in_cycles'].transform('max')
    df['RUL'] = (max_cycles - df['time_in_cycles']).clip(upper=r_early)
    return df

# Load pipeline and data
bundle = load_pipeline()
rf_model = bundle['model']
scaler = bundle['scaler']
sensor_features = bundle['sensor_features']
r_early = bundle['r_early']

df_all = load_data(r_early)

# --- UI Layout & Sidebar ---
st.title("✈️ NASA Turbofan Jet Engine RUL Predictive Maintenance")
st.markdown("Monitor engine sensor degradation and predict **Remaining Useful Life (RUL)** using our trained Random Forest pipeline.")

st.sidebar.header("🔧 Engine Selection")
engine_list = df_all['unit_number'].unique()
selected_engine = st.sidebar.selectbox(
    "Select Engine Unit (81–100 are Unseen Validation):",
    options=engine_list,
    index=80  # Engine #81 by default
)

engine_df = df_all[df_all['unit_number'] == selected_engine].copy()
max_cycle = int(engine_df['time_in_cycles'].max())

current_cycle = st.sidebar.slider(
    "Simulate Current Cycle (T):",
    min_value=1,
    max_value=max_cycle,
    value=max_cycle
)

# --- Inference & Alerts ---
history_df = engine_df[engine_df['time_in_cycles'] <= current_cycle].copy()

X_engine_scaled = pd.DataFrame(
    scaler.transform(history_df[sensor_features]),
    columns=sensor_features,
    index=history_df.index
)

history_df['Predicted_RUL'] = rf_model.predict(X_engine_scaled)

latest_pred_rul = history_df['Predicted_RUL'].iloc[-1]
latest_true_rul = history_df['RUL'].iloc[-1]

col1, col2, col3 = st.columns(3)
col1.metric("Current Cycle (T)", f"{current_cycle} / {max_cycle}")
col2.metric("Predicted RUL (ŷ)", f"{latest_pred_rul:.1f} cycles")
col3.metric("True Clipped RUL (y)", f"{latest_true_rul} cycles", delta=f"{latest_pred_rul - latest_true_rul:.1f} error")

TAU_CRIT = 25
TAU_WARN = 60

if latest_pred_rul <= TAU_CRIT:
    st.error(f"🚨 **CRITICAL ALERT:** Predicted RUL is {latest_pred_rul:.1f} cycles (≤ {TAU_CRIT}). Ground engine #{selected_engine} for immediate overhaul!")
elif latest_pred_rul <= TAU_WARN:
    st.warning(f"⚠️ **WARNING:** Predicted RUL is {latest_pred_rul:.1f} cycles (≤ {TAU_WARN}). Schedule maintenance for engine #{selected_engine} soon.")
else:
    st.success(f"✅ **HEALTHY:** Predicted RUL is {latest_pred_rul:.1f} cycles (> {TAU_WARN}). Engine #{selected_engine} is operating normally.")

# --- Plots ---
st.markdown("---")
left_col, right_col = st.columns(2)

with left_col:
    st.subheader(f"📉 RUL Trajectory (Cycles 1 to {current_cycle})")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(history_df['time_in_cycles'], history_df['RUL'], 'k--', label='True Clipped RUL ($y$)', linewidth=2)
    ax1.plot(history_df['time_in_cycles'], history_df['Predicted_RUL'], color='#e63946', label=r'Predicted RUL ($\hat{y}$)', linewidth=2)
    ax1.axhline(TAU_CRIT, color='red', linestyle=':', alpha=0.6, label=f'Critical Threshold ({TAU_CRIT})')
    ax1.axhline(TAU_WARN, color='orange', linestyle=':', alpha=0.6, label=f'Warning Threshold ({TAU_WARN})')
    ax1.set_xlabel("Time in Cycles (t)")
    ax1.set_ylabel("RUL (Cycles)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)

with right_col:
    st.subheader("🔍 Physical Sensor Degradation")
    selected_sensor = st.selectbox("Select Sensor to Inspect:", options=sensor_features, index=7)
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.plot(history_df['time_in_cycles'], history_df[selected_sensor], color='#1d3557', linewidth=1.8)
    ax2.set_title(f"Sensor {selected_sensor} Readings over Time (Engine #{selected_engine})")
    ax2.set_xlabel("Time in Cycles (t)")
    ax2.set_ylabel(f"{selected_sensor} Raw Value")
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)