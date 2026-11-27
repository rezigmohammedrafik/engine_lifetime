import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# nriglo isma w chkel t3 la page web f Streamlit
st.set_page_config(page_title="Turbofan RUL Predictor (FD001)", layout="centered")

# n7ddo win rahom les fichiers (data, model li khbinah, w results t3 benchmark)
DATA_DIR = "CMaps" if os.path.exists("CMaps/test_FD001.txt") else "data"
MODEL_PATH = "models/rul_rf_fd001.joblib"
BENCHMARK_PATH = "results/benchmark_results.csv"

# n3tiw ismawat ll 26 columns (unit_number, cycles, 3 settings, w 21 sensors)
col_names = (
    ["unit_number", "time_in_cycles", "setting_1", "setting_2", "setting_3"]
    + [f"s_{i}" for i in range(1, 22)]
)


# @st.cache_resource bach Streamlit ychargi lmodel mara wa7da w ykhbih f la mémoire (may3awdch ychargih kol ma nbdlo slider)
@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


# @st.cache_data bach ychargi test data w RUL mara wa7da w ykhbihom bla mayt9l l'app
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


# ila mal9ach lfichier t3 lmodel ykhrej message d'erreur w y7bs l'app
if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run `train_fd001.ipynb` first.")
    st.stop()

# nchargiw bundle (model + scaler + features) w test data
bundle = load_bundle()
df_test, y_test_raw = load_test_data()

# njbdo 15 sensors li khyrinahom w scaler_full mn lbundle
selected_features = bundle["selected_features"]
scaler = bundle["scaler"]

# n7sbo l'ittijah t3 kol sensor ki lengine ybda y9dam (+1 ytl3 wla -1 yhbtt m3a lwa9t)
wear_direction = (
    np.sign(df_test[selected_features].corrwith(df_test["time_in_cycles"]))
    .fillna(1.0)
    .values
)

st.sidebar.header("Controls")
# njbdo list t3 100 engines b .unique() w nrtbohom mn 1 l 100
engine_ids = sorted(df_test["unit_number"].unique())
# menu f sidebar bach l'utilisateur ykhayr engine mn 1 l 100
selected_engine = st.sidebar.selectbox("Select Test Engine (1–100)", engine_ids, index=0)

# slider bach nzido cycles mn 3ndna w nchofo kifach RUL tnb9s (simulation)
added_cycles = st.sidebar.slider(
    "Add Engine Wear (Simulated Cycles)",
    min_value=0,
    max_value=150,
    value=0,
    step=5,
)

# njbdo ga3 les rows t3 lengine li khayrnah
df_eng = df_test[df_test["unit_number"] == selected_engine].copy()
# ndiro rescale ll 15 sensors b .transform() (bla data leakage)
X_hist_scaled = scaler.transform(df_eng[selected_features])
# njbdo akhir cycle wsl lih had lengine f test data
last_cycle = int(df_eng["time_in_cycles"].iloc[-1])

# ila l'utilisateur zad cycles f slider (> 0), nsimuliw lmosta9bal t3 sensors
if added_cycles > 0:
    z_last = X_hist_scaled[-1]  # njbdo akhir 9ira2a scaled t3 sensors
    extra_steps = np.arange(1, added_cycles + 1)[:, None]  # ndiro array mn 1 l added_cycles
    # nzido chwiya wear (0.028) f kol step 3la 7sab wear_direction (+1 wla -1)
    z_future = z_last[None, :] + (extra_steps * 0.028 * wear_direction[None, :])
    # nls9o l9dim (X_hist_scaled) m3a ljdid (z_future) f tableau wa7d
    X_all_scaled = np.vstack([X_hist_scaled, z_future])
    all_cycles = np.arange(1, last_cycle + added_cycles + 1)
else:
    # ila slider rah f 0, nkhliw data l'asliya kima rahi
    X_all_scaled = X_hist_scaled
    all_cycles = df_eng["time_in_cycles"].values

# ngolo ll Random Forest dir predict l RUL f kol cycle (mn lbdya 7ta l akhir cycle)
all_preds = bundle["model"].predict(
    pd.DataFrame(X_all_scaled, columns=selected_features)
)

# njbdo akhir prediction (RUL li b9at doka) w true RUL l'asliya (capped f 125)
pred_rul = float(all_preds[-1])
true_rul = int(min(y_test_raw.iloc[selected_engine - 1], bundle["r_early"]))
# MAIN PAGE

st.title("Jet Engine RUL Predictor (FD001)")
st.caption("NASA CMAPSS • Sea-Level Cruise • HPC Degradation")

# n9smo l'écran 3la 2 colonnes bach nbyno Predicted RUL 9dam Actual RUL
col1, col2 = st.columns(2)
col1.metric("Predicted Remaining Life", f"{pred_rul:.1f} cycles")
col2.metric("Actual Remaining Life (Original)", f"{true_rul} cycles")

# nbyno l'état t3 lengine (khder = mli7, sfer = warning, 7mer = danger)
if pred_rul > 70:
    st.success("Status: HEALTHY — Normal operation.")
elif pred_rul > 30:
    st.warning("Status: WARNING — Schedule maintenance soon.")
else:
    st.error("Status: CRITICAL — Immediate inspection required!")

# nrsmo courbe t3 RUL kifach tnb9s m3a lcycles
st.subheader(f"Engine #{selected_engine} — RUL Trajectory")
traj_df = pd.DataFrame(
    {"Predicted RUL (Cycles)": all_preds},
    index=all_cycles,
)
traj_df.index.name = "Flight Cycle"
st.line_chart(traj_df)

# nrsmo bar chart y9aren RMSE t3 les 5 models mn lfichier CSV
if os.path.exists(BENCHMARK_PATH):
    st.subheader("Model RMSE Comparison")
    df_bench = pd.read_csv(BENCHMARK_PATH).set_index("Model")
    st.bar_chart(df_bench["Val_RMSE"])