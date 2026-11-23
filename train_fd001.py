import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score

# ==============================================================================
# 0. CONFIGURATION
# ==============================================================================
R_EARLY = 125
RANDOM_STATE = 42

DATA_DIR = "CMaps" if os.path.exists("CMaps/train_FD001.txt") else "data"
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

index_cols = ["unit_number", "time_in_cycles"]
setting_cols = ["setting_1", "setting_2", "setting_3"]
sensor_cols = [f"s_{i}" for i in range(1, 22)]
col_names = index_cols + setting_cols + sensor_cols

# ==============================================================================
# 1. LOAD DATA & COMPUTE CLIPPED RUL (125)
# ==============================================================================
print(f"Loading FD001 from '{DATA_DIR}/'...")
df_train = pd.read_csv(
    os.path.join(DATA_DIR, "train_FD001.txt"),
    sep=r"\s+",
    header=None,
    names=col_names,
)
df_test = pd.read_csv(
    os.path.join(DATA_DIR, "test_FD001.txt"),
    sep=r"\s+",
    header=None,
    names=col_names,
)
y_test_raw = pd.read_csv(
    os.path.join(DATA_DIR, "RUL_FD001.txt"),
    sep=r"\s+",
    header=None,
    names=["RUL"],
)

max_cycles = df_train.groupby("unit_number")["time_in_cycles"].transform("max")
df_train["RUL"] = (max_cycles - df_train["time_in_cycles"]).clip(upper=R_EARLY)
y_test_true = y_test_raw["RUL"].clip(upper=R_EARLY)

# ==============================================================================
# 2. FEATURE SELECTION (DROP CONSTANT & LOW-CORRELATION SENSORS)
# ==============================================================================
stds = df_train[sensor_cols].std()
non_constant = stds[stds > 1e-5].index.tolist()

corrs = df_train[non_constant].corrwith(df_train["RUL"]).abs()
selected_features = corrs[corrs >= 0.05].index.tolist()
print(f"Selected {len(selected_features)} informative sensors: {selected_features}")

# ==============================================================================
# 3. ENGINE-WISE 80/20 SPLIT & 5-MODEL BENCHMARK
# ==============================================================================
unique_engines = df_train["unit_number"].unique()
train_engines, val_engines = train_test_split(
    unique_engines, test_size=0.20, random_state=RANDOM_STATE
)

df_tr = df_train[df_train["unit_number"].isin(train_engines)]
df_va = df_train[df_train["unit_number"].isin(val_engines)]

scaler_val = StandardScaler()
X_tr = pd.DataFrame(
    scaler_val.fit_transform(df_tr[selected_features]), columns=selected_features
)
X_va = pd.DataFrame(
    scaler_val.transform(df_va[selected_features]), columns=selected_features
)
y_tr = df_tr["RUL"].values
y_va = df_va["RUL"].values

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE),
    "KNN (k=15, distance)": KNeighborsRegressor(
        n_neighbors=15, weights="distance", n_jobs=-1
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
    ),
}

benchmark_rows = []
for name, model in models.items():
    t0 = time.time()
    model.fit(X_tr, y_tr)
    train_s = time.time() - t0

    t1 = time.time()
    y_pred_va = model.predict(X_va)
    pred_s = time.time() - t1

    benchmark_rows.append(
        {
            "Model": name,
            "Val_RMSE": round(np.sqrt(mean_squared_error(y_va, y_pred_va)), 2),
            "Val_R2": round(r2_score(y_va, y_pred_va), 4),
            "Train_Time_s": round(train_s, 2),
            "Pred_Time_s": round(pred_s, 2),
        }
    )

# Add K-Means (Unsupervised Cluster-Average Regressor)
t0 = time.time()
kmeans = KMeans(n_clusters=10, random_state=RANDOM_STATE, n_init=10)
train_clusters = kmeans.fit_predict(X_tr)
cluster_rul_map = pd.Series(y_tr).groupby(train_clusters).mean().to_dict()
train_s = time.time() - t0

t1 = time.time()
val_clusters = kmeans.predict(X_va)
y_pred_km = np.array([cluster_rul_map[c] for c in val_clusters])
pred_s = time.time() - t1

benchmark_rows.append(
    {
        "Model": "K-Means (K=10)",
        "Val_RMSE": round(np.sqrt(mean_squared_error(y_va, y_pred_km)), 2),
        "Val_R2": round(r2_score(y_va, y_pred_km), 4),
        "Train_Time_s": round(train_s, 2),
        "Pred_Time_s": round(pred_s, 2),
    }
)

# Print clean comparison table in VS Code terminal
df_benchmark = pd.DataFrame(benchmark_rows).sort_values("Val_RMSE")
print("\n=== FD001 Model Comparison (20% Unseen Validation Engines) ===")
print(df_benchmark.to_string(index=False))

df_benchmark.to_csv("results/benchmark_results.csv", index=False)

# Plot 1: 5-Model Comparison
plt.figure(figsize=(9, 5))
bars = plt.bar(
    df_benchmark["Model"],
    df_benchmark["Val_RMSE"],
    color=["#2E86AB", "#4ECDC4", "#F7B801", "#E76F51", "#8D99AE"],
)
plt.title("FD001 Validation RMSE Comparison (Lower is Better)")
plt.ylabel("RMSE (Cycles)")
plt.xticks(rotation=15)
for bar in bars:
    h = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.2f}", ha="center", va="bottom"
    )
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=150)
plt.close()

# ==============================================================================
# 4. RETRAIN FINAL RANDOM FOREST ON 100% OF TRAIN_FD001 & TEST ON OFFICIAL SET
# ==============================================================================
scaler_full = StandardScaler()
X_train_full = pd.DataFrame(
    scaler_full.fit_transform(df_train[selected_features]), columns=selected_features
)
y_train_full = df_train["RUL"]

rf_full = RandomForestRegressor(
    n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
)
rf_full.fit(X_train_full, y_train_full)

df_test_last = df_test.groupby("unit_number", sort=True).last().reset_index()
X_test_last = pd.DataFrame(
    scaler_full.transform(df_test_last[selected_features]), columns=selected_features
)

y_test_pred = rf_full.predict(X_test_last)
test_rmse = np.sqrt(mean_squared_error(y_test_true, y_test_pred))
test_r2 = r2_score(y_test_true, y_test_pred)

print("\n=== Official Test Set (test_FD001.txt - 100 Engines) ===")
print(f"Official Test RMSE: {test_rmse:.2f} cycles")
print(f"Official Test R2:   {test_r2:.4f}")

# Plot 2: Official Test Predictions
plt.figure(figsize=(7, 6))
plt.scatter(
    y_test_true, y_test_pred, alpha=0.7, color="#2E86AB", edgecolors="k", linewidths=0.4
)
plt.plot([0, R_EARLY], [0, R_EARLY], "r--", lw=2, label="Perfect Prediction (y = x)")
plt.title(f"FD001 Official Test Set (RMSE = {test_rmse:.2f}, R² = {test_r2:.3f})")
plt.xlabel("True RUL (Cycles, capped at 125)")
plt.ylabel("Predicted RUL (Cycles)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/test_predictions.png", dpi=150)
plt.close()

# ==============================================================================
# 5. SAVE MODEL BUNDLE
# ==============================================================================
bundle = {
    "scaler": scaler_full,
    "selected_features": selected_features,
    "model": rf_full,
    "r_early": R_EARLY,
    "test_rmse": test_rmse,
    "test_r2": test_r2,
}
joblib.dump(bundle, "models/rul_rf_fd001.joblib")
print("\nSaved model to 'models/rul_rf_fd001.joblib' and charts to 'results/'")