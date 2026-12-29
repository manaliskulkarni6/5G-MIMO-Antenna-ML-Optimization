
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load expanded HFSS dataset
df = pd.read_csv("MIMO_Expanded_Dataset.csv")

features = ["patch_1 [mm]", "Freq [GHz]"]
targets = ["S11_dB", "S22_dB", "S21_dB", "S12_dB"]

X = df[features]
y = df[targets]
groups = df["patch_1 [mm]"]

# Split by patch length to prevent data leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.22,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training patch lengths:", sorted(X_train["patch_1 [mm]"].unique()))
print("Testing patch lengths:", sorted(X_test["patch_1 [mm]"].unique()))

# Train evaluation model
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate on unseen patch lengths
predictions = model.predict(X_test)

print("\n===== EXPANDED MODEL EVALUATION =====")

metrics = []

for i, target in enumerate(targets):
    actual = y_test[target]
    predicted = predictions[:, i]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    metrics.append({
        "Parameter": target,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{target}")
    print(f"MAE  : {mae:.4f} dB")
    print(f"RMSE : {rmse:.4f} dB")
    print(f"R2   : {r2:.4f}")

pd.DataFrame(metrics).to_csv(
    "Expanded_Model_Metrics.csv", index=False
)

# Train final model using all 350 HFSS samples
final_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

final_model.fit(X, y)

joblib.dump(final_model, "random_forest_mimo_expanded.pkl")

print("\nFinal expanded model saved!")
print("File: random_forest_mimo_expanded.pkl")

# Predict at 19.9 mm and 3.5 GHz
test_input = pd.DataFrame({
    "patch_1 [mm]": [19.9],
    "Freq [GHz]": [3.5]
})

result = final_model.predict(test_input)[0]

print("\n===== PREDICTION AT 19.9 mm, 3.5 GHz =====")

for target, value in zip(targets, result):
    print(f"{target}: {value:.4f} dB")
