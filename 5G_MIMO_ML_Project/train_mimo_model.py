
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load combined HFSS dataset
df = pd.read_csv("MIMO_Combined_Dataset.csv")

features = ["patch_1 [mm]", "Freq [GHz]"]
targets = ["S11_dB", "S22_dB", "S21_dB", "S12_dB"]

X = df[features]
y = df[targets]
groups = df["patch_1 [mm]"]

# 2. Split by patch length to prevent data leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.22,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training patch lengths:", sorted(X_train["patch_1 [mm]"].unique()))
print("Testing patch lengths:", sorted(X_test["patch_1 [mm]"].unique()))

# 3. Train multi-output Random Forest
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 4. Evaluate model on unseen patch lengths
predictions = model.predict(X_test)

print("\n========== MODEL EVALUATION ==========")

for i, target in enumerate(targets):
    actual = y_test[target]
    predicted = predictions[:, i]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\n{target}")
    print(f"MAE  : {mae:.4f} dB")
    print(f"RMSE : {rmse:.4f} dB")
    print(f"R2   : {r2:.4f}")

# 5. Train final model using all available HFSS data
final_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

final_model.fit(X, y)

joblib.dump(final_model, "random_forest_mimo.pkl")

print("\nFinal model saved as random_forest_mimo.pkl")

# 6. Predict all four S-parameters at 3.5 GHz
test_input = pd.DataFrame({
    "patch_1 [mm]": [19.9],
    "Freq [GHz]": [3.5]
})

result = final_model.predict(test_input)[0]

print("\n===== PREDICTION AT 3.5 GHz =====")
print("Patch length: 19.9 mm")

for target, value in zip(targets, result):
    print(f"{target}: {value:.4f} dB")

# 7. Save prediction
prediction_df = pd.DataFrame([{
    "patch_1 [mm]": 19.9,
    "Freq [GHz]": 3.5,
    **dict(zip(targets, result))
}])

prediction_df.to_csv("MIMO_ML_Prediction.csv", index=False)

print("\nPrediction saved as MIMO_ML_Prediction.csv")
