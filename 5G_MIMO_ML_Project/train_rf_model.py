
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score

# Load actual HFSS data
df = pd.read_csv("S11_Parametric_Sweep.csv")

# Input features and target
X = df[["patch_1 [mm]", "Freq [GHz]"]]
y = df["dB(S(1,1)) []"]

# Keep complete patch-length configurations
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.22,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["patch_1 [mm]"])
)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("RANDOM FOREST MODEL RESULTS")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("MAE:", round(mean_absolute_error(y_test, predictions), 3))
print("R2 Score:", round(r2_score(y_test, predictions), 3))

# Predict S11 at 3.5 GHz for tested patch lengths
lengths = np.sort(df["patch_1 [mm]"].unique())

test_data = pd.DataFrame({
    "patch_1 [mm]": lengths,
    "Freq [GHz]": 3.5
})

test_data["Predicted S11 (dB)"] = model.predict(test_data)

print("\nML PREDICTIONS AT 3.5 GHz")
print(test_data.to_string(index=False))

# Save trained model
joblib.dump(model, "random_forest_s11.pkl")

print("\nModel saved: random_forest_s11.pkl")
