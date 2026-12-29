
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("MIMO_Expanded_Dataset.csv")

features = ["patch_1 [mm]", "Freq [GHz]"]
targets = ["S11_dB", "S22_dB", "S21_dB", "S12_dB"]

X = df[features]
y = df[targets]
groups = df["patch_1 [mm]"]

# Reproduce the original grouped split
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

# Train ONLY on training data
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

for i, target in enumerate(targets):
    actual = y_test[target].values
    predicted = predictions[:, i]

    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())

    plt.figure(figsize=(7, 5))
    plt.scatter(actual, predicted, alpha=0.7)
    plt.plot([low, high], [low, high], "r--")

    plt.xlabel("Actual HFSS value (dB)")
    plt.ylabel("Predicted ML value (dB)")
    plt.title(f"{target}: Independent Test Results")
    plt.text(
        0.05, 0.95,
        f"MAE = {mae:.3f} dB\nR² = {r2:.4f}",
        transform=plt.gca().transAxes,
        verticalalignment="top"
    )

    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{target}_Validated.png", dpi=300)
    plt.show()

print("Independent test graphs saved successfully!")
