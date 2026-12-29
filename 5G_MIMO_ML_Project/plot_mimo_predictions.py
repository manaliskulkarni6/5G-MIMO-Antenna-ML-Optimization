
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("MIMO_Expanded_Dataset.csv")

features = ["patch_1 [mm]", "Freq [GHz]"]
targets = ["S11_dB", "S22_dB", "S21_dB", "S12_dB"]

X = df[features]
y = df[targets]
groups = df["patch_1 [mm]"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.22,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

model = joblib.load("random_forest_mimo_expanded.pkl")

predictions = model.predict(X_test)

for i, target in enumerate(targets):
    plt.figure(figsize=(7, 5))

    plt.scatter(
        y_test[target],
        predictions[:, i],
        alpha=0.7
    )

    low = min(y_test[target].min(), predictions[:, i].min())
    high = max(y_test[target].max(), predictions[:, i].max())

    plt.plot([low, high], [low, high], linestyle="--")

    plt.xlabel("Actual HFSS value (dB)")
    plt.ylabel("Predicted ML value (dB)")
    plt.title(f"Actual vs Predicted - {target}")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(f"{target}_Actual_vs_Predicted.png")
    plt.show()

print("All four comparison graphs saved successfully!")

