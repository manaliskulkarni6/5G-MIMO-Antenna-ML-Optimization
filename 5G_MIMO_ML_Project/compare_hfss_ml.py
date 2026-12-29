
import pandas as pd
import numpy as np
import joblib

# Load trained ML model
model = joblib.load("random_forest_mimo.pkl")

# Target geometry and frequency
patch_length = 19.9
frequency = 3.5

# Actual HFSS files and their columns
files = {
    "S11": ("S11_Validation_Sweep.csv", "dB(S(1,1)) []"),
    "S22": ("S22_Validation_Sweep.csv", "dB(S(2,2)) []"),
    "S21": ("S21_Validation_Sweep.csv", "dB(S(2,1)) []"),
    "S12": ("S12_Validation_Sweep.csv", "dB(S(1,2)) []")
}

# Get ML predictions
input_data = pd.DataFrame({
    "patch_1 [mm]": [patch_length],
    "Freq [GHz]": [frequency]
})

predictions = model.predict(input_data)[0]

targets = ["S11", "S22", "S21", "S12"]

# Extract actual HFSS values
results = []

for i, target in enumerate(targets):
    filename, column = files[target]
    df = pd.read_csv(filename)

    selected = df[
        np.isclose(df["patch_1 [mm]"], patch_length, atol=1e-6) &
        np.isclose(df["Freq [GHz]"], frequency, atol=1e-6)
    ]

    if len(selected) != 1:
        raise ValueError(
            f"{target}: Expected exactly one matching row, found {len(selected)}"
        )

    actual = float(selected.iloc[0][column])
    predicted = float(predictions[i])

    error = abs(actual - predicted)

    results.append({
        "Parameter": target,
        "ML Prediction (dB)": predicted,
        "HFSS Actual (dB)": actual,
        "Absolute Error (dB)": error
    })

# Display comparison
comparison = pd.DataFrame(results)

print("\n========== ML vs HFSS VALIDATION ==========")
print("Patch length:", patch_length, "mm")
print("Frequency:", frequency, "GHz")
print(comparison.to_string(index=False))

comparison.to_csv("ML_HFSS_Validation_Results.csv", index=False)

print("\nSaved: ML_HFSS_Validation_Results.csv")
