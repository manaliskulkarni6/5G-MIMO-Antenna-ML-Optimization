
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model and HFSS dataset
model = joblib.load("random_forest_s11.pkl")
df = pd.read_csv("S11_Parametric_Sweep.csv")

# Generate candidate patch lengths
lengths = np.arange(18.5, 20.51, 0.05)

candidates = pd.DataFrame({
    "patch_1 [mm]": lengths,
    "Freq [GHz]": 3.5
})

# Predict S11
candidates["Predicted S11 (dB)"] = model.predict(candidates)

# Find predicted best configuration
best = candidates.loc[
    candidates["Predicted S11 (dB)"].idxmin()
]

print("ML OPTIMIZATION RESULT")
print("Best patch length:", round(best["patch_1 [mm]"], 2), "mm")
print("Predicted S11:", round(best["Predicted S11 (dB)"], 3), "dB")

# Plot ML predictions
plt.figure(figsize=(9, 5))
plt.plot(
    candidates["patch_1 [mm]"],
    candidates["Predicted S11 (dB)"],
    marker="o",
    label="Random Forest prediction"
)

plt.axhline(-10, linestyle="--", label="-10 dB target")
plt.xlabel("Patch Length (mm)")
plt.ylabel("S11 (dB)")
plt.title("ML-Based 5G Antenna Optimization at 3.5 GHz")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("ML_Optimization_Result.png", dpi=300)
plt.show()
