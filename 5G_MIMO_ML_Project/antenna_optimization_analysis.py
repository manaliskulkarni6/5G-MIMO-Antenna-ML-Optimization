
import pandas as pd
import numpy as np

files = {
    "S11": ("S11_Validation_Sweep.csv", "dB(S(1,1)) []"),
    "S22": ("S22_Validation_Sweep.csv", "dB(S(2,2)) []"),
    "S21": ("S21_Validation_Sweep.csv", "dB(S(2,1)) []"),
    "S12": ("S12_Validation_Sweep.csv", "dB(S(1,2)) []")
}

frequency = 3.5
patch_lengths = [20.0, 19.9]

results = []

for parameter, (filename, column) in files.items():

    df = pd.read_csv(filename)

    for patch in patch_lengths:

        selected = df[
            np.isclose(df["patch_1 [mm]"], patch) &
            np.isclose(df["Freq [GHz]"], frequency)
        ]

        if len(selected) != 1:
            raise ValueError(
                f"Missing or duplicate result: {parameter}, {patch} mm"
            )

        value = selected.iloc[0][column]

        results.append({
            "Parameter": parameter,
            "Patch Length (mm)": patch,
            "Frequency (GHz)": frequency,
            "HFSS Result (dB)": value
        })

result_df = pd.DataFrame(results)

print("\n===== ANTENNA OPTIMIZATION COMPARISON =====")
print(result_df.to_string(index=False))

result_df.to_csv(
    "Antenna_Optimization_Comparison.csv",
    index=False
)

print("\nSaved: Antenna_Optimization_Comparison.csv")
