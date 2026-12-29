
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Antenna_Optimization_Comparison.csv")

parameters = ["S11", "S22", "S21", "S12"]
lengths = [20.0, 19.9]

for parameter in parameters:
    data = df[df["Parameter"] == parameter]

    plt.figure(figsize=(7, 5))

    plt.bar(
        data["Patch Length (mm)"].astype(str),
        data["HFSS Result (dB)"]
    )

    plt.xlabel("Patch Length (mm)")
    plt.ylabel("HFSS Result (dB)")
    plt.title(f"{parameter} Comparison at 3.5 GHz")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"{parameter}_Optimization.png", dpi=300)
    plt.show()

print("All four optimization graphs saved!")
