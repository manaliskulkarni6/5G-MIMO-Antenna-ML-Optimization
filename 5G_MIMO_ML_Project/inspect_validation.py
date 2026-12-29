
import pandas as pd

files = [
    "S11_Validation_Sweep.csv",
    "S22_Validation_Sweep.csv",
    "S21_Validation_Sweep.csv",
    "S12_Validation_Sweep.csv"
]

for filename in files:
    df = pd.read_csv(filename)

    print("\nFILE:", filename)
    print("Columns:", df.columns.tolist())
    print("Rows:", len(df))

    if "patch_1 [mm]" in df.columns:
        print("Patch lengths:", sorted(df["patch_1 [mm]"].unique()))

    if "Freq [GHz]" in df.columns:
        print("Frequency range:",
              df["Freq [GHz]"].min(),
              "to",
              df["Freq [GHz]"].max())
