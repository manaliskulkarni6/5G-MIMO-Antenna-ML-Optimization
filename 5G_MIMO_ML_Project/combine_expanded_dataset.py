
import pandas as pd

KEYS = ["patch_1 [mm]", "Freq [GHz]"]

files = {
    "S11_dB": ("S11_Validation_Sweep.csv", "dB(S(1,1)) []"),
    "S22_dB": ("S22_Validation_Sweep.csv", "dB(S(2,2)) []"),
    "S21_dB": ("S21_Validation_Sweep.csv", "dB(S(2,1)) []"),
    "S12_dB": ("S12_Validation_Sweep.csv", "dB(S(1,2)) []"),
}

combined = None

for output, (filename, source) in files.items():
    df = pd.read_csv(filename)

    df = df[KEYS + [source]].rename(
        columns={source: output}
    )

    if df.duplicated(KEYS).any():
        raise ValueError(f"Duplicate rows in {filename}")

    if combined is None:
        combined = df
    else:
        combined = combined.merge(
            df,
            on=KEYS,
            how="inner",
            validate="one_to_one"
        )

if len(combined) != 350:
    raise ValueError(f"Expected 350 rows, found {len(combined)}")

if combined.isnull().any().any():
    raise ValueError("Missing values detected!")

combined = combined.sort_values(KEYS).reset_index(drop=True)

combined.to_csv("MIMO_Expanded_Dataset.csv", index=False)

print("Expanded dataset created successfully!")
print("Dataset shape:", combined.shape)
print("Patch lengths:", sorted(combined["patch_1 [mm]"].unique()))
print("\nFirst five rows:")
print(combined.head())
