
import pandas as pd

KEYS = ["patch_1 [mm]", "Freq [GHz]"]

files = {
    "S11_dB": ("S11_Parametric_Sweep.csv", "dB(S(1,1)) []"),
    "S22_dB": ("S22_Parametric_Sweep.csv", "dB(S(2,2)) []"),
    "S21_dB": ("S21_Parametric_Sweep.csv", "dB(S(2,1)) []"),
    "S12_dB": ("S12_Parametric_Sweep.csv", "dB(S(1,2)) []"),
}

combined = None

for output_column, (filename, source_column) in files.items():
    df = pd.read_csv(filename)

    required = KEYS + [source_column]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"{filename}: missing columns {missing}")

    df = df[required].rename(columns={source_column: output_column})

    if df.duplicated(KEYS).any():
        raise ValueError(f"{filename}: duplicate patch/frequency rows found")

    if combined is None:
        combined = df
    else:
        combined = combined.merge(
            df, on=KEYS, how="inner", validate="one_to_one"
        )

    print(f"Loaded {filename}: {len(df)} rows")

expected_rows = 225

if len(combined) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} matching rows, got {len(combined)}. "
        "Check that all four exports belong to the same sweep."
    )

if combined.isnull().any().any():
    raise ValueError("Missing values found after merging.")

combined = combined.sort_values(KEYS).reset_index(drop=True)
combined.to_csv("MIMO_Combined_Dataset.csv", index=False)

print("\nMIMO dataset created successfully!")
print("Shape:", combined.shape)
print("Columns:", combined.columns.tolist())
print("\nFirst five rows:")
print(combined.head())
