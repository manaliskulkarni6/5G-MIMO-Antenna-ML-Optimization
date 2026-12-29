
import pandas as pd

files = {
    "S11_old": "S Parameter Plot10.csv",
    "S21": "S Parameter Plot11.csv",
    "S12": "S Parameter Plot12.csv",
    "S22": "S Parameter Plot14.csv",
    "S11_latest": "S11_Parametric_Sweep.csv",
    "Combined": "MIMO_Combined_Dataset.csv"
}

for name, filename in files.items():
    df = pd.read_csv(filename)

    print("\n", "=" * 45)
    print(name, "-", filename)
    print("Rows:", len(df))

    if "patch_1 [mm]" in df.columns:
        print("Patch lengths:",
              sorted(df["patch_1 [mm]"].unique()))

    if "Freq [GHz]" in df.columns:
        print("Frequency points:",
              df["Freq [GHz]"].nunique())

    print("Columns:", df.columns.tolist())

    if "Freq [GHz]" in df.columns:
        result_col = df.columns[-1]
        at_35 = df[
            df["Freq [GHz]"].round(2) == 3.50
        ]
        print("Results at 3.5 GHz:")
        print(at_35.head(10).to_string(index=False))
