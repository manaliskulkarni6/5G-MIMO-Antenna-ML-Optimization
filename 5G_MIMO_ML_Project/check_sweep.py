
import pandas as pd

file = "S11_Parametric_Sweep.csv"

df = pd.read_csv(file)

print("COLUMNS:")
print(df.columns.tolist())

print("\nFIRST 10 ROWS:")
print(df.head(10))

print("\nDATASET SIZE:")
print(df.shape)

print("\nUNIQUE PATCH LENGTHS:")
for col in df.columns:
    if "patch" in col.lower():
        print(df[col].unique())
