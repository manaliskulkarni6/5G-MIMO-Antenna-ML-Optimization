
import pandas as pd
import glob
import os

files = glob.glob("*.csv")

print("CSV files found:", files)

for file in files:
    print("\n" + "=" * 50)
    print("FILE:", os.path.basename(file))

    try:
        df = pd.read_csv(file)
        print("Columns:", list(df.columns))
        print(df.head())
    except Exception as e:
        print("Could not read:", e)
