
import pandas as pd

df = pd.read_csv("S11_Parametric_Sweep.csv")

# Select the results at 3.5 GHz
data = df[df["Freq [GHz]"].round(2) == 3.50].copy()

# Sort by S11: most negative value is best
data = data.sort_values("dB(S(1,1)) []")

print("\nS11 PERFORMANCE AT 3.5 GHz")
print(data.to_string(index=False))

best = data.iloc[0]

print("\nBEST ANTENNA CONFIGURATION")
print("Patch length:", best["patch_1 [mm]"], "mm")
print("S11:", round(best["dB(S(1,1)) []"], 3), "dB")

if best["dB(S(1,1)) []"] <= -10:
    print("Result: Meets the -10 dB target")
else:
    print("Result: Does not meet the -10 dB target")
