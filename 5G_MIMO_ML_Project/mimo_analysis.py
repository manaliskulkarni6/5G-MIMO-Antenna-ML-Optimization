
import pandas as pd

# Read HFSS exported data
s11 = pd.read_csv("S Parameter Plot10.csv")
s22 = pd.read_csv("S Parameter Plot14.csv")
s21 = pd.read_csv("S Parameter Plot11.csv")
s12 = pd.read_csv("S Parameter Plot12.csv")

# Rename columns for easier processing
s11 = s11.rename(columns={"dB(S(1,1)) []": "S11_dB"})
s22 = s22.rename(columns={"dB(S(2,2)) []": "S22_dB"})
s21 = s21.rename(columns={"dB(S(2,1)) []": "S21_dB"})
s12 = s12.rename(columns={"dB(S(1,2)) []": "S12_dB"})

# Merge all four parameters
data = s11.merge(s22, on=["patch_1 [mm]", "Freq [GHz]"])
data = data.merge(s21, on=["patch_1 [mm]", "Freq [GHz]"])
data = data.merge(s12, on=["patch_1 [mm]", "Freq [GHz]"])

# Examine performance near target frequency
target_frequency = 3.55
results = data[
    (data["Freq [GHz]"] - target_frequency).abs() < 0.001
].copy()

print("\nMIMO PERFORMANCE AT 3.55 GHz")
print(results.to_string(index=False))

# Find geometry with best matching on both ports
results["Matching_Score"] = (
    results["S11_dB"].abs() + results["S22_dB"].abs()
)

best = results.loc[results["Matching_Score"].idxmax()]

print("\nBEST CONFIGURATION AT 3.55 GHz")
print("Patch length:", best["patch_1 [mm]"], "mm")
print("S11:", best["S11_dB"], "dB")
print("S22:", best["S22_dB"], "dB")
print("S21:", best["S21_dB"], "dB")
print("S12:", best["S12_dB"], "dB")

# Save merged dataset
data.to_csv("MIMO_Combined_Dataset.csv", index=False)
print("\nSaved: MIMO_Combined_Dataset.csv")

print("\nCHECKING PATCH LENGTH VARIATION")

for patch, group in data.groupby("patch_1 [mm]"):
    print(
        f"Patch: {patch:.2f} mm | "
        f"S11 range: {group['S11_dB'].min():.3f} to "
        f"{group['S11_dB'].max():.3f} dB"
    )

print("\nNumber of unique S11 values:",
      data["S11_dB"].nunique())
