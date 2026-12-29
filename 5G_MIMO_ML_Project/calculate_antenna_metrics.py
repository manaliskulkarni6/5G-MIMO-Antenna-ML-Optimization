
import pandas as pd
import numpy as np

files = {
    "S11": ("S11_Validation_Sweep.csv", "dB(S(1,1)) []"),
    "S22": ("S22_Validation_Sweep.csv", "dB(S(2,2)) []"),
    "S21": ("S21_Validation_Sweep.csv", "dB(S(2,1)) []"),
    "S12": ("S12_Validation_Sweep.csv", "dB(S(1,2)) []")
}

lengths = [20.0, 19.9]
all_results = []

for patch in lengths:
    print(f"\n========== PATCH LENGTH: {patch} mm ==========")

    for parameter, (filename, column) in files.items():
        df = pd.read_csv(filename)

        data = df[
            np.isclose(df["patch_1 [mm]"], patch)
        ].sort_values("Freq [GHz]")

        freq = data["Freq [GHz]"].to_numpy()
        values = data[column].to_numpy()

        min_index = np.argmin(values)
        resonance = freq[min_index]
        minimum = values[min_index]

        print(f"\n{parameter}")
        print(f"Minimum value: {minimum:.3f} dB")
        print(f"Frequency at minimum: {resonance:.3f} GHz")

        if parameter in ["S11", "S22"]:
            valid = values <= -10

            if valid.any():
                bandwidth_freq = freq[valid]
                start = bandwidth_freq.min()
                stop = bandwidth_freq.max()
                bandwidth = stop - start

                print(f"-10 dB sampled bandwidth: {bandwidth:.3f} GHz")
                print(f"Sampled range: {start:.3f}–{stop:.3f} GHz")
            else:
                bandwidth = 0
                print("No sampled frequency points below -10 dB")

        else:
            bandwidth = np.nan
            print(f"Mean isolation: {-np.mean(values):.3f} dB")

        all_results.append({
            "Patch_Length_mm": patch,
            "Parameter": parameter,
            "Minimum_dB": minimum,
            "Frequency_at_Minimum_GHz": resonance,
            "Sampled_Bandwidth_GHz": bandwidth
        })

result = pd.DataFrame(all_results)
result.to_csv("Final_Antenna_Performance.csv", index=False)

print("\nSaved Final_Antenna_Performance.csv")
