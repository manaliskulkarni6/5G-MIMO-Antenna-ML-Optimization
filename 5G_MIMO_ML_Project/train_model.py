import pandas as pd
import matplotlib.pyplot as plt

# Load HFSS simulation data
df = pd.read_csv("S Parameter Plot1.csv")

frequency = df["Freq [GHz]"]
s11 = df["dB(S(1,1)) []"]

# Find minimum S11
idx = s11.idxmin()

print("Minimum S11:", s11[idx], "dB")
print("Resonant Frequency:", frequency[idx], "GHz")

# Plot
plt.figure(figsize=(9, 5))
plt.plot(frequency, s11, marker="o")
plt.axhline(-10, linestyle="--", label="Target: -10 dB")
plt.xlabel("Frequency (GHz)")
plt.ylabel("S11 (dB)")
plt.title("HFSS Antenna Return Loss")
plt.grid(True)
plt.legend()
plt.show()