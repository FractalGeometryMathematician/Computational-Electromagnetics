import numpy as np
import miepython
import pandas as pd
import matplotlib.pyplot as plt
import time

# -----------------------------
# Physical parameters
# -----------------------------
wavelength = 0.1          # meters
radius = 0.05             # sphere radius (m)
n_medium = 1.0
n_sphere = 2.0            # refractive index
m = n_sphere / n_medium

k = 2 * np.pi / wavelength
x = k * radius            # size parameter

# Scattering angles
theta = np.linspace(0, np.pi, 181)
mu = np.cos(theta)

# -----------------------------
# Mie computation + timing
# -----------------------------
start_time = time.time()

S1, S2 = miepython.S1_S2(m, x, mu)

runtime = time.time() - start_time
print(f"Mie solver runtime: {runtime:.6f} seconds")

# -----------------------------
# Scattering intensity
# -----------------------------
intensity = np.abs(S1)**2 + np.abs(S2)**2
intensity /= np.max(intensity)  # normalize

# -----------------------------
# Save baseline dataset
# -----------------------------
df = pd.DataFrame({
    "angle_deg": np.degrees(theta),
    "normalized_intensity": intensity
})

df.to_csv("mie_scattering_baseline.csv", index=False)
print("Saved mie_scattering_baseline.csv")

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(8,5))
plt.plot(df["angle_deg"], df["normalized_intensity"])
plt.xlabel("Scattering angle (deg)")
plt.ylabel("Normalized scattered intensity")
plt.title("Mie scattering pattern (sphere)")
plt.grid(True)
plt.show()
