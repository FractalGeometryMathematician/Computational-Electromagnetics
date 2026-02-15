import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================================
# FILE PATHS (LOCKED)
# ==========================================================

mie_file = "mie_scattering_baseline.csv"
fdtd_file = "outputs/fdtd_farfield_res10.csv"

# ==========================================================
# CHECK FILES EXIST
# ==========================================================

if not os.path.exists(mie_file):
    raise FileNotFoundError(f"Missing file: {mie_file}")

if not os.path.exists(fdtd_file):
    raise FileNotFoundError(f"Missing file: {fdtd_file}")

# ==========================================================
# LOAD DATA
# ==========================================================

mie = pd.read_csv(mie_file)
fdtd = pd.read_csv(fdtd_file)

theta_m = mie["angle_deg"].values
mie_I   = mie["normalized_intensity"].values

theta_f = fdtd["angle_deg"].values
fdtd_I  = fdtd["normalized_intensity"].values

# ==========================================================
# NORMALIZE BOTH (SAFETY)
# ==========================================================

mie_I  = mie_I  / np.max(mie_I)
fdtd_I = fdtd_I / np.max(fdtd_I)

# Interpolate FDTD onto Mie grid
fdtd_interp = np.interp(theta_m, theta_f, fdtd_I)

# ==========================================================
# ERROR METRICS
# ==========================================================

diff = fdtd_interp - mie_I

L2_rel = np.linalg.norm(diff) / np.linalg.norm(mie_I)
MSE    = np.mean(diff**2)

runtime = fdtd["runtime_s"].iloc[0]
memory  = fdtd["memory_mb"].iloc[0]

# ==========================================================
# PRINT RESULTS
# ==========================================================

print("\n===== COMPARISON RESULTS =====")
print(f"L2 relative error: {L2_rel}")
print(f"MSE: {MSE}")
print(f"Runtime (s): {runtime}")
print(f"Memory (MB): {memory}")

# ==========================================================
# SAVE SUMMARY CSV
# ==========================================================

summary = pd.DataFrame([{
    "L2_rel_error": L2_rel,
    "MSE": MSE,
    "runtime_s": runtime,
    "memory_mb": memory
}])

summary.to_csv("comparison_summary.csv", index=False)

print("\nSaved summary to: comparison_summary.csv")

# ==========================================================
# PLOT
# ==========================================================

plt.figure()
plt.plot(theta_m, mie_I)
plt.plot(theta_m, fdtd_interp)
plt.xlabel("Angle (deg)")
plt.ylabel("Normalized Intensity")
plt.title("Mie vs FDTD (Far-field)")
plt.grid(True)
plt.show()
