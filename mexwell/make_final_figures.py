import os
import time
import numpy as np
import pandas as pd
import psutil
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# ==========================================================
# PATHS (match your structure)
# Run this script from: /mnt/c/mexwell
# ==========================================================
MIE_FILE = os.path.join("mieAndfdtd", "mie_scattering_baseline.csv")
FDTD_FILE = os.path.join("mieAndfdtd", "outputs", "fdtd_farfield_res10.csv")

PINN_DIR = "PINN"
PINN_SUMMARY_FILE = os.path.join(PINN_DIR, "pinn_summary.csv")
PINN_MODEL_FILE = os.path.join(PINN_DIR, "pinn_model.pt")

OUT_DIR = "final_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================================
# SIMPLE PINN MODEL (must match your pinn_train_eval.py)
# ==========================================================
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def predict_curve_with_saved_model(radius=1.00):
    if not os.path.exists(PINN_MODEL_FILE):
        raise FileNotFoundError(
            f"Missing {PINN_MODEL_FILE}. Add torch.save(model.state_dict(),'pinn_model.pt') to pinn_train_eval.py and rerun it."
        )

    model = PINN().to(DEVICE)
    state = torch.load(PINN_MODEL_FILE, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    theta = np.linspace(0, 180, 181, dtype=np.float32)
    r_norm = (radius - 1.0) / 0.4
    theta_norm = (theta - 90.0) / 90.0

    X = np.stack([np.full_like(theta_norm, r_norm), theta_norm], axis=1)
    X = torch.tensor(X, device=DEVICE)

    t0 = time.time()
    with torch.no_grad():
        y = model(X).detach().cpu().numpy().flatten()
    infer_s = time.time() - t0

    y = y / np.max(y)

    num_params = sum(p.numel() for p in model.parameters())
    model_kb = (num_params * 4) / 1024  # float32

    mem_mb = psutil.Process(os.getpid()).memory_info().rss / 1e6

    return theta, y, infer_s, mem_mb, num_params, model_kb

# ==========================================================
# LOAD CURVES
# ==========================================================
def load_curve(csv_path, intensity_col="normalized_intensity"):
    df = pd.read_csv(csv_path)
    theta = df["angle_deg"].values.astype(np.float32)
    I = df[intensity_col].values.astype(np.float32)
    I = I / np.max(I)
    return theta, I, df

if not os.path.exists(MIE_FILE):
    raise FileNotFoundError(f"Missing Mie file: {MIE_FILE}")
if not os.path.exists(FDTD_FILE):
    raise FileNotFoundError(f"Missing FDTD file: {FDTD_FILE}")

theta_m, mie_I, mie_df = load_curve(MIE_FILE, "normalized_intensity")
theta_f, fdtd_I, fdtd_df = load_curve(FDTD_FILE, "normalized_intensity")
fdtd_interp_on_mie = np.interp(theta_m, theta_f, fdtd_I)

theta_p, pinn_I, pinn_infer_s, pinn_rss_mb, pinn_params, pinn_kb = predict_curve_with_saved_model(radius=1.00)
pinn_interp_on_mie = np.interp(theta_m, theta_p, pinn_I)

# ==========================================================
# DEFINE FDTD RUNTIME/MEMORY EARLY (FIXES YOUR BUG)
# ==========================================================
fdtd_runtime_s = float(fdtd_df["runtime_s"].iloc[0]) if "runtime_s" in fdtd_df.columns else np.nan
fdtd_memory_mb = float(fdtd_df["memory_mb"].iloc[0]) if "memory_mb" in fdtd_df.columns else np.nan

# PINN training time
pinn_train_s = np.nan
if os.path.exists(PINN_SUMMARY_FILE):
    psum = pd.read_csv(PINN_SUMMARY_FILE)
    if "train_time_s" in psum.columns:
        pinn_train_s = float(psum["train_time_s"].iloc[0])

# ==========================================================
# ERRORS vs MIE
# ==========================================================
def l2_rel(pred, truth):
    return float(np.linalg.norm(pred - truth) / (np.linalg.norm(truth) + 1e-12))

def mse(pred, truth):
    return float(np.mean((pred - truth) ** 2))

fdtd_l2 = l2_rel(fdtd_interp_on_mie, mie_I)
fdtd_mse = mse(fdtd_interp_on_mie, mie_I)

pinn_l2 = l2_rel(pinn_interp_on_mie, mie_I)
pinn_mse = mse(pinn_interp_on_mie, mie_I)

# ==========================================================
# PLOTS
# ==========================================================
# Plot 1: Mie vs FDTD
plt.figure()
plt.plot(theta_m, mie_I, label="Mie (analytic)")
plt.plot(theta_m, fdtd_interp_on_mie, label="FDTD (Maxwell)")
plt.xlabel("Angle (deg)")
plt.ylabel("Normalized Intensity")
plt.title("Mie vs FDTD (Far-field)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plot1 = os.path.join(OUT_DIR, "plot_mie_vs_fdtd.png")
plt.savefig(plot1, dpi=200)
plt.close()

# Plot 2: Mie vs PINN
plt.figure()
plt.plot(theta_m, mie_I, label="Mie (analytic)")
plt.plot(theta_m, pinn_interp_on_mie, label="PINN (predicted)")
plt.xlabel("Angle (deg)")
plt.ylabel("Normalized Intensity")
plt.title("Mie vs PINN (Radius = 1.0)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plot2 = os.path.join(OUT_DIR, "plot_mie_vs_pinn.png")
plt.savefig(plot2, dpi=200)
plt.close()

# Plot 3: Overlay
plt.figure()
plt.plot(theta_m, mie_I, label="Mie (analytic)")
plt.plot(theta_m, fdtd_interp_on_mie, label="FDTD (Maxwell)")
plt.plot(theta_m, pinn_interp_on_mie, label="PINN (predicted)")
plt.xlabel("Angle (deg)")
plt.ylabel("Normalized Intensity")
plt.title("Scattering Comparison: Mie vs FDTD vs PINN")
plt.grid(True)
plt.legend()
plt.tight_layout()
plot3 = os.path.join(OUT_DIR, "plot_overlay_mie_fdtd_pinn.png")
plt.savefig(plot3, dpi=200)
plt.close()

# Plot 4: Runtime comparison (log scale)
methods = ["FDTD (Maxwell)", "PINN"]
times = [fdtd_runtime_s, pinn_infer_s]

plt.figure()
plt.bar(methods, times)
plt.yscale("log")
plt.ylabel("Runtime per curve (seconds, log scale)")
plt.title("Runtime Comparison (Per Curve)")
plt.grid(True, which="both", axis="y")
plt.tight_layout()
plot4 = os.path.join(OUT_DIR, "plot_runtime_comparison_log.png")
plt.savefig(plot4, dpi=200)
plt.close()

# Plot 5 (optional but recommended): Absolute error vs Mie
plt.figure()
plt.plot(theta_m, np.abs(fdtd_interp_on_mie - mie_I), label="|FDTD - Mie|")
plt.plot(theta_m, np.abs(pinn_interp_on_mie - mie_I), label="|PINN - Mie|")
plt.xlabel("Angle (deg)")
plt.ylabel("Absolute Error")
plt.title("Absolute Error vs Mie")
plt.grid(True)
plt.legend()
plt.tight_layout()
plot5 = os.path.join(OUT_DIR, "plot_error_vs_mie.png")
plt.savefig(plot5, dpi=200)
plt.close()

# ==========================================================
# FINAL COMPARISON TABLE
# ==========================================================
speedup = fdtd_runtime_s / pinn_infer_s if np.isfinite(fdtd_runtime_s) and pinn_infer_s > 0 else np.nan

table = pd.DataFrame([
    {
        "method": "FDTD (Maxwell)",
        "runtime_per_curve_s": fdtd_runtime_s,
        "memory_mb": fdtd_memory_mb,
        "train_time_one_time_s": np.nan,
        "model_size_kb": np.nan,
        "L2_vs_Mie": fdtd_l2,
        "MSE_vs_Mie": fdtd_mse
    },
    {
        "method": "PINN",
        "runtime_per_curve_s": float(pinn_infer_s),
        "memory_mb": float(pinn_rss_mb),
        "train_time_one_time_s": pinn_train_s,
        "model_size_kb": float(pinn_kb),
        "L2_vs_Mie": pinn_l2,
        "MSE_vs_Mie": pinn_mse
    }
])

out_table = os.path.join(OUT_DIR, "final_comparison_table.csv")
table.to_csv(out_table, index=False)

curve_out = os.path.join(OUT_DIR, "pinn_pred_curve_radius1.csv")
pd.DataFrame({"angle_deg": theta_p, "normalized_intensity": pinn_I}).to_csv(curve_out, index=False)

print("\nSaved outputs to:", OUT_DIR)
print(" -", os.path.basename(plot1))
print(" -", os.path.basename(plot2))
print(" -", os.path.basename(plot3))
print(" -", os.path.basename(plot4))
print(" -", os.path.basename(plot5))
print(" -", os.path.basename(out_table))
print(" -", os.path.basename(curve_out))
print("\nSpeedup (FDTD runtime / PINN inference):", speedup)
print("\nFinal comparison table:\n")
print(table.to_string(index=False))
