import os
import time
import psutil

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================
# PATHS (match your folder layout)
# Run this script from: /mnt/c/mexwell/PINN
# =========================
DATA_DIR = "dataset"
MIE_FILE = os.path.join("..", "mieAndfdtd", "mie_scattering_baseline.csv")

# radii you generated
ALL_RADII = [0.60, 0.80, 1.00, 1.20, 1.40]

# split: train on 3, test on 2
TRAIN_RADII = [0.60, 0.80, 1.00, 1.20, 1.40]
TEST_RADII  = [0.60, 0.80, 1.00, 1.20, 1.40]

BATCH_SIZE = 512
EPOCHS = 1200      # keep it fast; increase later if you want
LR = 1e-3

# physics-informed weight (small)
LAMBDA_PHYS = 1e-3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)

# =========================
# DATASET
# =========================
class ScatteringDataset(Dataset):
    """
    Samples (radius, theta) -> intensity
    """
    def __init__(self, radii):
        xs = []
        ys = []
        for r in radii:
            path = os.path.join(DATA_DIR, f"radius_{r:.2f}.csv")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing dataset file: {path}")

            df = pd.read_csv(path)
            theta = df["angle_deg"].values.astype(np.float32)
            I = df["normalized_intensity"].values.astype(np.float32)

            # normalize inputs for stability
            # radius in [0.6,1.4] -> roughly [-1,1]
            r_norm = (r - 1.0) / 0.4

            # theta degrees [0,180] -> [-1,1]
            theta_norm = (theta - 90.0) / 90.0

            X = np.stack([np.full_like(theta_norm, r_norm), theta_norm], axis=1)
            xs.append(X)
            ys.append(I.reshape(-1, 1))

        self.X = np.vstack(xs)
        self.y = np.vstack(ys)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# =========================
# MODEL (simple MLP)
# =========================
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
            nn.Sigmoid()  # output in [0,1]
        )

    def forward(self, x):
        return self.net(x)

# =========================
# PHYSICS-INSPIRED LOSS: smoothness in theta (2nd derivative penalty)
# =========================
def physics_loss(model, X_batch):
    X = X_batch.clone().detach().requires_grad_(True)
    I = model(X)

    grad1 = torch.autograd.grad(
        outputs=I,
        inputs=X,
        grad_outputs=torch.ones_like(I),
        create_graph=True,
        retain_graph=True
    )[0]
    dIdtheta = grad1[:, 1:2]

    grad2 = torch.autograd.grad(
        outputs=dIdtheta,
        inputs=X,
        grad_outputs=torch.ones_like(dIdtheta),
        create_graph=True,
        retain_graph=True
    )[0]
    d2Idtheta2 = grad2[:, 1:2]

    return torch.mean(d2Idtheta2**2)

# =========================
# TRAIN
# =========================
train_ds = ScatteringDataset(TRAIN_RADII)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

model = PINN().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)
mse_fn = nn.MSELoss()

print(f"Device: {DEVICE}")
print(f"Train radii: {TRAIN_RADII}")
print(f"Test radii:  {TEST_RADII}")
print(f"Train points: {len(train_ds)}")

t_train0 = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0.0

    for Xb, yb in train_loader:
        Xb = torch.tensor(Xb, device=DEVICE)
        yb = torch.tensor(yb, device=DEVICE)

        pred = model(Xb)
        data_l = mse_fn(pred, yb)
        phys_l = physics_loss(model, Xb)
        loss = data_l + LAMBDA_PHYS * phys_l

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item()

    if epoch % 200 == 0 or epoch == 1:
        print(f"Epoch {epoch:4d} | loss={total/len(train_loader):.6f} | data={data_l.item():.6f} | phys={phys_l.item():.6f}")

train_time_s = time.time() - t_train0
print(f"\nTraining time: {train_time_s:.2f} s")

# =========================
# PREDICT CURVE
# =========================
def predict_curve(radius):
    model.eval()
    theta = np.linspace(0, 180, 181, dtype=np.float32)
    r_norm = (radius - 1.0) / 0.4
    theta_norm = (theta - 90.0) / 90.0

    X = np.stack([np.full_like(theta_norm, r_norm), theta_norm], axis=1)
    X = torch.tensor(X, device=DEVICE)

    with torch.no_grad():
        y = model(X).cpu().numpy().flatten()

    y = y / np.max(y)
    return theta, y

def load_fdtd_curve(radius):
    df = pd.read_csv(os.path.join(DATA_DIR, f"radius_{radius:.2f}.csv"))
    theta = df["angle_deg"].values.astype(np.float32)
    I = df["normalized_intensity"].values.astype(np.float32)
    I = I / np.max(I)
    return theta, I

def l2_rel(a, b):
    return np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)



# =========================
# EVALUATE vs FDTD on held-out radii
# =========================
rows = []
for r in TEST_RADII:
    th_p, I_p = predict_curve(r)
    th_f, I_f = load_fdtd_curve(r)

    I_p_interp = np.interp(th_f, th_p, I_p)

    L2 = l2_rel(I_p_interp, I_f)
    MSE = float(np.mean((I_p_interp - I_f) ** 2))

    rows.append({"radius": r, "L2_rel_vs_FDTD": float(L2), "MSE_vs_FDTD": MSE})

results = pd.DataFrame(rows)
print("\n===== PINN TEST ERROR (vs FDTD) =====")
print(results.to_string(index=False))

# =========================
# OPTIONAL: Compare PINN vs Mie at radius=1.00
# =========================
if not os.path.exists(MIE_FILE):
    print(f"\nNOTE: Mie baseline not found at {MIE_FILE}. Skipping PINN vs Mie.")
    L2_mie = np.nan
    MSE_mie = np.nan
else:
    mie = pd.read_csv(MIE_FILE)
    theta_m = mie["angle_deg"].values.astype(np.float32)
    mie_I = mie["normalized_intensity"].values.astype(np.float32)
    mie_I = mie_I / np.max(mie_I)

    theta_p, pinn_I = predict_curve(1.00)
    pinn_I_interp = np.interp(theta_m, theta_p, pinn_I)

    L2_mie = float(l2_rel(pinn_I_interp, mie_I))
    MSE_mie = float(np.mean((pinn_I_interp - mie_I) ** 2))

    print("\n===== PINN vs MIE (radius=1.00) =====")
    print("L2 relative error:", L2_mie)
    print("MSE:", MSE_mie)

# =========================
# INFERENCE TIME + MEMORY
# =========================
process = psutil.Process(os.getpid())

t0 = time.time()
_ = predict_curve(1.00)
inference_s = time.time() - t0
mem_mb = process.memory_info().rss / 1e6

# True model size (parameter memory)
num_params = sum(p.numel() for p in model.parameters())
model_bytes = num_params * 4  # float32
model_kb = model_bytes / 1024
print(f"Model parameters: {num_params} (~{model_kb:.1f} KB in float32)")

print("\n===== PINN PERFORMANCE =====")
print(f"Inference time (1 curve): {inference_s:.6f} s")
print(f"Process memory (RSS): {mem_mb:.1f} MB")


torch.save(model.state_dict(), "pinn_model.pt")
print("Saved model: pinn_model.pt")

# =========================
# SAVE OUTPUTS for your paper
# =========================
results.to_csv("pinn_test_vs_fdtd.csv", index=False)

summary = pd.DataFrame([{
    "train_radii": str(TRAIN_RADII),
    "test_radii": str(TEST_RADII),
    "epochs": EPOCHS,
    "lambda_phys": LAMBDA_PHYS,
    "train_time_s": train_time_s,
    "inference_time_s": inference_s,
    "memory_mb": mem_mb,
    "L2_vs_MIE_radius1": L2_mie,
    "MSE_vs_MIE_radius1": MSE_mie
}])

summary.to_csv("pinn_summary.csv", index=False)

print("\nSaved: pinn_test_vs_fdtd.csv, pinn_summary.csv")
