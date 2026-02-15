import meep as mp
import numpy as np
import pandas as pd
import time, os, psutil

# ====== Match your Step 2 physics (example values) ======
c = 3e8
f = 3e9
wavelength_m = c / f   # 0.1 m

eps_r = 4.0
n_sphere = np.sqrt(eps_r)

# Meep is unitless; pick 1.0 length unit = 1 wavelength
wavelength = 1.0
frequency = 1.0 / wavelength

radius = 0.5 * wavelength  # you will sweep this later

# ====== FDTD settings ======
resolution = 30              # cells per wavelength (refine later)
cell = mp.Vector3(6, 6, 6)
pml = [mp.PML(1.0)]

sphere = mp.Sphere(radius=radius, material=mp.Medium(index=n_sphere))

sources = [mp.Source(
    src=mp.ContinuousSource(frequency=frequency),
    component=mp.Ez,
    center=mp.Vector3(-2, 0, 0),
    size=mp.Vector3(0, 6, 6)
)]

sim = mp.Simulation(
    cell_size=cell,
    boundary_layers=pml,
    geometry=[sphere],
    sources=sources,
    resolution=resolution
)

# ====== Run + measure runtime/memory ======
process = psutil.Process(os.getpid())
t0 = time.time()
sim.run(until=200)
runtime_s = time.time() - t0
memory_mb = process.memory_info().rss / 1e6

print(f"runtime_s={runtime_s:.2f}, memory_mb={memory_mb:.1f}")

# ====== Sample field around a circle (proxy for scattering pattern) ======
angles = np.linspace(0, np.pi, 181)
r_probe = 2.5
intensity = []

for th in angles:
    x = r_probe * np.cos(th)
    y = r_probe * np.sin(th)
    e = sim.get_field_point(mp.Ez, mp.Vector3(x, y, 0))
    intensity.append(float(np.abs(e)**2))

df = pd.DataFrame({
    "angle_deg": np.degrees(angles),
    "intensity": intensity,
    "runtime_s": runtime_s,
    "memory_mb": memory_mb,
    "resolution": resolution,
    "radius_lambda": radius
})

os.makedirs("outputs", exist_ok=True)
outpath = f"outputs/fdtd_sphere_res{resolution}_r{radius:.2f}.csv"
df.to_csv(outpath, index=False)
print("saved:", outpath)
