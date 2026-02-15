import meep as mp
import numpy as np
import pandas as pd
import time
import os
import psutil

# ==========================================================
# LOCKED PHYSICAL PARAMETERS
# ==========================================================

# In Meep we normalize wavelength to 1.0
wavelength = 1.0
frequency  = 1.0 / wavelength

# Sphere radius = 1 wavelength (corresponds to 0.10 m physical)
radius = 1.0

# Relative permittivity
eps_r = 4.0
n_sphere = np.sqrt(eps_r)

# Numerical resolution (LOCKED)
resolution = 10

# Computational cell
cell = mp.Vector3(8, 8, 8)
pml  = [mp.PML(1.0)]

# ==========================================================
# GEOMETRY
# ==========================================================

geometry = [
    mp.Sphere(radius=radius,
              material=mp.Medium(index=n_sphere))
]

# ==========================================================
# PLANE WAVE SOURCE
# ==========================================================

sources = [
    mp.Source(
        src=mp.ContinuousSource(frequency=frequency),
        component=mp.Ez,
        center=mp.Vector3(-3, 0, 0),
        size=mp.Vector3(0, 8, 8)
    )
]

sim = mp.Simulation(
    cell_size=cell,
    boundary_layers=pml,
    geometry=geometry,
    sources=sources,
    resolution=resolution
)

# ==========================================================
# NEAR-TO-FAR CLOSED BOX (6 FACES)
# ==========================================================

box_size = 4.0

ntf = sim.add_near2far(
    frequency, 0, 1,

    # +X face
    mp.Near2FarRegion(center=mp.Vector3(box_size/2, 0, 0),
                      size=mp.Vector3(0, box_size, box_size)),

    # -X face
    mp.Near2FarRegion(center=mp.Vector3(-box_size/2, 0, 0),
                      size=mp.Vector3(0, box_size, box_size)),

    # +Y face
    mp.Near2FarRegion(center=mp.Vector3(0, box_size/2, 0),
                      size=mp.Vector3(box_size, 0, box_size)),

    # -Y face
    mp.Near2FarRegion(center=mp.Vector3(0, -box_size/2, 0),
                      size=mp.Vector3(box_size, 0, box_size)),

    # +Z face
    mp.Near2FarRegion(center=mp.Vector3(0, 0, box_size/2),
                      size=mp.Vector3(box_size, box_size, 0)),

    # -Z face
    mp.Near2FarRegion(center=mp.Vector3(0, 0, -box_size/2),
                      size=mp.Vector3(box_size, box_size, 0)),
)

# ==========================================================
# RUN SIMULATION
# ==========================================================

process = psutil.Process(os.getpid())
t0 = time.time()

sim.run(until=200)

runtime_s = time.time() - t0
memory_mb = process.memory_info().rss / 1e6

print(f"\nRuntime: {runtime_s:.2f} s")
print(f"Memory: {memory_mb:.1f} MB")

# ==========================================================
# FAR-FIELD PATTERN
# ==========================================================

angles = np.linspace(0, np.pi, 181)
r_far  = 1000.0

intensity = []

for th in angles:
    x = r_far * np.cos(th)
    y = r_far * np.sin(th)

    far = sim.get_farfield(ntf, mp.Vector3(x, y, 0))
    Ex, Ey, Ez, Hx, Hy, Hz = far

    I = abs(Ex)**2 + abs(Ey)**2 + abs(Ez)**2
    intensity.append(I)

intensity = np.array(intensity)
intensity /= np.max(intensity)   # normalize

# ==========================================================
# SAVE OUTPUT
# ==========================================================

os.makedirs("outputs", exist_ok=True)

df = pd.DataFrame({
    "angle_deg": np.degrees(angles),
    "normalized_intensity": intensity,
    "runtime_s": runtime_s,
    "memory_mb": memory_mb,
    "resolution": resolution
})

outfile = "outputs/fdtd_farfield_res10.csv"
df.to_csv(outfile, index=False)

print("Saved:", outfile)
