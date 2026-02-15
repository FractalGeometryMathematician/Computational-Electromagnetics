import meep as mp
import numpy as np
import pandas as pd
import time
import os
import psutil

# ===============================
# LOCKED PARAMETERS
# ===============================

wavelength = 1.0
frequency  = 1.0 / wavelength
eps_r = 4.0
n_sphere = np.sqrt(eps_r)
resolution = 10

cell = mp.Vector3(8, 8, 8)
pml  = [mp.PML(1.0)]

# Radii to sweep
radii = [0.6, 0.8, 1.0, 1.2, 1.4]

os.makedirs("dataset", exist_ok=True)

for radius in radii:
    print(f"\nRunning radius = {radius}")

    geometry = [
        mp.Sphere(radius=radius,
                  material=mp.Medium(index=n_sphere))
    ]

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

    box_size = 4.0

    ntf = sim.add_near2far(
        frequency, 0, 1,
        mp.Near2FarRegion(center=mp.Vector3(box_size/2, 0, 0),
                          size=mp.Vector3(0, box_size, box_size)),
        mp.Near2FarRegion(center=mp.Vector3(-box_size/2, 0, 0),
                          size=mp.Vector3(0, box_size, box_size)),
        mp.Near2FarRegion(center=mp.Vector3(0, box_size/2, 0),
                          size=mp.Vector3(box_size, 0, box_size)),
        mp.Near2FarRegion(center=mp.Vector3(0, -box_size/2, 0),
                          size=mp.Vector3(box_size, 0, box_size)),
        mp.Near2FarRegion(center=mp.Vector3(0, 0, box_size/2),
                          size=mp.Vector3(box_size, box_size, 0)),
        mp.Near2FarRegion(center=mp.Vector3(0, 0, -box_size/2),
                          size=mp.Vector3(box_size, box_size, 0)),
    )

    process = psutil.Process(os.getpid())
    t0 = time.time()

    sim.run(until=200)

    runtime_s = time.time() - t0
    memory_mb = process.memory_info().rss / 1e6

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
    intensity /= np.max(intensity)

    df = pd.DataFrame({
        "radius": radius,
        "angle_deg": np.degrees(angles),
        "normalized_intensity": intensity,
        "runtime_s": runtime_s,
        "memory_mb": memory_mb
    })

    outfile = f"dataset/radius_{radius:.2f}.csv"
    df.to_csv(outfile, index=False)
    print("Saved:", outfile)

print("\nDataset generation complete.")
