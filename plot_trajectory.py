#!/usr/bin/env python3
"""Plot trajectory.csv produced by the test. Only dependency: matplotlib.

    python3 plot_trajectory.py            # reads ./trajectory.csv -> trajectory.png
"""
import csv
import sys

import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "trajectory.csv"
cols = {}
with open(path) as f:
    reader = csv.DictReader(f)
    for name in reader.fieldnames:
        cols[name] = []
    for row in reader:
        for name in reader.fieldnames:
            cols[name].append(float(row[name]))

t = cols["t"]
fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

ax[0].plot(t, cols["z"], label="z")
ax[0].plot(t, cols["x"], label="x")
ax[0].plot(t, cols["y"], label="y")
ax[0].set_ylabel("position [m]")
ax[0].legend(); ax[0].grid(True)
ax[0].set_title("Crazyflie: hover (0–1 s) → climb (1–2 s) → hover (2–3 s)")

ax[1].plot(t, cols["vz"], label="vz")
ax[1].set_ylabel("velocity [m/s]")
ax[1].legend(); ax[1].grid(True)

for i in range(4):
    ax[2].plot(t, cols[f"rpm{i}"], label=f"rpm{i}")
ax[2].set_ylabel("rotor speed")
ax[2].set_xlabel("time [s]")
ax[2].legend(); ax[2].grid(True)

fig.tight_layout()
out = "trajectory.png"
fig.savefig(out, dpi=110)
print(f"wrote {out}")
