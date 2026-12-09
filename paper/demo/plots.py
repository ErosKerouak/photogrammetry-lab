"""Regenerate the illustrative vector figures from their analytic definition."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).parent
x = np.linspace(-60, 60, 301)
y = np.linspace(-40, 40, 201)
X, Y = np.meshgrid(x, y)
def height(x, y):
    return 12 * np.exp(-0.5 * ((x / 20)**2 + (y / 16)**2))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.2, 2.25), layout="constrained")
im = ax.contourf(X, Y, height(X, Y), levels=np.arange(0, 13, 1), cmap="cividis")
for offset, style in [(0, "-"), (16, "--")]:
    ax.axhline(offset, color="white", linestyle=style, linewidth=1.1)
ax.set(xlabel="Easting (m)", ylabel="Northing (m)", aspect="equal")
fig.colorbar(im, ax=ax, label="Height (m)", ticks=[0, 4, 8, 12])
fig.savefig(out / "ridge.pdf")
for offset in [0, 16]:
    fig, ax = plt.subplots(figsize=(3.25, 1.72), layout="constrained")
    ax.plot(x, height(x, offset), color="#235258", linewidth=1.7)
    ax.fill_between(x, height(x, offset), color="#235258", alpha=.12)
    ax.set(xlim=(-60, 60), ylim=(0, 13), xlabel="Easting (m)", ylabel="Height (m)")
    ax.grid(axis="y", linewidth=.3)
    fig.savefig(out / f"profile-{offset}.pdf")
