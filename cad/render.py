"""Quick preview images of the turret (no CAD GUI needed).

    pip install trimesh matplotlib
    python cad/render.py            # -> cad/out/preview.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

OUT = Path(__file__).parent / "out"


def draw(ax, mesh, color, alpha):
    ax.add_collection3d(Poly3DCollection(mesh.triangles, facecolors=color, edgecolor="none",
                                         alpha=alpha, shade=True, lightsource=matplotlib.colors.LightSource(225, 45)))


def main():
    printed = trimesh.load(OUT / "preview_printed.stl")
    hw = trimesh.load(OUT / "preview_hardware.stl")
    parts = {n: trimesh.load(OUT / f"{n}.stl") for n in ("base", "yoke", "cradle")}
    views = [(25, -60, "assembly"), (0, 0, "side (along X)"), (0, -90, "front (along Y = beam)"), (90, -90, "top")]
    fig = plt.figure(figsize=(16, 9))
    lo, hi = printed.bounds[0].min() - 5, printed.bounds[1].max() + 5
    for i, (el, az, title) in enumerate(views):
        ax = fig.add_subplot(2, 4, i + 1, projection="3d")
        draw(ax, printed, "#f0a040", 1.0)
        draw(ax, hw, "#404040", 0.6)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_zlim(lo, hi)
        ax.view_init(el, az); ax.set_title(title); ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("X (tilt)"); ax.set_ylabel("Y (beam)"); ax.set_zlabel("Z (pan)")
    for i, (n, m) in enumerate(parts.items()):
        ax = fig.add_subplot(2, 4, 5 + i, projection="3d")
        draw(ax, m, "#f0a040", 1.0)
        b = m.bounds
        c, r = b.mean(axis=0), (b[1] - b[0]).max() / 2 + 2
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.view_init(30, -50); ax.set_box_aspect((1, 1, 1))
        ext = b[1] - b[0]
        ax.set_title(f"{n}: {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm")
    plt.tight_layout()
    plt.savefig(OUT / "preview.png", dpi=110)
    print(f"written {OUT / 'preview.png'}")


if __name__ == "__main__":
    main()
