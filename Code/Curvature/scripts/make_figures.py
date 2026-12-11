# Figures for the report:
#   figures/fig_pipeline.pdf  - block diagram of the curvature pipeline
#   figures/fig_example.pdf   - one real photo through the pipeline
#   figures/fig_wrap.pdf      - synthetic decode rate vs wrap angle (needs results/synthetic_results.csv)
#
#   python scripts/make_figures.py
import os, sys, csv
from collections import defaultdict
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from curvature.preprocess import to_gray, rotate_upright, resize_to_width, flatten_shading
from curvature.method1_cylinder import method1

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

BLUE = "#0b5394"
RED = "#b10000"


def box(ax, x, y, w, h, text, fill="white", edge="black", color="black", bold=False, size=7.5, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.06",
                                fc=fill, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, color="black", style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=0.9, ls=ls, shrinkA=0, shrinkB=0))


def pipeline_figure():
    fig, ax = plt.subplots(figsize=(7.0, 2.55))
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.3, 5.1)
    ax.axis("off")

    # top row: photo -> YOLO -> cleanup
    box(ax, 0.1, 3.9, 1.6, 0.9, "Shelf photo")
    arrow(ax, 1.7, 4.35, 2.1, 4.35)
    box(ax, 2.1, 3.9, 2.0, 0.9, "YOLOv5 crop\n(repo, fixed)", fill="#eeeeee")
    arrow(ax, 4.1, 4.35, 4.5, 4.35)
    ax.add_patch(FancyBboxPatch((4.5, 3.75), 9.4, 1.2, boxstyle="round,pad=0.01,rounding_size=0.08", fc="white", ec=BLUE, lw=1.0))
    ax.text(9.2, 4.78, "Cleanup", ha="center", va="center", fontsize=7.5, fontweight="bold", color=BLUE)
    box(ax, 4.65, 3.85, 2.95, 0.75, "rotate bars upright\n(structure tensor)", size=7)
    box(ax, 7.75, 3.85, 2.95, 0.75, "flatten shading\n(local min / max)", size=7)
    box(ax, 10.85, 3.85, 2.95, 0.75, "rescale,\nadd white margin", size=7)
    arrow(ax, 7.6, 4.22, 7.75, 4.22)
    arrow(ax, 10.7, 4.22, 10.85, 4.22)

    # three methods
    ys, h = 1.55, 1.55
    xs = [(0.1, 4.4), (4.75, 4.4), (9.4, 4.5)]
    titles = ["M1  Cylinder unwarp", "M2  TPS warp", "M3  Learned estimator (ML)"]
    bodies = ["guess (R, c), 37 pairs\n$s = R\\,\\arcsin((x-c)/R)$\nbicubic remap",
              "bar shifts at 5 heights × 8 segments\n(cross-correlation) → fit TPS $dx(x,y)$\nbars vertical → unwarp",
              "bar-spacing features → boosted trees\n→ angles $\\varphi_a, \\varphi_b$ → (R, c)\none unwarp (no search)"]
    for (x, w), t, b in zip(xs, titles, bodies):
        ax.add_patch(FancyBboxPatch((x, ys), w, h, boxstyle="round,pad=0.01,rounding_size=0.08", fc="white", ec=BLUE, lw=1.0))
        ax.text(x + w / 2, ys + h - 0.25, t, ha="center", va="center", fontsize=7.5, fontweight="bold", color=BLUE)
        ax.text(x + w / 2, ys + 0.6, b, ha="center", va="center", fontsize=6.3, linespacing=1.25)
    for (x, w) in xs:
        arrow(ax, 9.2, 3.75, x + w / 2, ys + h)

    # decoder + checksum
    for (x, w) in xs:
        ax.plot([x + w / 2, x + w / 2], [ys, 1.05], color="black", lw=0.9)
    ax.plot([xs[0][0] + xs[0][1] / 2, xs[2][0] + xs[2][1] / 2], [1.05, 1.05], color="black", lw=0.9)
    arrow(ax, 4.6, 1.05, 4.6, 0.85)
    box(ax, 3.5, 0.1, 2.2, 0.75, "pyzbar decode\n(repo, fixed)", fill="#eeeeee")
    arrow(ax, 5.7, 0.47, 6.2, 0.47)
    box(ax, 6.2, 0.1, 2.6, 0.75, "EAN/UPC check\ndigit valid?", edge=RED, color=RED, bold=True)
    arrow(ax, 8.8, 0.47, 9.3, 0.47)
    ax.text(9.05, 0.62, "yes", ha="center", fontsize=6.5)
    box(ax, 9.3, 0.1, 2.0, 0.75, "digits out", bold=True)
    ax.plot([7.5, 7.5, 0.6], [0.1, -0.15, -0.15], color=RED, lw=0.9, ls="--")
    arrow(ax, 0.6, -0.15, 0.6, ys, color=RED, ls="--")
    ax.text(1.95, 0.45, "no: try the next (R, c)\nor cleanup setting", color=RED, fontsize=6.5, ha="center")

    fig.savefig(os.path.join(FIG, "fig_pipeline.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_pipeline.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def example_figure(name="20261118_153708"):
    photo = cv2.imread(os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "real", "photos", name + ".jpg"), cv2.IMREAD_GRAYSCALE)
    crop = cv2.imread(os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "real", "crops", name + ".png"))
    codes, unwarped, setting = method1(crop)
    rotate, width, flat, R, c = setting
    gray = to_gray(crop)
    clean = resize_to_width(rotate_upright(gray) if rotate else gray, width)
    clean = flatten_shading(clean) if flat else clean

    panels = [(photo, "(a) photo"), (gray, "(b) YOLO crop: fails"), (clean, "(c) cleanup: fails"),
              (unwarped, f"(d) M1 unwarp: decodes\n{codes[0]}")]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.55))
    for ax, (img, title) in zip(axs, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, aspect="auto")
        ax.set_title(title, fontsize=7.5, color=RED if "fails" in title else ("#1a7f37" if "decodes" in title else "black"))
        ax.axis("off")
    plt.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig_example.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_example.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def wrap_figure():
    path = os.path.join(ROOT, "results", "synthetic_results.csv")
    if not os.path.exists(path):
        print("no synthetic results yet, skipping fig_wrap")
        return
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(list)
    for r in rows:
        by[int(r["wrap_deg"])].append(r)
    wraps = [w for w in sorted(by) if w > 0]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    styles = [("cleanup", "cleanup only", "#9e9e9e", "o", "-"), ("M1", "M1 cylinder", BLUE, "s", "-"),
              ("M2", "M2 TPS", "#d4730b", "^", "-"), ("M3", "M3 learned", "#1a7f37", "D", "--")]
    for key, lab, col, mk, ls in styles:
        ys = [100 * np.mean([int(r[key]) for r in by[w]]) for w in wraps]
        ax.plot(wraps, ys, ls, color=col, marker=mk, ms=3.5, lw=1.2, label=lab)
    ax.set_xlabel("label wrap angle (deg)")
    ax.set_ylabel("decoded (%)")
    ax.set_xticks(wraps)
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig_wrap.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_wrap.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    pipeline_figure()
    example_figure()
    wrap_figure()
    print("figures saved in", FIG)
