# Draws figures/F1_cascade.png (the cascade diagram). Run: python experiments/gated/figure_cascade.py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
INK="#191919"; BLUE="#257de0"; GREEN="#00b894"; ORANGE="#f47230"; GREY="#f2f2f2"
fig, ax = plt.subplots(figsize=(8.4, 6.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
def box(x, y, w, h, text, fc, ec, tc=INK, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal")
def diamond(x, y, w, h, text):
    ax.add_patch(Polygon([(x, y + h/2), (x + w/2, y), (x, y - h/2), (x - w/2, y)], fc="white", ec=INK, lw=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=9)
def arrow(x0, y0, x1, y1, label=None, lx=0, ly=0):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    if label: ax.text((x0 + x1)/2 + lx, (y0 + y1)/2 + ly, label, fontsize=8.5, color="#666666")
box(4.6, 9.3, 8.0, 0.8, "Phone measures 4 LEDs: tone phases (A-DPDOA), brightness (RSS), tilt (IMU)", GREY, "#999999", fs=9)
box(3.2, 8.0, 3.6, 0.7, "Hybrid solver: one 3D fix", "white", INK)
arrow(3.2, 8.9, 3.2, 8.35)
diamond(3.2, 6.6, 3.4, 1.4, "Gate A\nhybrid fix within 10 cm?")
arrow(3.2, 7.65, 3.2, 7.3)
box(8.0, 6.6, 3.2, 1.0, "Hybrid fix + residual net\n(correction at most 15 cm)\n70% of poses", "#e3effc", BLUE)
arrow(4.9, 6.6, 6.4, 6.6, "yes", -0.2, 0.12)
box(3.2, 5.0, 3.6, 0.7, "Leave-one-out: re-solve 4 times,\neach without one LED", "white", INK, fs=9)
arrow(3.2, 5.9, 3.2, 5.35, "no", 0.1, 0)
diamond(3.2, 3.5, 3.4, 1.4, "Gate B\nLOO fix within 10 cm?")
arrow(3.2, 4.65, 3.2, 4.2)
box(8.0, 3.5, 3.2, 1.0, "LOO fix + residual net\n18% of poses", "#dcf5ee", GREEN)
arrow(4.9, 3.5, 6.4, 3.5, "yes", -0.2, 0.12)
box(3.2, 1.5, 3.6, 1.0, "DeepSets fallback\n(predicts from the LEDs it hears)\n12% of poses", "#fde6da", ORANGE)
arrow(3.2, 2.8, 3.2, 2.0, "no", 0.1, 0)
for y in (6.1, 3.0): arrow(8.0, y, 8.0, y - 0.2 if y == 3.0 else 3.0 + 0.5 + 0.02) if False else None
ax.text(0.0, 0.25, "Every pose ends with a position and an uncertainty (sigma). Shares: test poses in the 8 unseen rooms, learned gate, seed 0.", fontsize=8, color="#666666")
fig.tight_layout(); fig.savefig(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "figures", "F1_cascade.png"), dpi=150)
