import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.family"] = "Liberation Serif"
W, H = 3.5, 4.5
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(1, 136); ax.axis("off")
GREY, BLUE, EDGE, BEDGE = "#f2f2f2", "#dbe8f6", "#555555", "#2a5d9f"
def box(x, y, w, h, title, sub, ours=False, dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                       fc=BLUE if ours else GREY, ec=BEDGE if ours else EDGE,
                       lw=0.9, ls=(0, (3, 2)) if dashed else "-")
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 3.6, title, ha="center", va="center", fontsize=7.6, fontweight="bold")
    ax.text(x + w/2, y + (h - 6)/2 + 0.4, sub, ha="center", va="center", fontsize=6.4, linespacing=1.25)
def arrow(x1, y1, x2, y2, dashed=False):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333",
                mutation_scale=7, ls=(0, (3, 2)) if dashed else "-"))
X, Wd, Hh, gap = 3, 58, 13.5, 5.0
rows = [
 ("Input", "CCTV video file, RTSP / USB camera,\ncity CCTV stream (HLS), screen capture", False, False),
 ("Pre-processing (optional)", "rain, compression, noise, night,\nglare and blur correction", False, True),
 ("Detection", "YOLO11 (COCO pre-trained)\n1280 px input, confidence 0.12", False, False),
 ("Tracking", "BoT-SORT with low-confidence\nassociation; class vote per track", False, False),
 ("Track post-processing", "track stitching, truncation check,\nframe-freeze check", True, False),
 ("Rule-based reasoning", "8 hazard rules on the last 8 s of tracks;\n10-step fallen-object filter chain", True, False),
 ("Alerts", "video overlay, web console,\ndriver phone (voice), webhook", False, False),
]
y = 136 - 2 - Hh; ys = []
for t, s, o, d in rows:
    box(X, y, Wd, Hh, t, s, o, d); ys.append(y); y -= Hh + gap
for a, b in zip(ys[:-1], ys[1:]):
    arrow(X + Wd/2, a - 0.6, X + Wd/2, b + Hh + 0.6)
# evaluation branch
ex, ew = 71, 27
ey = ys[5] - 2; eh = 2*Hh + gap + 4
ey = ys[6]
box(ex, ey, ew, Hh*2 + gap, "Evaluation", "hand labels with\nNO_ALERT windows\n\ntype-aware scoring:\nrecall, false alarms,\ntype errors,\nunlabelled alerts", True, True)
arrow(X + Wd + 0.6, ys[5] + Hh/2, ex - 0.6, ys[5] + Hh/2, dashed=True)
ax.text((X + Wd + ex)/2, ys[5] + Hh/2 + 2.2, "events", ha="center", fontsize=5.8)
# offline cache note
ax.text(X + Wd + 2, ys[3] - gap/2 - 0.3, "tracks.jsonl\n(offline cache)", ha="left", va="center", fontsize=5.8, style="italic", color="#333333")
# legend
ax.add_patch(FancyBboxPatch((ex, ys[1] + 4), 4, 3, boxstyle="round,pad=0.2", fc=BLUE, ec=BEDGE, lw=0.7))
ax.text(ex + 5.5, ys[1] + 5.5, "main changes\nin this work", fontsize=5.8, va="center")
ax.add_patch(FancyBboxPatch((ex, ys[1] - 3), 4, 3, boxstyle="round,pad=0.2", fc="white", ec=EDGE, lw=0.7, ls=(0, (3, 2))))
ax.text(ex + 5.5, ys[1] - 1.5, "optional /\noffline only", fontsize=5.8, va="center")
fig.savefig(sys.argv[1], dpi=300)
