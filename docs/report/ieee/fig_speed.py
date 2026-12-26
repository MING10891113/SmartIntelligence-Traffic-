"""Figure: speed of the car in the Data_2 tree crash, before and after track stitching.

usage (from the repo root):
    # from detection tracks (outputs/ is not in git; make them with scripts/run_pipeline.py):
    python docs/report/ieee/fig_speed.py --tracks outputs/data2_now/data2_annotated.tracks.jsonl
    # or redraw from the saved series:
    python docs/report/ieee/fig_speed.py --csv docs/report/ieee/fig_speed.csv

Speeds use the same code as the rules (src/reason.py: stitch, smooth_speed and the 3-sample
median); windows that span the re-join are left out, as in fixed_camera_events. The structure /
occlusion truncation check is not applied here, so a few samples the rules would drop are shown.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OLD_ID, NEW_ID = 185, 278      # Data_2 tree crash: the tracker switches ID at the impact
W, H = 1280, 720


def series_from_tracks(path):
    sys.path.insert(0, str(REPO / "src"))
    argv, sys.argv = sys.argv, ["reason"]
    import reason as R
    sys.argv = argv
    rows = [json.loads(l) for l in open(path)]
    segs = {k: [r for r in rows if r["id"] == k] for k in (OLD_ID, NEW_ID)}
    st = R.stitch(segs, W, H)
    assert list(st) == [OLD_ID], "the two tracks were not stitched"
    r = st[OLD_ID]
    ts = [x["t"] for x in r]
    cs = [((x["xyxy"][0] + x["xyxy"][2]) / 2, (x["xyxy"][1] + x["xyxy"][3]) / 2) for x in r]
    hs = [x["xyxy"][3] - x["xyxy"][1] for x in r]
    raw = [R.smooth_speed(ts, cs, hs, i) for i in range(len(r))]
    for i in range(len(r)):
        j = i
        while j > 0 and ts[i] - ts[j - 1] <= 0.5:
            j -= 1
        if any(x.get("stitch") for x in r[j + 1:i + 1]):
            raw[i] = None
    sp = [None if raw[i] is None else float(np.median([v for v in raw[max(0, i - 1):i + 2] if v is not None]))
          for i in range(len(r))]
    return [(round(t, 3), x["id"], None if v is None else round(v, 3)) for t, x, v in zip(ts, r, sp)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks")
    ap.add_argument("--csv", default=str(HERE / "fig_speed.csv"))
    ap.add_argument("--out", default=str(HERE / "fig_speed.png"))
    a = ap.parse_args()
    if a.tracks:
        data = series_from_tracks(a.tracks)
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "track_id", "speed_box_heights_per_s"])
            for row in data:
                w.writerow(["" if v is None else v for v in row])
    else:
        with open(a.csv) as f:
            data = [(float(t), int(i), float(v) if v else None) for t, i, v in list(csv.reader(f))[1:]]

    t = np.array([d[0] for d in data]); ids = np.array([d[1] for d in data])
    v = np.array([np.nan if d[2] is None else d[2] for d in data])
    pre = (ids == OLD_ID) & (t >= 6.0)
    kp = np.nanargmax(np.where(pre, v, -1)); peak, tpk = v[kp], t[kp]
    t_join = t[ids == NEW_ID][0]
    lost = t[(ids == NEW_ID) & np.isnan(v)]
    # the gap in detections after the re-join (car hidden by the tree and dust)
    gap_lo = t[ids == NEW_ID][np.argmax(np.diff(t[ids == NEW_ID]))]
    gap_hi = t[ids == NEW_ID][np.argmax(np.diff(t[ids == NEW_ID])) + 1]

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(3.3, 1.75), dpi=300)
    ax.axvspan(gap_lo, gap_hi, color="0.88", lw=0)
    ax.text((gap_lo + gap_hi) / 2, 1.15, "not\ndetected", ha="center", va="center", fontsize=6.5, color="0.35")
    ax.plot(t[ids == OLD_ID], v[ids == OLD_ID], color="black", lw=1.2, label=f"#{OLD_ID} (before switch)")
    ax.plot(t[ids == NEW_ID], v[ids == NEW_ID], color="#1f5fbf", lw=1.2, label=f"#{NEW_ID} (re-joined)")
    ax.axhline(0.3 * peak, color="0.3", lw=0.7, ls="--")
    ax.text(12.9, 0.3 * peak + 0.06, "30% of peak", ha="right", fontsize=6.5, color="0.3")
    ax.plot([tpk], [peak], "o", color="black", ms=3)
    ax.text(tpk - 0.12, peak + 0.02, "peak", ha="right", va="bottom", fontsize=6.5)
    # first samples after the car re-appears: its box changes size, which is not motion
    i0 = np.where((ids == NEW_ID) & ~np.isnan(v))[0][0]
    ax.annotate("box re-appears\n(size change)", (t[i0], v[i0]), xytext=(t[i0] + 0.35, v[i0] - 0.25),
                fontsize=6.5, color="0.35", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="0.35"))
    ax.axvline(t_join, color="#c0392b", lw=0.7, ls=":")
    ax.text(t_join + 0.05, peak * 1.07, f"ID switch #{OLD_ID}→#{NEW_ID}", fontsize=6.5, color="#c0392b", va="top")
    ax.set_xlim(6.0, 13.0); ax.set_ylim(0, peak * 1.08)
    ax.set_xlabel("Time in Data_2 (s)"); ax.set_ylabel("Speed (box heights/s)")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.5, frameon=False, bbox_to_anchor=(1.0, 0.62))
    fig.tight_layout(pad=0.3)
    fig.savefig(a.out)
    print(f"peak {peak:.2f} at {tpk:.2f} s; switch at {t_join:.2f} s; gap {gap_lo:.2f}-{gap_hi:.2f} s -> {a.out}")


if __name__ == "__main__":
    main()
