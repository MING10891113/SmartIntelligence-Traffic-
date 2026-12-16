"""
Split a compilation video (many camera clips back to back) into one file per clip.

Cuts are found the same way realtime.py finds them: the picture changes far more from one
frame to the next than it has been changing lately. Still frames (title cards, black screens)
and very short pieces are left out.

    python scripts/split_clips.py compilation.mp4                 # -> compilation_clips/clip01.mp4 ...
    python scripts/split_clips.py w10.mp4 --out data/weather --prefix w10_ --min-s 4
    python scripts/split_clips.py w10.mp4 --dry-run               # only list the cuts

Also writes clips.csv (start, end, length, kept or why skipped) next to the clips, so the
times can be checked against the original and copied into the labels.
"""
import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np

CUT_DIFF = 25.0      # mean grey-level change between two frames (64x36 thumbnails) ...
CUT_RATIO = 4.0      # ... and this many times the recent typical change
STILL_DIFF = 0.15    # a piece whose busiest moments (95th percentile change) stay below this is a still
                     # (title card, black screen); a quiet camera still has passing cars and noise


def find_cuts(path, cut_diff=CUT_DIFF, cut_ratio=CUT_RATIO):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cuts, motion = [0], []
    prev, recent, i = None, deque(maxlen=int(fps)), 0
    seg = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            d = float(np.mean(np.abs(g - prev)))
            med = float(np.median(recent)) if recent else d
            if d > cut_diff and d > cut_ratio * max(med, 2.0) and i - cuts[-1] > fps * 0.5:
                cuts.append(i)
                motion.append(float(np.percentile(seg, 95)) if seg else 0.0)
                recent.clear()
                seg = []
            else:
                recent.append(d)
                seg.append(d)
        prev = g
        i += 1
    cap.release()
    if i == 0:
        raise SystemExit(f"{path}: 0 frames read (missing file, or a codec OpenCV lacks such as AV1; "
                         f"convert with: ffmpeg -i in.mp4 -c:v libx264 out.mp4)")
    motion.append(float(np.percentile(seg, 95)) if seg else 0.0)
    cuts.append(i)
    return fps, i, [(cuts[k], cuts[k + 1], motion[k]) for k in range(len(cuts) - 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", help="folder for the clips (default: <video name>_clips next to the video)")
    ap.add_argument("--prefix", default="clip", help="file name start, e.g. w10_ gives w10_01.mp4")
    ap.add_argument("--min-s", type=float, default=3.0, help="drop pieces shorter than this (seconds)")
    ap.add_argument("--cut-diff", type=float, default=CUT_DIFF, help="lower it if cuts are missed")
    ap.add_argument("--keep-still", action="store_true", help="also keep still pieces (title cards)")
    ap.add_argument("--dry-run", action="store_true", help="list the pieces, write nothing")
    a = ap.parse_args()

    src = Path(a.video)
    fps, n, pieces = find_cuts(src, a.cut_diff)
    out = Path(a.out) if a.out else src.with_name(src.stem + "_clips")
    print(f"{src.name}: {n} frames, {n / fps:.1f} s, {len(pieces)} pieces")

    plan = []
    for s, e, m in pieces:
        length = (e - s) / fps
        why = "kept"
        if length < a.min_s:
            why = f"too short (<{a.min_s:g} s)"
        elif m < STILL_DIFF and not a.keep_still:
            why = "still picture (title card / black)"
        plan.append([s, e, length, m, why])
    k = 0
    for p in plan:
        if p[4] == "kept":
            k += 1
            p.append(f"{a.prefix}{k:02d}.mp4")
        else:
            p.append("")
        print(f"  {p[0] / fps:7.1f}-{p[1] / fps:7.1f} s  {p[2]:6.1f} s  motion {p[3]:5.2f}  {p[4]}  {p[5]}")
    if a.dry_run or k == 0:
        return

    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keep = {p[0]: p for p in plan if p[5]}
    writer, end, i = None, -1, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in keep:
            writer = cv2.VideoWriter(str(out / keep[i][5]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            end = keep[i][1]
        if writer is not None:
            writer.write(f)
            if i + 1 >= end:
                writer.release()
                writer = None
        i += 1
    if writer is not None:
        writer.release()
    cap.release()

    with open(out / "clips.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "start_s", "end_s", "length_s", "motion", "result"])
        for s, e, length, m, why, name in plan:
            wr.writerow([name, f"{s / fps:.2f}", f"{e / fps:.2f}", f"{length:.2f}", f"{m:.2f}", why])
    print(f"{k} clips -> {out}  (list: {out / 'clips.csv'})")


if __name__ == "__main__":
    main()
