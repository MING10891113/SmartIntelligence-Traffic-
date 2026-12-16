"""
How much do rain, night, glare, compression and blur hurt the detector, and how much does
src/enhance.py win back? Writes eval/results/enhance.md (report section 4.3).

Method
  1. Sample N frames from each clean video.
  2. Reference = what YOLO finds on the clean frame (conf 0.25).
  3. Degrade each frame (scripts/degrade.py) and run YOLO (conf 0.15, as the system does) on
     a) the degraded frame, b) the degraded frame after --enhance auto,
     c) after the matching single step (best case if auto picks right).
  4. Recall = share of reference boxes found again (IoU >= 0.5, same class group);
     extra = boxes per frame that match no reference box (likely false detections).
The clean frame also goes through auto mode, to check that it changes nothing there.

    python scripts/eval_enhance.py                       # default videos, 16 frames each
    python scripts/eval_enhance.py --videos a.mp4 b.mp4 --frames 24 --model yolo11m.pt
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import enhance as E          # noqa: E402
from degrade import KINDS, degrade   # noqa: E402

CLASSES = [0, 1, 2, 3, 5, 7, 15, 16, 17, 18, 19]
GROUP = {0: "person", 1: "two", 3: "two", 2: "veh", 5: "veh", 7: "veh"}   # car/bus/truck are often swapped
STEP_FOR = {"rain": ("rain",), "night": ("night",), "glare": ("night", "glare"), "jpeg": ("jpeg",), "blur": ("blur",),
            "noise0002": ("noise",), "noise0005": ("noise",), "noise0010": ("noise",)}
DEFAULT = ["data/third_person/Data_7.mp4", "data/third_person/Data_2.mp4", "data/v010_nara_deer.mp4"]


def frames_from(path, n, width=1280):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / n))
        ok, f = cap.read()
        if not ok:
            continue
        if f.shape[1] > width:
            f = cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1])), interpolation=cv2.INTER_AREA)
        out.append(f)
    if not out:
        raise SystemExit(f"cannot read frames from {path} (missing file, or a codec OpenCV lacks such as AV1)")
    return out


def detect(model, img, conf, imgsz):
    r = model.predict(img, conf=conf, imgsz=imgsz, classes=CLASSES, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def score(ref, got):
    """(found, total reference boxes, extra boxes) with greedy one-to-one matching."""
    rb, rc = ref
    gb, gc = got
    if len(rb) == 0:
        return 0, 0, len(gb)
    if len(gb) == 0:
        return 0, len(rb), 0
    m = iou(rb, gb)
    same = np.array([[GROUP.get(a, a) == GROUP.get(b, b) for b in gc] for a in rc])
    m = np.where(same, m, 0)
    found, used = 0, set()
    for i in np.argsort(-m.max(axis=1)):
        j = int(np.argmax(m[i]))
        if m[i, j] >= 0.5 and j not in used:
            used.add(j)
            found += 1
            m[:, j] = 0
    return found, len(rb), len(gb) - len(used)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", default=DEFAULT)
    ap.add_argument("--frames", type=int, default=16, help="frames per video")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / "enhance.md"))
    a = ap.parse_args()

    model = YOLO(a.model)
    frames = []
    for v in a.videos:
        fs = frames_from(ROOT / v if not Path(v).is_absolute() else v, a.frames)
        frames += [(Path(v).stem, f) for f in fs]
        print(f"{v}: {len(fs)} frames", flush=True)

    rows = ["clean"] + list(KINDS)
    acc = defaultdict(lambda: np.zeros(3))      # (row, variant) -> found, total, extra
    picks = defaultdict(lambda: defaultdict(int))
    cost = defaultdict(list)
    for i, (name, img) in enumerate(frames):
        ref = detect(model, img, 0.25, a.imgsz)
        for row in rows:
            bad = img if row == "clean" else degrade(img, row, seed=i)
            variants = {"as is": bad}
            t0 = time.perf_counter()
            steps = E.choose(E.measure(bad))
            variants["auto"] = E.apply(bad, steps)
            cost["auto"].append(time.perf_counter() - t0)
            picks[row]["+".join(steps) or "none"] += 1
            if row != "clean":
                t0 = time.perf_counter()
                variants["right step"] = E.apply(bad, STEP_FOR[row])
                cost["+".join(STEP_FOR[row])].append(time.perf_counter() - t0)
            for k, im in variants.items():
                acc[row, k] += score(ref, detect(model, im, 0.15, a.imgsz))
        if (i + 1) % 8 == 0:
            print(f"  {i + 1}/{len(frames)} frames", flush=True)

    def cell(row, k):
        f, t, x = acc[row, k]
        return f"{100 * f / max(t, 1):.0f}% · {x / len(frames):.1f}"

    lines = [
        "# Image clean-up before YOLO: synthetic degradation test",
        "",
        f"Generated by `scripts/eval_enhance.py`. {len(frames)} frames from {', '.join(Path(v).name for v in a.videos)}; "
        f"model {a.model} at {a.imgsz} px on CPU.",
        "Reference = YOLO on the clean frame (conf 0.25). Each cell: **recall of reference boxes · extra boxes per frame** "
        "(YOLO conf 0.15, IoU ≥ 0.5, same class group).",
        "",
        "| Condition | As is | `--enhance auto` | Right step only | Auto chose (frames) |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        chose = ", ".join(f"{k} {v}" for k, v in sorted(picks[row].items(), key=lambda kv: -kv[1]))
        right = cell(row, "right step") if row != "clean" else "—"
        lines.append(f"| {row} | {cell(row, 'as is')} | {cell(row, 'auto')} | {right} | {chose} |")
    lines += ["", "Time per frame for the clean-up (measure + steps, CPU, " +
              f"{frames[0][1].shape[1]}×{frames[0][1].shape[0]} and similar):", ""]
    lines.append("| Steps | ms (median) |")
    lines.append("|---|---|")
    for k, v in cost.items():
        lines.append(f"| {k} | {1000 * np.median(v):.1f} |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
