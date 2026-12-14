"""
Real bad-weather clips with and without --enhance auto (report section 4.3).

There are no box labels for these clips, so this measures what can be measured without them:
  * detection: on frames sampled every --every seconds, how many objects YOLO finds (conf >= 0.25)
    and how sure it is, on the original frame and after the clean-up;
  * alerts: run realtime.py on the whole clip twice (off / auto) and count the alerts.
More detections at the same confidence on a bad-weather frame usually means objects that were
missed before; it can also mean false boxes, so the alert counts and a look at the frames matter.

    python scripts/eval_weather.py --clips data/weather/*.mp4
    python scripts/eval_weather.py --clips data/weather/*.mp4 --no-alerts     # detection only, fast
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import enhance as E   # noqa: E402

CLASSES = [0, 1, 2, 3, 5, 7, 15, 16, 17, 18, 19]


def detect_stats(model, path, every, imgsz, force=None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(every * fps))
    out = {"off": [], "auto": []}
    steps_seen = {}
    for i in range(step // 2, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        steps = force if force else E.choose(E.measure(f))
        key = "+".join(steps) or "none"
        steps_seen[key] = steps_seen.get(key, 0) + 1
        for mode, img in (("off", f), ("auto", E.apply(f, steps))):
            r = model.predict(img, conf=0.25, imgsz=imgsz, classes=CLASSES, verbose=False)[0]
            c = r.boxes.conf.cpu().numpy()
            out[mode].append((len(c), float(c.mean()) if len(c) else 0.0))
    cap.release()
    if not out["off"]:
        raise SystemExit(f"{path}: no frames read")
    res = {"frames": len(out["off"]), "auto chose": steps_seen}
    for mode, v in out.items():
        a = np.array(v)
        res[mode] = {"boxes per frame": round(float(a[:, 0].mean()), 2),
                     "mean conf": round(float(a[a[:, 0] > 0, 1].mean()) if (a[:, 0] > 0).any() else 0.0, 3)}
    return res


def alerts(path, mode, model, imgsz, stride, tmp):
    ev = tmp / f"{Path(path).stem}_{mode}.jsonl"
    cmd = [sys.executable, str(ROOT / "src" / "realtime.py"), str(path), "--model", model, "--imgsz", str(imgsz),
           "--device", "cpu", "--every-frame", "--stride", str(stride), "--enhance", mode, "--events", str(ev)]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    rows = [json.loads(x) for x in ev.read_text(encoding="utf-8").splitlines() if x.strip()] if ev.exists() else []
    return [(round(r.get("t", 0), 1), r.get("kind", "?")) for r in rows if r.get("type", "alert") != "stats"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--every", type=float, default=2.0, help="seconds between sampled frames")
    ap.add_argument("--stride", type=int, default=3, help="realtime.py --stride for the alert runs")
    ap.add_argument("--no-alerts", action="store_true")
    ap.add_argument("--force", default=None,
                    help="use these steps instead of auto, e.g. night or night,glare (detection only)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / "weather_real.json"))
    a = ap.parse_args()

    model = YOLO(a.model)
    tmp = Path(__import__("tempfile").mkdtemp(prefix="eval_weather_"))   # per-run event logs
    results = {}
    for c in a.clips:
        name = Path(c).stem
        r = detect_stats(model, c, a.every, a.imgsz, E.parse(a.force) if a.force else None)
        if not a.no_alerts:
            r["alerts off"] = alerts(c, "off", a.model, a.imgsz, a.stride, tmp)
            r["alerts auto"] = alerts(c, "auto", a.model, a.imgsz, a.stride, tmp)
        results[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
