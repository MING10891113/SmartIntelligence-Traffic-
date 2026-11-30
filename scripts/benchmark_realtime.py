"""Measure real-time speed on this computer and suggest a setting.

Runs src/realtime.py on the same video clip with several model / resolution
combinations (every frame, no display) and prints a table of frames per second.

Usage (from the repo root):
    python scripts/benchmark_realtime.py data/intersection.mp4
    python scripts/benchmark_realtime.py data/intersection.mp4 --seconds 20 --start 30
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [("yolo11n.pt", 640), ("yolo11s.pt", 640), ("yolo11s.pt", 960), ("yolo11m.pt", 960), ("yolo11m.pt", 1280)]
TARGET_FPS = 10.0      # enough for every rule (flashing lights need >= 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--seconds", type=float, default=15.0, help="length of the clip to test")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"PyTorch {torch.__version__}  GPU: {gpu or 'none (CPU only)'}\n", flush=True)

    rows = []
    tmp = Path(tempfile.mkdtemp())
    for model, imgsz in CONFIGS:
        if not gpu and model != "yolo11n.pt":
            continue                                   # larger models are far too slow on CPU
        ev = tmp / f"{Path(model).stem}_{imgsz}.jsonl"
        cmd = [sys.executable, str(ROOT / "src" / "realtime.py"), args.video, "--model", model,
               "--imgsz", str(imgsz), "--every-frame", "--start", str(args.start),
               "--duration", str(args.seconds), "--device", args.device, "--events", str(ev)]
        print(f"testing {model} @ {imgsz} ...", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        summ = ev.with_suffix(".summary.json")
        if r.returncode != 0 or not summ.exists():
            print(r.stdout[-800:], r.stderr[-1500:])
            rows.append((model, imgsz, None, None))
            continue
        s = json.loads(summ.read_text())
        rows.append((model, imgsz, s["fps"], s["latency_ms_median"]))

    print("\nmodel        imgsz   frames/s")
    for model, imgsz, fps, _ in rows:
        print(f"{model:<12} {imgsz:>5}   {'failed' if fps is None else f'{fps:6.1f}'}")
    ok = [r for r in rows if r[2] and r[2] >= TARGET_FPS]
    if ok:
        best = ok[-1]                                  # configs are ordered small -> large: largest that keeps up
        print(f"\nsuggested: --model {best[0]} --imgsz {best[1]}  ({best[2]:.1f} frames/s)")
    else:
        print(f"\nnothing reached {TARGET_FPS:.0f} frames/s; use yolo11n with --imgsz 480, or an OpenVINO export on CPU")


if __name__ == "__main__":
    main()
