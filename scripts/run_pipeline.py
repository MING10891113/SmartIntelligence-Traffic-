"""One-command pipeline: detection & tracking, then reasoning & alerts.

Runs src/detect_track.py and src/reason.py in sequence with the settings we use
for each camera type, so teammates don't have to remember the flags.

Usage (from the repo root):
    python scripts/run_pipeline.py data/intersection.mp4                 # fixed CCTV camera
    python scripts/run_pipeline.py data/dashcam.mp4 --camera dashcam     # dash camera
    python scripts/run_pipeline.py data/intersection.mp4 --north-deg 90  # compass directions
    python scripts/run_pipeline.py data/intersection.mp4 --skip-detect   # re-run rules only

Outputs (default outputs/<video name>/):
    <name>_annotated.mp4            boxes + track IDs
    <name>_annotated.tracks.jsonl   per-frame tracks (input of the reasoning step)
    <name>_alerts.mp4               alert video with Chinese text overlays
    <name>_alerts.events.json       list of detected events
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Settings per camera type (see README "使用方式").
PRESETS = {
    "cctv":    dict(imgsz=1280, conf=0.12, tracker="botsort_lowconf.yaml", moving=False),
    "dashcam": dict(imgsz=640,  conf=0.15, tracker="botsort_tuned.yaml",   moving=True),
}


def run(cmd):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    rc = subprocess.call([str(c) for c in cmd])
    if rc != 0:
        sys.exit(f"step failed (exit {rc})")
    print(f"done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--camera", choices=PRESETS, default="cctv", help="cctv = fixed camera (default), dashcam = moving")
    ap.add_argument("--out-dir", default=None, help="default: outputs/<video name>/")
    ap.add_argument("--model", default="yolo11m.pt", help="YOLO weights (downloaded automatically on first run)")
    ap.add_argument("--stride", type=int, default=2, help="process every Nth frame (2 halves the run time)")
    ap.add_argument("--max-frames", type=int, default=None, help="stop early, for a quick test")
    ap.add_argument("--north-deg", type=float, default=None,
                    help="image direction of north (0 = up, clockwise) for compass directions")
    ap.add_argument("--no-foreign", action="store_true", help="skip the fallen-object detector (faster)")
    ap.add_argument("--ev-appearance-alerts", action="store_true",
                    help="alert on emergency-vehicle appearance alone (more false alarms)")
    ap.add_argument("--lang", choices=["en", "zh"], default="en", help="language of the alert text on the video")
    ap.add_argument("--skip-detect", action="store_true", help="reuse existing tracks; only re-run the rules")
    ap.add_argument("--enhance", default="off",
                    help="clean up frames before YOLO: off, auto, or rain,jpeg,night,glare,blur (src/enhance.py)")
    args = ap.parse_args()

    video = Path(args.video).resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")
    sys.path.insert(0, str(ROOT / "src"))
    from videocheck import require_readable
    require_readable(video)                     # before minutes of work on a file that reads as 0 frames
    p = PRESETS[args.camera]
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "outputs" / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = out_dir / f"{video.stem}_annotated.mp4"
    tracks = annotated.with_suffix(".tracks.jsonl")
    alerts = out_dir / f"{video.stem}_alerts.mp4"
    py = sys.executable

    if not args.skip_detect:
        cmd = [py, ROOT / "src" / "detect_track.py", "--source", video, "--model", args.model,
               "--stride", args.stride, "--imgsz", p["imgsz"], "--conf", p["conf"],
               "--tracker", ROOT / "configs" / p["tracker"], "--out", annotated]
        if args.max_frames:
            cmd += ["--max-frames", args.max_frames]
        if p["moving"]:
            cmd.append("--moving-camera")
        if args.enhance != "off":
            cmd += ["--enhance", args.enhance]
        run(cmd)
    elif not tracks.exists():
        sys.exit(f"--skip-detect given but no tracks file: {tracks}")

    cmd = [py, ROOT / "src" / "reason.py", "--video", video, "--tracks", tracks,
           "--stride", args.stride, "--out", alerts, "--lang", args.lang]
    if p["moving"]:
        cmd.append("--moving-camera")
    if args.north_deg is not None:
        cmd += ["--north-deg", args.north_deg]
    if args.no_foreign:
        cmd.append("--no-foreign")
    if args.ev_appearance_alerts:
        cmd.append("--ev-appearance-alerts")
    run(cmd)

    print(f"\nalert video : {alerts}\nevents      : {alerts.with_suffix('.events.json')}")


if __name__ == "__main__":
    main()
