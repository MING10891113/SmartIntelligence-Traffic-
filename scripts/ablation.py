"""Ablation study: switch off one improvement of the reasoning rules at a time and score the result.

For every labelled video (eval/gt/<video_id>_gt.json) it re-runs src/reason.py on the existing
detection tracks (outputs/<name>/<name>_annotated.tracks.jsonl, made by scripts/run_pipeline.py),
once with everything on and once per entry of reason.ABLATIONS (env REASON_ABLATE), and scores
each run with eval/eval_gt.py. Writes a Markdown table.

  python scripts/ablation.py                       # all labelled videos that have tracks
  python scripts/ablation.py --videos data2 v010   # only these
  python scripts/ablation.py --jobs 4 --out eval/results/ablation.md
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reason import ABLATIONS  # noqa: E402

SUMMARY = re.compile(r"recall (\d+)/(\d+)\s+false alarms in labelled windows (\d+)\s+"
                     r"wrong-type alerts (\d+)\s+unlabelled alerts (\d+)")


def videos_registry():
    with open(ROOT / "eval" / "annotations" / "videos.csv", newline="", encoding="utf-8-sig") as f:
        return {r["video_id"]: r for r in csv.DictReader(f)}


def run_one(vid, meta, ablate, tmp):
    video = ROOT / "data" / meta["file_name"]
    stem = video.stem
    tracks = ROOT / "outputs" / stem / f"{stem}_annotated.tracks.jsonl"
    out = Path(tmp) / f"{vid}__{ablate or 'all'}.mp4"
    cmd = [sys.executable, str(ROOT / "src" / "reason.py"), "--video", str(video), "--tracks", str(tracks),
           "--stride", "2", "--no-render", "--out", str(out)]
    if meta.get("camera") == "dashcam":
        cmd.append("--moving-camera")
    env = dict(os.environ, REASON_ABLATE=ablate)
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    res = subprocess.run([sys.executable, str(ROOT / "eval" / "eval_gt.py"),
                          "--gt", str(ROOT / "eval" / "gt" / f"{vid}_gt.json"),
                          "--events", str(out.with_suffix(".events.json"))], capture_output=True, text=True, check=True)
    m = SUMMARY.search(res.stdout)
    return tuple(int(x) for x in m.groups())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", help="video_ids (default: every one with eval/gt and tracks)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / "ablation.md"))
    args = ap.parse_args()

    reg = videos_registry()
    vids = []
    for vid in args.videos or sorted(reg):
        meta = reg.get(vid)
        stem = Path(meta["file_name"]).stem if meta else ""
        if meta and (ROOT / "eval" / "gt" / f"{vid}_gt.json").exists() and \
                (ROOT / "outputs" / stem / f"{stem}_annotated.tracks.jsonl").exists():
            vids.append(vid)
        else:
            print(f"skip {vid}: needs eval/gt/{vid}_gt.json and outputs/<name>/<name>_annotated.tracks.jsonl")
    configs = [""] + list(ABLATIONS)
    jobs = [(c, v) for c in configs for v in vids]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        results = dict(zip(jobs, pool.map(lambda j: run_one(j[1], reg[j[1]], j[0], tmp), jobs)))

    def cell(r):
        hit, n, fp, wrong, extra = r
        return f"{hit}/{n} · {fp} · {wrong} · {extra}"

    lines = ["# Ablation study", "",
             "Each row switches off one improvement (`REASON_ABLATE=<name>`), everything else on. "
             "Same detection tracks for every row; scored with `eval/eval_gt.py` against `eval/gt/`.", "",
             "Cell = recall · false alarms in no-alert windows · wrong-type alerts · unlabelled alerts. "
             "**Bold** = differs from the full system.", "",
             "| Switched off | What it does | " + " | ".join(vids) + " |",
             "|---|---|" + "---|" * len(vids)]
    for c in configs:
        row = []
        for v in vids:
            txt = cell(results[(c, v)])
            row.append(f"**{txt}**" if c and results[(c, v)] != results[("", v)] else txt)
        lines.append(f"| {c or '(none: full system)'} | {ABLATIONS.get(c, 'all improvements on')} | " + " | ".join(row) + " |")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
