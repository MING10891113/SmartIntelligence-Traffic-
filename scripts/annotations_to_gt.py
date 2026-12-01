"""Convert the team's annotation sheets (events.csv + videos.csv) into one
ground-truth JSON per video, in the same format as eval/v3_gt.json, so they can
be scored with eval/eval_gt.py.  Format: docs/annotation-format.md

Usage:
  python scripts/annotations_to_gt.py --events eval/annotations/events.csv \
         --videos eval/annotations/videos.csv --out eval/gt/
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

KINDS = {"ACCIDENT", "MOTO_CRASH", "HARD_DECEL", "FOREIGN_OBJECT", "ANIMAL_ON_ROAD",
         "EMERGENCY_VEHICLE", "COLLISION_RISK", "LOSS_OF_CONTROL", "NO_ALERT", "OTHER"}


def parse_time(s: str) -> float:
    """'1:02.5' -> 62.5, '62.5' -> 62.5, '1:02:03' -> 3723."""
    s = s.strip()
    if not re.fullmatch(r"\d+(:\d{1,2}){0,2}(\.\d+)?", s):
        raise ValueError(f"bad time '{s}' (use m:ss or m:ss.s)")
    sec = 0.0
    for part in s.split(":"):
        sec = sec * 60 + float(part)
    return round(sec, 3)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Google Sheets / Excel BOM
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--videos", help="videos.csv (optional; adds metadata and flags unfinished videos)")
    ap.add_argument("--out", default="eval/gt")
    args = ap.parse_args()

    videos = {v["video_id"]: v for v in read_csv(args.videos)} if args.videos else {}
    per_video = defaultdict(lambda: {"events": [], "must_not_alert": []})
    errors = []

    for n, row in enumerate(read_csv(args.events), start=2):   # row 1 is the header
        if not any(row.values()):
            continue
        vid, kind = row.get("video_id", ""), row.get("kind", "").upper()
        try:
            t0, t1 = parse_time(row.get("start", "")), parse_time(row.get("end", ""))
        except ValueError as e:
            errors.append(f"events row {n}: {e}")
            continue
        if not vid:
            errors.append(f"events row {n}: missing video_id")
            continue
        if kind not in KINDS:
            errors.append(f"events row {n}: unknown kind '{row.get('kind')}' (allowed: {', '.join(sorted(KINDS))})")
            continue
        if t1 < t0:
            errors.append(f"events row {n}: end {row['end']} is before start {row['start']}")
            continue
        if videos and vid not in videos:
            errors.append(f"events row {n}: video_id '{vid}' is not in videos.csv")
        item = {"id": f"{vid}_{n}", "t0": t0, "t1": t1, "desc": row.get("desc", "")}
        for key in ("objects", "position", "direction", "annotator", "note"):
            if row.get(key):
                item[key] = row[key]
        if kind == "NO_ALERT":
            per_video[vid]["must_not_alert"].append(item)
        else:
            per_video[vid]["events"].append({**item, "kind": kind})

    if errors:
        print("Fix these rows first:", *errors, sep="\n  ", file=sys.stderr)
        sys.exit(1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for vid in sorted(set(per_video) | set(videos)):
        meta = videos.get(vid, {})
        if meta and meta.get("status") not in ("done", "checked"):
            print(f"  skip {vid}: status is '{meta.get('status') or 'empty'}', not done/checked")
            continue
        gt = per_video[vid]
        gt["events"].sort(key=lambda e: e["t0"])
        gt["must_not_alert"].sort(key=lambda e: e["t0"])
        doc = {"_note": f"{vid} ground truth from events.csv (times = original video timeline, seconds)",
               "video": meta, **gt}
        path = out / f"{vid}_gt.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {path}: {len(gt['events'])} events, {len(gt['must_not_alert'])} no-alert windows")


if __name__ == "__main__":
    main()
