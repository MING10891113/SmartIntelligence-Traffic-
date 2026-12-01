"""Turn a tracks.jsonl from src/detect_track.py into a per-second table of what
is on screen, so annotators do not have to count vehicles by hand.

Each row = one second of video: how many distinct track IDs of each class were
visible during that second, plus the objects that appeared for the first time.

Usage:
  python scripts/tracks_per_second.py --tracks outputs/v003_annotated.tracks.jsonl \
         --out eval/annotations/v003_per_second.csv
"""
import argparse
import csv
import json
from collections import defaultdict

COLUMNS = ["car", "motorcycle", "bus", "truck", "bicycle", "person"]
ANIMALS = {"cat", "dog", "horse", "sheep", "cow"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-frames", type=int, default=2,
                    help="ignore tracks seen in fewer frames than this overall (flicker / false detections)")
    args = ap.parse_args()

    seen = defaultdict(lambda: defaultdict(set))   # second -> class -> {ids}
    frames_per_id, cls_of = defaultdict(int), {}
    with open(args.tracks, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            frames_per_id[r["id"]] += 1
            cls_of[r["id"]] = r["cls"]
            seen[int(r["t"])][r["cls"]].add(r["id"])

    keep = {tid for tid, n in frames_per_id.items() if n >= args.min_frames}
    last = max(seen) if seen else -1
    already = set()
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["second", "time", *COLUMNS, "animal", "new_ids"])
        for s in range(last + 1):
            by_cls = {c: ids & keep for c, ids in seen.get(s, {}).items()}
            animals = set().union(*(ids for c, ids in by_cls.items() if c in ANIMALS)) if by_cls else set()
            ids_now = set().union(*by_cls.values()) if by_cls else set()
            new = sorted(ids_now - already)
            already |= ids_now
            w.writerow([s, f"{s // 60}:{s % 60:02d}", *(len(by_cls.get(c, ())) for c in COLUMNS), len(animals),
                        " ".join(f"{cls_of[i]}#{i}" for i in new)])
    print(f"wrote {last + 1} seconds to {args.out} ({len(keep)} tracks kept)")


if __name__ == "__main__":
    main()
