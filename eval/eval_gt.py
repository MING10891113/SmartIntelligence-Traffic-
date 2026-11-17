"""Score an events.json against a hand-labelled ground-truth file (e.g. v3_gt.json).

  hit   : a GT event has at least one alert inside [t0 - 0.5, t1 + 0.5]
  FP    : an alert inside a must_not_alert window
  extra : alerts matching no GT event (unlabelled - may be fine or may be FPs; review by eye)

Usage: python3 eval_gt.py --gt v3_gt.json --events outputs/own/v3_annotated_alerts.events.json
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True)
ap.add_argument("--events", required=True)
args = ap.parse_args()

gt = json.load(open(args.gt))
ev = json.load(open(args.events))
used = set()

print("GT events")
hits = 0
for g in gt["events"]:
    m = [i for i, e in enumerate(ev) if g["t0"] - 0.5 <= e["t"] <= g["t1"] + 0.5]
    used.update(m)
    ok = bool(m)
    hits += ok
    detail = ", ".join(f"{ev[i]['t']:.1f}s {ev[i]['kind']}" for i in m)
    print(f"  {'HIT ' if ok else 'MISS'} {g['t0']:6.1f}-{g['t1']:<6.1f} {g['kind']:<12} {g['desc']}  {detail}")

print("Must-not-alert windows")
fps = 0
for g in gt.get("must_not_alert", []):
    m = [i for i, e in enumerate(ev) if g["t0"] <= e["t"] <= g["t1"]]
    used.update(m)
    fps += len(m)
    detail = ", ".join(f"{ev[i]['t']:.1f}s {ev[i]['kind']} {ev[i]['ids']}" for i in m)
    print(f"  {'FP  ' if m else 'ok  '} {g['t0']:6.1f}-{g['t1']:<6.1f} {g['desc']}  {detail}")

extra = [e for i, e in enumerate(ev) if i not in used]
print("Unlabelled alerts")
for e in extra:
    print(f"  {e['t']:6.1f}s {e['kind']:<14} {e['ids']}")

print(f"\nSUMMARY  recall {hits}/{len(gt['events'])}   false alarms in labelled windows {fps}   unlabelled alerts {len(extra)}")
