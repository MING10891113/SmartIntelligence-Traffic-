"""Score an events.json against a hand-labelled ground-truth file (e.g. v3_gt.json, eval/gt/*.json).

  hit        : a GT event has at least one alert of a matching type inside [t0 - 0.5, t1 + 0.5]
  wrong type : an alert inside a GT event's window whose type does not fit that event
               (e.g. an "accident" fired on a deer) - counted as a false alarm
  FP         : an alert inside a must_not_alert window
  extra      : alerts matching no GT event (unlabelled - may be fine or may be FPs; review by eye)

Matching types (an alert may answer several kinds of event):
  ACCIDENT, MOTO_CRASH, HARD_DECEL   any of the three (the system's crash family)
  MOTO_CRASH                         also FOREIGN_OBJECT ("fallen cargo or a fallen rider")
  FOREIGN_OBJECT / CARGO_SPILL       FOREIGN_OBJECT
  other kinds                        the same kind

--any-kind scores like the old version (any alert in the window is a hit).

Usage: python3 eval_gt.py --gt v3_gt.json --events outputs/own/v3_annotated_alerts.events.json
"""
import argparse
import json

CRASH = {"ACCIDENT", "MOTO_CRASH", "HARD_DECEL"}
FITS = {
    "ACCIDENT": CRASH,
    "HARD_DECEL": CRASH,
    "MOTO_CRASH": CRASH | {"FOREIGN_OBJECT"},
    "FOREIGN_OBJECT": {"FOREIGN_OBJECT"},
    "CARGO_SPILL": {"FOREIGN_OBJECT"},
}

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True)
ap.add_argument("--events", required=True)
ap.add_argument("--any-kind", action="store_true", help="any alert in the window counts (old scoring)")
args = ap.parse_args()

gt = json.load(open(args.gt))
ev = json.load(open(args.events))
used, wrong = set(), set()


def fits(gt_kind, alert_kind):
    return args.any_kind or alert_kind in FITS.get(gt_kind, {gt_kind})


print("GT events")
hits = 0
for g in gt["events"]:
    m = [i for i, e in enumerate(ev) if g["t0"] - 0.5 <= e["t"] <= g["t1"] + 0.5]
    good = [i for i in m if fits(g["kind"], ev[i]["kind"])]
    used.update(m)
    wrong.update(i for i in m if i not in good)
    ok = bool(good)
    hits += ok
    detail = ", ".join(f"{ev[i]['t']:.1f}s {ev[i]['kind']}" + ("" if i in good else " (wrong type)") for i in m)
    print(f"  {'HIT ' if ok else 'MISS'} {g['t0']:6.1f}-{g['t1']:<6.1f} {g['kind']:<12} {g['desc']}  {detail}")
# an alert that also fits another event in its window is not "wrong"
wrong = {i for i in wrong if not any(g["t0"] - 0.5 <= ev[i]["t"] <= g["t1"] + 0.5 and fits(g["kind"], ev[i]["kind"])
                                     for g in gt["events"])}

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

print(f"\nSUMMARY  recall {hits}/{len(gt['events'])}   false alarms in labelled windows {fps}   "
      f"wrong-type alerts {len(wrong)}   unlabelled alerts {len(extra)}")
