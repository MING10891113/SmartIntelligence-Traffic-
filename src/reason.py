"""
Intelligent Traffic Video Analytics - Module 2 prototype: situational reasoning + alerts.

Reads the per-frame track dump written by detect_track.py (<name>.tracks.jsonl),
derives events from trajectories, writes an events timeline (JSON) and renders an
alert-overlay video. No neural network runs here, so the rules can be tuned and
re-run in seconds.

Two rule sets, chosen by camera type:

  Fixed camera (CCTV)
    SUDDEN_STOP  a vehicle that was clearly moving comes to a halt within ~1.5 s
                 and stays stopped. Parked cars never qualify because they were
                 never moving, which is what the plain "stationary" flag got wrong.
    ACCIDENT     a SUDDEN_STOP whose box overlaps another road user at the moment
                 it stops (contact, not just a red light).

  Moving camera (dashcam)
    LOSS_OF_CONTROL a vehicle ahead suddenly turns sideways: its box aspect ratio
                    (w/h) jumps by >50% within 0.6 s and stays there. Ego-motion
                    shifts and scales boxes but barely changes their shape, so this
                    survives a moving camera.
    COLLISION_RISK  monocular time-to-collision from how fast a road user's box
                    grows: TTC ~= h / (dh/dt). Pixel motion is mostly ego-motion on
                    a dashcam, so box growth (closing speed) is the usable signal.

Speeds are normalised by box height (box-heights per second) so the same
thresholds work for near and far objects and at any resolution.

Usage:
    python src/reason.py --video data/intersection.mp4 --tracks outputs/intersection_annotated.tracks.jsonl --stride 2 --north-deg 0
    python src/reason.py --video data/dashcam.mp4 --tracks outputs/dashcam_annotated.tracks.jsonl --stride 2 --moving-camera
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VEHICLES = {"car", "truck", "bus", "motorcycle"}
ROAD_USERS = VEHICLES | {"person", "bicycle"}

# fixed-camera thresholds (box-heights per second)
V_FAST = 1.0          # peak speed before the event
DECEL_FRAC = 0.30     # speed must fall below 30% of that peak ...
DECEL_WITHIN_S = 0.6  # ... within this long (a red-light stop takes seconds)
STAY_SLOW_S = 1.5     # and stay low for this long afterwards
STAY_FRAC = 0.40      # (median over that window below 40% of peak)
V_MOVING = 0.6        # clearly moving
V_STOPPED = 0.12      # effectively stationary
STOP_WITHIN_S = 1.5   # moving -> stopped must happen this fast to count as "sudden"
STAY_STOPPED_S = 1.0  # and it must stay stopped this long
MIN_TRACK_S = 1.5
MIN_H_FRAC = 0.06     # cars/trucks/buses: ignore far-away boxes (a few px of jitter = big normalised speed)
MIN_H_FRAC_2W = 0.035 # riders and two-wheelers are smaller; their crashes happen far away too
STATIC_TRAVEL_BH = 1.0  # a track whose centre never moves more than this many box-heights is static
                        # (parked scooters, road fixtures, tree branches): no alerts, not drawn
REAL_TRAVEL_BH = 0.8    # before a hard decel the object must actually have travelled this far
                        # in the preceding second (rules out jitter that only *looks* fast)
V_FAST_RIDER = 1.5      # a person must be moving at rider speed, not walking, to count
TWO_WHEEL = {"motorcycle", "bicycle"}
RIDER_ON_BIKE = 0.3  # a "person" crash needs a motorcycle/bicycle under them in this share of the looks before
SETTLE_S = 0.5        # ignore the first moments of a track/shot while the tracker settles
SIZE_JUMP = 0.25      # a box that grows/shrinks this much from one sample to the next (<= 0.25 s) has merged with
                      # or split from a neighbour; its centre jumps, which is not motion (w07_01 161.7 s)
SEEN_BEFORE = 0.7     # the track must have been seen without gaps for this long before the speed peak; in a queue
                      # the tracker hops between cars and picks a track back up mid-"move" (w07_01 208.7 s)
MOVING_FOR_S = 0.5    # "was moving" must hold this long, not a single jittery sample

# dashcam thresholds
TTC_WARN_S = 1.2
TTC_MIN_HEIGHT = 0.10   # box at least 10% of frame height (near enough to matter)
TTC_SUSTAIN = 3         # consecutive processed frames
ASPECT_JUMP = 1.5       # w/h must grow by this factor ...
ASPECT_WIN_S = 0.6      # ... within this window
ASPECT_HOLD_S = 0.5     # ... and stay that wide this long
EV_PROB_ALONE = 0.95    # stricter, for the optional appearance-only alert
EV_PROB = 0.8           # classifier probability to call a vehicle an emergency vehicle
MIN_SHOW_S = 3.0        # a reported object stays boxed at least this long after it has settled
HIST_STEP_S = 0.5       # fallen-object history: one sample every 0.5 s ...
HIST_MIN_AGE_S = 3.0    # ... from 3 s ago (before the object arrived) ...
HIST_MAX_AGE_S = 20.0   # ... back to 20 s ago
HIST_DIFF = 18.0        # mean grey-level difference from that history that counts as "new"
ANIMAL_REPEAT_S = 4.0   # an animal still in view this long after its last alert is reported again
ANIMAL_NEAR_PX = 8       # (at 640x360) a fallen-object candidate this close to an animal's box ...
ANIMAL_LEFT_S = 1.5      # ... within this long is part of the animal or the spot it just left
FO_WARMUP_S = 5.0        # no fallen-object candidates in the first seconds of a shot
CAM_DRIFT_PX = 2.0       # ... or this much against the picture DRIFT_AGE_S ago (slow drift)
DRIFT_AGE_S = 3.0
CAM_SHIFT_PX = 1.0      # (at 640x360) frame-to-frame shift that means the camera itself moved
CONFIRM_S = 1.0         # a fallen-object candidate must still be there this much later
NEAR_VEHICLE_PX = 8     # (at 640x360) a candidate this close to a moving vehicle waits until it has left
DEBUG_FO = bool(__import__("os").environ.get("DEBUG_FO"))
# Ablation study (scripts/ablation.py): REASON_ABLATE=a,b switches off individual improvements and
# restores the earlier behaviour, so each one's contribution can be measured. Empty = everything on.
ABLATE = {x.strip() for x in __import__("os").environ.get("REASON_ABLATE", "").split(",") if x.strip()}
ABLATIONS = {
    "stitch_overlap": "re-join a track whose new ID starts in the same frame (tree crash); small two-wheelers",
    "struct_jump": "structure edge counts as truncation only while the box size jumps (lane lines, kerbs)",
    "occlusion": "box covered by another road user while its size jumps counts as truncation",
    "fo_history": "fallen object must differ from the median of the last 3-20 s",
    "fo_confirm": "fallen object must still be there 1 s later",
    "fo_cam_motion": "pause fallen-object checks while the whole picture moves",
    "fo_near_vehicle": "fallen object must not touch a moving vehicle",
    "animal_repeat": "animal still in view is reported again every 4 s",
}
HOLD_S = 2.0            # keep an alert on screen this long after it last fired

ZH = {"car": "汽車", "truck": "卡車", "bus": "公車", "motorcycle": "機車", "person": "行人", "bicycle": "自行車",
      "cat": "貓", "dog": "狗", "horse": "馬", "sheep": "羊", "cow": "牛", "emergency": "緊急車輛"}
EN = {"car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle", "person": "pedestrian",
      "bicycle": "bicycle", "cat": "cat", "dog": "dog", "horse": "horse", "sheep": "sheep", "cow": "cow",
      "emergency": "emergency vehicle"}
LANG = "en"             # language of alert messages and on-video labels: "en" or "zh" (set_lang / --lang)


def set_lang(lang):
    global LANG
    if lang not in ("en", "zh"):
        raise ValueError(f"unknown language {lang!r} (use en or zh)")
    LANG = lang


def cname(cls):
    """Display name of a class in the current language."""
    return (ZH if LANG == "zh" else EN).get(cls, cls)


ANIMALS = {"cat", "dog", "horse", "sheep", "cow"}
EV_MODEL = Path(__file__).resolve().parent.parent / "models" / "emergency_cls.pt"   # emergency vs ordinary vehicle classifier


def load_font(px):
    for p in ["C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/msjh.ttc",      # Windows: Microsoft JhengHei
              "/System/Library/Fonts/PingFang.ttc",                            # macOS
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
        if Path(p).exists():
            return ImageFont.truetype(p, px, index=3 if p.endswith(".ttc") and "Noto" in p else 0)  # index 3 = TC (Traditional)
    return ImageFont.load_default()


def wrap_text(draw, text, font, max_w, max_lines=2):
    """Break an alert into lines that fit max_w pixels (by word for English, by character
    for Chinese); the last line is cut with an ellipsis if it still does not fit."""
    units = text.split(" ") if " " in text else list(text)
    sep = " " if " " in text else ""
    width = lambda t: draw.textbbox((0, 0), t, font=font)[2]
    lines, cur = [], ""
    for u in units:
        cand = cur + sep + u if cur else u
        if width(cand) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = u
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] += "…"
    while width(lines[-1]) > max_w and len(lines[-1]) > 2:
        lines[-1] = lines[-1][:-2] + "…"
    return "\n".join(lines)


def draw_banners(d, alerts, font, w, h):
    """Red (level 2) / orange (level 1) alert bars along the bottom of the frame."""
    y = h - 12
    for e in alerts[:2]:
        bg = (200, 30, 30, 215) if e["level"] == 2 else (230, 140, 20, 215)
        text = wrap_text(d, e["message"], font, w - 32)
        bbox = d.multiline_textbbox((0, 0), text, font=font, spacing=6)
        bh = bbox[3] - bbox[1] + 20
        y -= bh
        d.rectangle([0, y, w, y + bh], fill=bg)
        d.multiline_text((16, y + 10 - bbox[1]), text, font=font, fill=(255, 255, 255, 255), spacing=6)
        y -= 6


def side_of(cx, width):
    if LANG == "zh":
        return "左側" if cx < width / 3 else ("右側" if cx > 2 * width / 3 else "正前方")
    return "on the left" if cx < width / 3 else ("on the right" if cx > 2 * width / 3 else "in the middle")


def smooth_speed(ts, cs, hs, i, win_s=0.5):
    """Center speed in box-heights/s over the trailing window ending at sample i."""
    j = i
    while j > 0 and ts[i] - ts[j - 1] <= win_s:
        j -= 1
    if j == i:
        return None
    d = np.hypot(cs[i][0] - cs[j][0], cs[i][1] - cs[j][1])
    h = max(1.0, np.median(hs[j:i + 1]))
    # motion toward/away from the camera shows up as scale change, not centre shift
    dh = abs(hs[i] - hs[j])
    return np.hypot(d, 2.0 * dh) / h / (ts[i] - ts[j])


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def r_f(r):
    return r["f"]


def track_class(rows):
    return max(set(r["cls"] for r in rows), key=lambda c: sum(r["conf"] for r in rows if r["cls"] == c))


def is_static(rows):
    xs = [(r["xyxy"][0] + r["xyxy"][2]) / 2 for r in rows]
    ys = [(r["xyxy"][1] + r["xyxy"][3]) / 2 for r in rows]
    h = max(1.0, float(np.median([r["xyxy"][3] - r["xyxy"][1] for r in rows])))
    return np.hypot(max(xs) - min(xs), max(ys) - min(ys)) / h < STATIC_TRAVEL_BH


def on_structure(r, struct_at, width, height):
    """True if one of the box's edges runs along fixed structure (pole, overhead arm):
    the object continues behind it, so the box is truncated just like at the frame edge."""
    if struct_at is None:
        return False
    struct = struct_at(r["f"])[0]
    Hs, Ws = struct.shape
    x1, y1, x2, y2 = r["xyxy"]
    X1, X2 = int(x1 * Ws / width), min(Ws - 1, int(x2 * Ws / width))
    Y1, Y2 = int(y1 * Hs / height), min(Hs - 1, int(y2 * Hs / height))
    if X2 - X1 < 4 or Y2 - Y1 < 4:
        return False
    xs = slice(X1 + (X2 - X1) // 5, X2 - (X2 - X1) // 5 + 1)
    ys = slice(Y1 + (Y2 - Y1) // 5, Y2 - (Y2 - Y1) // 5 + 1)
    edges = [struct[Y1, xs], struct[Y2, xs], struct[ys, X1], struct[ys, X2]]
    return any(e.size and e.mean() > 0.6 for e in edges)


def same_object_split(a, b):
    """Two boxes stacked in one column, touching: one object cut in two by an occluder."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    xover = max(0, min(ax2, bx2) - max(ax1, bx1)) / max(1.0, min(ax2 - ax1, bx2 - bx1))
    gap = max(ay1, by1) - min(ay2, by2)
    return xover > 0.7 and gap < 0.15 * max(ay2 - ay1, by2 - by1)


def _riding(r, by_frame, own_ids):
    """Is a motorcycle or bicycle under this person (rider, not pedestrian)?"""
    x1, y1, x2, y2 = r["xyxy"]
    w = max(1.0, x2 - x1)
    for o in by_frame.get(r["f"], ()):
        if o["id"] in own_ids or o["cls"] not in TWO_WHEEL:
            continue
        ox1, oy1, ox2, oy2 = o["xyxy"]
        xover = max(0, min(x2, ox2) - max(x1, ox1)) / w
        if xover > 0.4 and oy1 < y2 and oy2 > y1 + 0.3 * (y2 - y1):   # bike overlaps the lower body
            return True
    return False


def _struck_by(rows, ts, kp, i, by_frame, own_ids, before_s=1.0, min_speed=0.5):
    """A moving road user whose box overlapped this one between `before_s` before the speed peak and the stop."""
    for k in range(len(rows)):
        if not (ts[kp] - before_s <= ts[k] <= ts[i]):
            continue
        r = rows[k]
        for o in by_frame.get(r["f"], ()):
            if o["id"] in own_ids or o["cls"] not in ROAD_USERS:
                continue
            if iou(r["xyxy"], o["xyxy"]) <= 0.05 or same_object_split(r["xyxy"], o["xyxy"]):
                continue
            # was the other one really moving? compare with its box about 0.5 s earlier; a box that only
            # grows or shrinks (a new track settling, a car partly hidden) does not count as moving
            j = k
            while j > 0 and ts[k] - ts[j] < 0.5:
                j -= 1
            prev = next((p for p in by_frame.get(rows[j]["f"], ()) if p["id"] == o["id"]), None)
            if prev is None or ts[k] - ts[j] < 0.4:
                continue

            def shift(a0, a1, b0, b1):          # both edges moved the same way: the smaller move, signed
                d0, d1 = a1 - a0, b1 - b0
                return 0.0 if d0 * d1 <= 0 else (min(d0, d1) if d0 > 0 else max(d0, d1))
            q, c = prev["xyxy"], o["xyxy"]
            mq, mc = rows[j]["xyxy"], r["xyxy"]
            h = max(1.0, c[3] - c[1])
            dt = ts[k] - ts[j]
            vo = np.array([shift(q[0], c[0], q[2], c[2]), shift(q[1], c[1], q[3], c[3])]) / h / dt
            vm = np.array([shift(mq[0], mc[0], mq[2], mc[2]), shift(mq[1], mc[1], mq[3], mc[3])]) / h / dt
            # the other one moves, and not along with this one: a car following close behind overlaps in the
            # picture too (w07_01 161 s) but heads the same way (9 degrees apart); the ambulance in amb06
            # crossed the car's path (42 degrees)
            so, sm = np.hypot(*vo), np.hypot(*vm)
            if so < min_speed:
                continue
            if sm < min_speed or float(vo @ vm) / (so * sm) < np.cos(np.radians(30)):
                return dict(o, _struck=True)
    return None


def fixed_camera_events(tracks, by_frame, width, height, night=frozenset(), x_bounds=None, struct=None):
    """Fixed camera (CCTV) rules.

    HARD_DECEL / ACCIDENT (cars, trucks, buses)
        speed falls to <30% of its recent peak within 0.6 s and stays low for 1.5 s.
        A crash bleeds off speed in tenths of a second; a red-light stop takes seconds.
        ACCIDENT when it touches another road user at that moment, or when it was
        briefly hidden (track had to be stitched) - impacts, smoke, debris.
    MOTO_CRASH (motorcycles, bicycles, and persons moving at rider speed)
        the same deceleration test with a smaller minimum size, or a sudden change
        of box shape while moving (bike tipping over, rider thrown flat).
    Guards: static tracks never alert; the object must have really travelled before
    the peak (not just jittered); boxes clipped by the frame edge are ignored.
    """
    events = []
    for key, rows in tracks.items():
        cls = track_class(rows)
        rider_like = cls in TWO_WHEEL or cls == "person"
        if cls not in ROAD_USERS or rows[-1]["t"] - rows[0]["t"] < MIN_TRACK_S or is_static(rows):
            continue
        own_ids = {r["id"] for r in rows}
        stitch_ts = [r["t"] for r in rows if r.get("stitch")]
        ts = [r["t"] for r in rows]
        cs = [((r["xyxy"][0] + r["xyxy"][2]) / 2, (r["xyxy"][1] + r["xyxy"][3]) / 2) for r in rows]
        hs = [r["xyxy"][3] - r["xyxy"][1] for r in rows]
        ar = [(r["xyxy"][2] - r["xyxy"][0]) / max(1.0, hs[i]) for i, r in enumerate(rows)]
        def bounds(r):
            if struct is None:
                return 0, width
            _, a, b = struct(r["f"])
            return a * width / 640, b * width / 640
        # a box cut off by the frame/letterbox edge grows as the object enters - that is not motion
        # fixed structure (poles, arms) truncates a box the same way. The structure map also holds
        # lane lines and kerbs, which every car drives over, so an edge on it only counts while
        # the box size actually jumps (Data_2 tree crash: the car was "clipped" its whole approach)
        ws = [r["xyxy"][2] - r["xyxy"][0] for r in rows]
        def jumped(i):
            return i > 0 and (abs(ws[i] / max(1.0, ws[i - 1]) - 1) > STRUCT_JUMP
                              or abs(hs[i] / max(1.0, hs[i - 1]) - 1) > STRUCT_JUMP)
        def occluded(r):
            # another road user covers a good part of the box: what is seen is only part of it
            x1, y1, x2, y2 = r["xyxy"]
            a = max(1.0, (x2 - x1) * (y2 - y1))
            return any(max(0, min(x2, o["xyxy"][2]) - max(x1, o["xyxy"][0])) *
                       max(0, min(y2, o["xyxy"][3]) - max(y1, o["xyxy"][1])) > 0.15 * a
                       for o in by_frame.get(r["f"], ()) if o["id"] not in own_ids and o["cls"] in ROAD_USERS)
        # a box that jumps in size while it runs along structure or behind another road user is
        # being truncated, not moving (v010: a car emerging from behind a pedestrian "braked hard")
        def merged(i):
            return (i > 0 and ts[i] - ts[i - 1] <= 0.25 and "size_jump" not in ABLATE
                    and (abs(ws[i] / max(1.0, ws[i - 1]) - 1) > SIZE_JUMP or abs(hs[i] / max(1.0, hs[i - 1]) - 1) > SIZE_JUMP))
        clip = [merged(i) or r["xyxy"][0] < bounds(r)[0] + 0.01 * width or r["xyxy"][2] > bounds(r)[1] - 0.01 * width
                or r["xyxy"][1] < 0.005 * height or r["xyxy"][3] > 0.99 * height
                or ((jumped(i) or jumped(i + 1) if i + 1 < len(rows) else jumped(i))
                    and (on_structure(r, struct, width, height) or ("occlusion" not in ABLATE and occluded(r))))
                or ("struct_jump" in ABLATE and on_structure(r, struct, width, height)) for i, r in enumerate(rows)]
        raw = [smooth_speed(ts, cs, hs, i) for i in range(len(rows))]
        for i in range(len(rows)):
            j = i
            while j > 0 and ts[i] - ts[j - 1] <= 0.5:
                j -= 1
            # a clipped box, or a window spanning a re-join (the new detection's box differs
            # in size/shape), gives a "speed" that is box change, not motion
            if any(clip[j:i + 1]) or any(r.get("stitch") for r in rows[j + 1:i + 1]):
                raw[i] = None
        sp = [None if raw[i] is None else float(np.median([v for v in raw[max(0, i - 1):i + 2] if v is not None]))
              for i in range(len(rows))]
        min_h = (MIN_H_FRAC_2W if rider_like else MIN_H_FRAC) * height
        v_fast = V_FAST_RIDER if cls == "person" else V_FAST
        cooldown = -1
        for i in range(len(rows)):
            x1, y1, x2, y2 = rows[i]["xyxy"]
            clipped = clip[i]
            if sp[i] is None or ts[i] <= cooldown or ts[i] - ts[0] < SETTLE_S or hs[i] < min_h or clipped:
                continue
            win = [k for k in range(i) if 0 < ts[i] - ts[k] <= DECEL_WITHIN_S and sp[k] is not None]
            if not win:
                continue
            kp = max(win, key=lambda k: sp[k])
            peak = sp[kp]
            if peak < v_fast:
                continue
            # did it really travel in the second before the peak?
            pre = [k for k in range(kp + 1) if ts[kp] - ts[k] <= 1.0]
            # was it really watched over that second, or did the tracker only just pick it (back) up?
            if "continuity" not in ABLATE and ts[kp] - ts[0] >= 1.0:
                step = float(np.median(np.diff(ts)))
                gaps = np.diff([ts[k] for k in pre]) if len(pre) > 1 else [1.0]
                if ts[kp] - ts[pre[0]] < SEEN_BEFORE or max(gaps) > max(0.4, 2.5 * step):
                    continue
            travel = np.hypot(cs[kp][0] - cs[pre[0]][0], cs[kp][1] - cs[pre[0]][1]) / max(1.0, np.median(hs[pre[0]:kp + 1]))
            if travel < REAL_TRAVEL_BH * min(1.0, ts[kp] - ts[pre[0]] + 0.2):
                continue
            decel = sp[i] <= DECEL_FRAC * peak
            # shape change only counts as a fall if the rider also slows sharply and nothing
            # else is covering the box (passing behind a car changes the visible shape too)
            area_i = max(1.0, (x2 - x1) * (y2 - y1))
            covered = any(max(0, min(x2, o["xyxy"][2]) - max(x1, o["xyxy"][0])) *
                          max(0, min(y2, o["xyxy"][3]) - max(y1, o["xyxy"][1])) > 0.15 * area_i
                          for o in by_frame[rows[i]["f"]] if o["id"] not in own_ids)
            reshaped = ar[i] >= 1.6 * min(ar[k] for k in win) or ar[i] <= max(ar[k] for k in win) / 1.6
            fell = rider_like and reshaped and sp[i] <= 0.5 * peak and not covered
            if not (decel or fell):
                continue
            after = [sp[k] for k in range(i, len(rows)) if sp[k] is not None and ts[k] - ts[i] <= STAY_SLOW_S]
            lasted = (ts[min(len(rows) - 1, i + len(after))] - ts[i] >= STAY_SLOW_S * 0.8
                      or rows[-1]["t"] - ts[i] >= STAY_SLOW_S * 0.8)
            # hidden during the stop (impact, debris, a falling tree): while being covered the
            # box jitters, so judge "stayed stopped" on what is seen once it reappears
            rejoin = [st for st in stitch_ts if ts[i] <= st <= ts[i] + STAY_SLOW_S]
            if decel and rejoin:
                s0 = rejoin[0] + 0.5
                seen = [sp[k] for k in range(len(rows)) if sp[k] is not None and s0 <= ts[k] <= s0 + STAY_SLOW_S]
                if len(seen) >= 3:
                    after = seen
                    lasted = lasted or ts[-1] - s0 >= STAY_SLOW_S * 0.8
            if decel and not fell and (not lasted or np.median(after) > STAY_FRAC * peak):
                continue
            # a walking or running pedestrian who stops or crouches is not a rider down
            # (amb06: five MOTO_CRASH alerts on bystanders after the crash)
            if cls == "person" and "rider_bike" not in ABLATE:
                looks = [k for k in range(len(rows)) if ts[i] - 2.0 <= ts[k] <= ts[i]]
                if sum(_riding(rows[k], by_frame, own_ids) for k in looks) < RIDER_ON_BIKE * max(1, len(looks)):
                    continue
            r = rows[i]
            tid = r["id"]
            others = [o for o in by_frame[r["f"]] if o["id"] not in own_ids and o["cls"] in ROAD_USERS]
            hit = max(others, key=lambda o: iou(r["xyxy"], o["xyxy"]), default=None)
            contact = (hit is not None and iou(r["xyxy"], hit["xyxy"]) > 0.05
                       and not same_object_split(r["xyxy"], hit["xyxy"]))
            if not contact and "contact_window" not in ABLATE:
                # the hit is often before the stop: a vehicle that struck this one has moved on by the
                # time it stands still (amb06: the ambulance touches car #115 at 5.6-6.5 s, the car stops at 7.5 s)
                hit = _struck_by(rows, ts, kp, i, by_frame, own_ids) or hit
                contact = hit is not None and hit.get("_struck", False)
            hidden = any(ts[kp] - 0.5 <= st <= ts[i] + STAY_SLOW_S for st in stitch_ts) and r_f(rows[i]) not in night
            where = side_of(cs[i][0], width)
            zh = LANG == "zh"
            name = ("騎士" if zh else "rider") if cls == "person" else cname(cls)
            if rider_like:
                kind, level = "MOTO_CRASH", 2
                if zh:
                    how = "車身／人突然倒下" if fell else "高速中突然停住"
                    msg = f"疑似機車事故：{name} #{tid} 在畫面{where}{how}，可能有騎士倒地。請後方來車減速注意，已通報控制中心。"
                else:
                    how = "suddenly went down" if fell else "stopped abruptly from speed"
                    msg = (f"Possible motorcycle crash: {name} #{tid} {where} {how}; a rider may be down. "
                           f"Traffic behind, slow down. Control centre notified.")
            elif contact:
                kind, level = "ACCIDENT", 2
                msg = (f"疑似事故：{name} #{tid} 在畫面{where}急煞，並與{cname(hit['cls'])} #{hit['id']} 接觸。"
                       f"已通報控制中心，後方來車請減速繞行。" if zh else
                       f"Possible crash: {name} #{tid} braked hard {where} and touched {cname(hit['cls'])} #{hit['id']}. "
                       f"Control centre notified; traffic behind, slow down and go around.")
            elif hidden:
                kind, level = "ACCIDENT", 2
                msg = (f"疑似事故：{name} #{tid} 在畫面{where}高速中急停，且一度被遮蔽（撞擊物／煙塵），"
                       f"研判撞擊路邊物體。已通報控制中心，請後方來車減速。" if zh else
                       f"Possible crash: {name} #{tid} stopped abruptly from speed {where} and was briefly hidden "
                       f"(impact or dust), likely hitting a roadside object. Control centre notified; traffic behind, slow down.")
            else:
                kind, level = "HARD_DECEL", 1
                msg = (f"注意：{name} #{tid} 在畫面{where}急煞停在路中，前方可能有狀況，請減速。" if zh else
                       f"Caution: {name} #{tid} braked hard and stopped in the road {where}; something may be ahead. Slow down.")
            events.append({"t": r["t"], "f": r["f"], "kind": kind, "level": level,
                           "ids": sorted(own_ids) + ([hit["id"]] if contact else []),
                           "speed_from_to_bh_s": [round(peak, 2), round(sp[i], 2)],
                           "decel_s": round(ts[i] - ts[kp], 2), "fell": bool(fell), "message": msg,
                           "_alone": kind in ("ACCIDENT", "HARD_DECEL") and not contact and not rider_like})
            # once a vehicle has crashed it is a wreck: being pushed or towed afterwards is not news
            cooldown = float("inf") if level == 2 else ts[i] + 3.0
    # several vehicles braking at the same moment is a signal turning red, not an incident
    plain = [e for e in events if e["kind"] == "HARD_DECEL"]
    drop = {id(e) for e in plain if sum(abs(o["t"] - e["t"]) <= 1.0 for o in plain) >= 3}
    # two or more vehicles stopping dead at the very same moment without touching anything or each other:
    # the picture glitched (the recording skipped ahead, w07_01 120.7 s) or a signal changed; not two crashes
    if "same_moment" not in ABLATE:
        alone = [e for e in events if e.get("_alone")]
        drop |= {id(e) for e in alone if sum(abs(o["t"] - e["t"]) <= 0.3 for o in alone) >= 2}
    for e in events:
        e.pop("_alone", None)
    return [e for e in events if id(e) not in drop]


def shot_structures(video, stride, cuts, W, H, per_shot=24, by_frame=None):
    """scene_structure() for each shot separately (compilations change camera at every
    cut). Returns a function: processed-frame index -> (struct, x_lo, x_hi)."""
    cap = cv2.VideoCapture(str(video))
    n_proc = int(cap.get(7)) // stride
    bounds = [0] + sorted(cuts) + [n_proc]
    shots = []
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        frames = []
        for k in range(per_shot):
            cap.set(1, int((a + (b - a) * (k + 0.5) / per_shot) * stride))
            ok, fr = cap.read()
            if ok:
                frames.append(cv2.cvtColor(cv2.resize(fr, (W, H)), cv2.COLOR_BGR2GRAY))
        med = np.median(np.stack(frames), axis=0).astype(np.uint8)
        edges = cv2.Canny(cv2.GaussianBlur(med, (3, 3), 0), 60, 150)
        struct = cv2.dilate(edges, np.ones((7, 7), np.uint8)) > 0
        # anything the detector ever called a road user in this shot is not infrastructure
        # (a wreck that sits still for the whole shot would otherwise become "structure")
        # Only where a road user sits for much of the shot (passing traffic under a pole arm
        # must not erase the arm).
        if by_frame is not None:
            vw, vh = cap.get(3), cap.get(4)
            occ = np.zeros((H, W), np.float32)
            for f in range(a, b):
                m = np.zeros((H, W), np.uint8)
                for o in by_frame.get(f, []):
                    x1, y1, x2, y2 = o["xyxy"]
                    m[int(y1 * H / vh):int(y2 * H / vh) + 1, int(x1 * W / vw):int(x2 * W / vw) + 1] = 1
                occ += m
            struct &= occ / max(1, b - a) < 0.3
        cols = np.where(med.mean(axis=0) > 15)[0]
        xl, xr = (int(cols[0]), int(cols[-1])) if len(cols) else (0, W - 1)
        shots.append((a, b, struct, xl, xr))

    def lookup(f):
        for a, b, st, xl, xr in shots:
            if a <= f < b:
                return st, xl, xr
        return shots[-1][2:]
    return lookup


def scene_structure(video, W, H, samples=60):
    """Median background of the whole video, its persistent strong edges (poles, arms,
    lane markings, kerbs) dilated a little, and the columns that hold picture rather
    than letterbox. New-object blobs on fixed structure or touching the letterbox are
    almost always occlusion artefacts, not debris."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(7))
    frames = []
    for k in range(samples):
        cap.set(1, int(n * (k + 0.5) / samples))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(cv2.resize(fr, (W, H)), cv2.COLOR_BGR2GRAY))
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(med, (3, 3), 0), 60, 150)
    struct = cv2.dilate(edges, np.ones((7, 7), np.uint8)) > 0
    cols = np.where(med.mean(axis=0) > 15)[0]
    x_lo, x_hi = (int(cols[0]), int(cols[-1])) if len(cols) else (0, W - 1)
    return struct, x_lo, x_hi


_VERIFIER = None


def looks_like_road_user(frame, box, pad=4.0, conf=0.15):
    """Second look at a candidate: zoom into it and run the detector again. Riders and
    pedestrians waiting at a far stop line are too small for the full-frame pass but
    obvious at 4x zoom; real debris does not turn into a person or a vehicle."""
    global _VERIFIER
    if _VERIFIER is None:
        from ultralytics import YOLO
        _VERIFIER = YOLO("yolo11m.pt")
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1, 40) * pad
    X1, Y1, X2, Y2 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
    crop = frame[Y1:Y2, X1:X2]
    if crop.size == 0:
        return False
    r = _VERIFIER.predict(cv2.resize(crop, (640, 640)), conf=conf, imgsz=640,
                          classes=[0, 1, 2, 3, 5, 7, 9, 11], verbose=False)[0]   # + traffic light, stop sign
    sx, sy = 640 / (X2 - X1), 640 / (Y2 - Y1)
    bx1, by1, bx2, by2 = (x1 - X1) * sx, (y1 - Y1) * sy, (x2 - X1) * sx, (y2 - Y1) * sy
    area = max(1.0, (bx2 - bx1) * (by2 - by1))
    for b in r.boxes.xyxy.tolist():
        inter = max(0, min(b[2], bx2) - max(b[0], bx1)) * max(0, min(b[3], by2) - max(b[1], by1))
        smaller = max(1.0, min(area, (b[2] - b[0]) * (b[3] - b[1])))
        if inter / smaller > 0.5:       # candidate is part of a road user, or a road user sits inside it
            return True                 # (debris merely touching the truck it fell from is kept)
    return False


def foreign_object_events(video, stride, cuts, by_frame, fps_out, static_ids=frozenset()):
    """FOREIGN_OBJECT (fallen cargo, debris) on a fixed camera, dual-background method.

    A fast background (adapts in ~1 s) and a slow one (~20 s). Where they disagree,
    something new has arrived and stayed. Guards, each one learned from a false alarm
    on v3:
      - detected road users are kept out of BOTH backgrounds (passing traffic smeared
        the slow model and made lane markings "appear"), and out of the result;
      - frames are brightness-normalised (headlights, auto-exposure);
      - the new thing must ADD texture compared with the old background (an object
        that left - a ghost - removes texture instead);
      - it must sit on a path a moving vehicle covered in the last 3 s (cargo falls
        off a vehicle, debris comes from a collision; shadows and reflections don't);
      - cooldown is per location, so one firing can't mask a real one nearby;
      - the spot must also differ from its robust history: the per-pixel median of the
        unoccupied samples from 3-20 s ago. The slow model above slowly absorbs whatever the
        detector misses (shadows, body edges, a queue at the red light), and on Data_7 that
        produced "debris" on bare road right after a truck or a bus had passed. A median
        ignores such passing pollution; real cargo or debris was not there before.
    Both models reset at scene cuts.
    """
    W, H = 640, 360                                # debris is small specks: keep enough resolution
    cap = cv2.VideoCapture(str(video))
    vw, vh = cap.get(3), cap.get(4)
    sx, sy = W / vw, H / vh
    fast = slow = None
    persist = np.zeros((H, W), np.float32)
    trail = np.zeros((H, W), np.float32)          # frames since a moving vehicle last covered each pixel
    beast = np.full((H, W), 1e6, np.float32)      # frames since an animal was next to each pixel
    events, src_i, f = [], -1, 0
    fired = []                                    # (t, cx, cy) for per-location cooldown
    active = []                                   # fired objects still lying there
    # NOTE: computed over the whole video, so for a multi-camera compilation it is the
    # union of the shots' structure (more conservative, never less)
    shot_struct = shot_structures(video, stride, cuts, W, H, by_frame=by_frame)
    cutset = set(cuts)
    shot_start = 0
    history = []                                  # (t, grey frame, occupied mask) every HIST_STEP_S
    pending = []                                  # (t, blob mask, event) waiting for confirmation
    prev_g, cam_moved_t = None, -1e9              # last time the whole picture shifted (hand-held / pan)
    hist_every = max(1, int(round(HIST_STEP_S * fps_out)))

    def sobel(img):
        return cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))

    def new_vs_history(blob, g_now, t_now):
        """True if the blob looks different from what the spot showed 3-20 s ago, using only
        samples where nothing detected covered it. None when there is too little history."""
        old = [(fr, occ) for ht, fr, occ in history if HIST_MIN_AGE_S <= t_now - ht <= HIST_MAX_AGE_S]
        if len(old) < 6:
            return None
        vals = np.stack([fr[blob] for fr, _ in old]).astype(np.float32)
        occ = np.stack([occ[blob] for _, occ in old]).astype(bool)
        vals[occ] = np.nan
        enough = (~occ).sum(0) >= 3
        if enough.mean() < 0.5:
            return None
        med = np.nanmedian(vals[:, enough], axis=0)
        d = float(np.mean(np.abs(np.clip(g_now[blob][enough], 0, 255) - med)))
        if DEBUG_FO:
            print(f"  [fallen-object check] t={t_now:.1f}s  difference from history {d:.1f} (threshold {HIST_DIFF})")
        return d > HIST_DIFF

    while True:
        if not cap.grab():
            break
        src_i += 1
        if src_i % stride:
            continue
        _, frame = cap.retrieve()
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        g *= 110.0 / max(10.0, float(np.median(g)))                    # brightness normalisation
        boxes = np.zeros((H, W), np.uint8)
        moving = np.zeros((H, W), np.uint8)
        people = np.zeros((H, W), np.uint8)
        animal = np.zeros((H, W), np.uint8)
        for o in by_frame.get(f, []):
            x1, y1, x2, y2 = o["xyxy"]
            sl = (slice(max(0, int(y1 * sy) - 2), int(y2 * sy) + 3), slice(max(0, int(x1 * sx) - 2), int(x2 * sx) + 3))
            boxes[sl] = 1
            if o["id"] not in static_ids and o["cls"] in VEHICLES:
                moving[sl] = 1
            if o["cls"] in ("person", "bicycle", "motorcycle"):
                people[sl] = 1
            if o["cls"] in ANIMALS:
                animal[sl] = 1
        if fast is None or f in cutset:
            for e in active:                      # a cut ends every object still on screen
                e["t_end"] = round(max(e["t"] + MIN_SHOW_S, (f - 1) / fps_out), 3)
            active = []
            fast, slow = g.copy(), g.copy()
            persist[:] = 0
            trail[:] = 1e6
            beast[:] = 1e6
            shot_start = f
            history = []
            pending = []
            cam_moved_t = -1e9                    # a new shot starts a new history
        free = (1 - boxes)
        cv2.accumulateWeighted(g, fast, 0.08, mask=free)
        cv2.accumulateWeighted(g, slow, 0.004, mask=free)
        trail = np.where(moving > 0, 0, trail + 1)
        beast = np.where(cv2.dilate(animal, np.ones((ANIMAL_NEAR_PX * 2 + 1,) * 2, np.uint8)) > 0, 0, beast + 1)
        t = f / fps_out
        # a hand-held or panning camera shifts the whole picture, so every edge "differs from its
        # history" (v010: zebra stripes and a far traffic-light pole reported as debris). The rule is
        # for fixed cameras: pause while the picture has moved within the history window.
        if prev_g is not None and f not in cutset:
            (dx, dy), _ = cv2.phaseCorrelate(prev_g, g)
            if np.hypot(dx, dy) > CAM_SHIFT_PX:
                cam_moved_t = t
        prev_g = g
        if (f - shot_start) % hist_every == 0:
            # a slow drift (hand-held, a mast swaying) stays under CAM_SHIFT_PX from frame to frame but
            # adds up: compare with the picture ~3 s ago (v010: a roof edge 15 px lower became "debris")
            old = [fr for ht, fr, _ in history if t - ht >= DRIFT_AGE_S]
            if old and "fo_cam_motion" not in ABLATE:
                (dx, dy), _ = cv2.phaseCorrelate(old[-1].astype(np.float32), np.clip(g, 0, 255).astype(np.float32))
                if np.hypot(dx, dy) > CAM_DRIFT_PX:
                    cam_moved_t = t
            history.append((t, np.clip(g, 0, 255).astype(np.uint8), boxes.copy()))
            if t - history[0][0] > HIST_MAX_AGE_S + HIST_STEP_S:
                history.pop(0)
        diff = (np.abs(fast - slow) > 20) & (np.abs(g - fast) < 10)
        diff[:int(0.30 * H)] = False                # far background / sky / overlays
        diff[int(0.82 * H):] = False                # burned-in title
        # count up where it holds; while a vehicle covers the spot, pause instead of resetting
        persist = np.where(boxes > 0, persist, np.where(diff, persist + 1, 0))
        stable = ((persist >= int(0.8 * fps_out)) & (boxes == 0)).astype(np.uint8)
        # keep following objects already reported: still there (or hidden under a vehicle)?
        for e in list(active):
            x1, y1, x2, y2 = e["_box_s"]
            region = (slice(y1, y2 + 1), slice(x1, x2 + 1))
            covered = boxes[region].mean() > 0.5
            present = (persist[region] > 0).mean() > 0.2
            if f - e["f"] <= MIN_SHOW_S * fps_out:
                e["_seen"] = e.get("_seen", 0) + 1
                e["_crowd"] = e.get("_crowd", 0) + (people[region].mean() > 0.1)
                if e["_seen"] >= MIN_SHOW_S * fps_out * 0.9 and e["_crowd"] >= 0.3 * e["_seen"]:
                    e["_cancel"] = True           # people / scooters keep standing here: a waiting crowd
                    e["_miss"] = fps_out + 1
            e["_miss"] = 0 if (present or covered) else e["_miss"] + 1
            # second look every second while it is up (skipped while a vehicle drives over it):
            # a crowd waiting at a stop line eventually shows a person or a scooter
            if not covered and (f - e["f"]) % int(fps_out) == 0 and f > e["f"] and looks_like_road_user(frame, e["box"]):
                if f - e["f"] <= MIN_SHOW_S * fps_out:
                    e["_cancel"] = True
                e["_miss"] = fps_out + 1
            if e["_miss"] > fps_out:              # gone for a full second
                e["t_end"] = round(max(e["t"] + MIN_SHOW_S, (f - e["_miss"]) / fps_out), 3)
                active.remove(e)
        # confirm candidates CONFIRM_S later: a passing shadow (a rider's umbrella on Data_2) or a
        # one-off artefact is gone by then, while cargo and crash debris are still lying there
        for p0, pblob, pev in list(pending):
            if t - p0 < (0 if "fo_confirm" in ABLATE else CONFIRM_S):
                continue
            if boxes[pblob].mean() > 0.5 and t - p0 < CONFIRM_S + 2.0:
                continue                          # a vehicle is driving over it: look again shortly
            pending.remove((p0, pblob, pev))
            if "fo_confirm" in ABLATE or (boxes[pblob].mean() <= 0.5 and new_vs_history(pblob, g, p0) is not False):
                pev["t"], pev["f"] = round(t, 3), f
                events.append(pev)
                active.append(pev)
        stable = cv2.dilate(stable, np.ones((9, 9), np.uint8))   # merge a field of debris specks into one patch
        night = float(np.median(cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2GRAY))) < 70
        cam_still = t - cam_moved_t > HIST_MAX_AGE_S or "fo_cam_motion" in ABLATE
        if not cam_still:
            pending.clear()
        # the first seconds of a shot: the backgrounds are still settling (the paper's short .avi clips gave a
        # fallen object at 4.0 s - 3 s warm-up + 1 s confirmation - in clip after clip)
        if (f - shot_start) / fps_out > FO_WARMUP_S and stable.any() and not night and cam_still:   # headlights repaint the road at night
            n, lab, stats, cent = cv2.connectedComponentsWithStats(stable)
            e_now, e_old = sobel(g), sobel(slow)
            struct, x_lo, x_hi = shot_struct(f)
            near_moving = cv2.dilate(moving, np.ones((NEAR_VEHICLE_PX * 2 + 1,) * 2, np.uint8)) > 0
            for k in range(1, n):
                area = stats[k, cv2.CC_STAT_AREA]
                if not 150 <= area <= 6000:
                    continue
                blob = lab == k
                if e_now[blob].mean() < 1.3 * e_old[blob].mean():          # ghost / smear, not a new object
                    continue
                if np.median(trail[blob]) > 3.0 * fps_out:                  # no vehicle passed here recently
                    continue
                if near_moving[blob].any() and "fo_near_vehicle" not in ABLATE:                                  # still touching a moving vehicle: its shadow
                    continue                                                 # or an unboxed part; cargo stays when it leaves
                # an animal stood here a moment ago: its legs, tail or shadow stick out of the box and
                # the spot it leaves looks "new" (v010: two FOREIGN_OBJECT on the empty zebra crossing)
                if beast[blob].min() < ANIMAL_LEFT_S * fps_out and "fo_animal" not in ABLATE:
                    continue
                if "fo_history" not in ABLATE and new_vs_history(blob, g, t) is False:                      # looked like this before: background drift
                    continue
                cx, cy = cent[k]
                if any(t - ft < 8.0 and np.hypot(cx - fx, cy - fy) < 60 for ft, fx, fy in fired):
                    continue
                x, y, w, h = stats[k, :4]
                if x <= x_lo + 4 or x + w >= x_hi - 4:                       # cut off by frame / letterbox edge
                    continue
                if struct[blob].mean() > 0.5:                               # on the pole / arm / markings
                    continue
                box = [round(float(v), 1) for v in (x / sx, y / sy, (x + w) / sx, (y + h) / sy)]
                if looks_like_road_user(frame, box):
                    fired.append((t, cx, cy))      # don't re-check the same waiting rider every frame
                    continue
                where = side_of(cx, W)
                ev = {"t": round(t, 3), "f": f, "kind": "FOREIGN_OBJECT", "level": 1, "ids": [],
                      "box": box, "area_px": int(area / (sx * sy)),
                      "message": (f"注意：畫面{where}路面出現不明物體（掉落物或倒地騎士），請減速並小心閃避。" if LANG == "zh" else
                                  f"Caution: unknown object on the road {where} (fallen cargo or a fallen rider). "
                                  f"Slow down and steer clear."),
                      "_box_s": (x, y, x + w - 1, y + h - 1), "_miss": 0}
                pending.append((t, blob.copy(), ev))  # report only if it is still there CONFIRM_S later
                fired.append((t, cx, cy))
        f += 1
    for e in active:
        e["t_end"] = round(max(e["t"] + MIN_SHOW_S, (f - 1) / fps_out), 3)
    events = [e for e in events if not e.get("_cancel")]
    for e in events:
        for k in ("_box_s", "_miss", "_seen", "_crowd"):
            e.pop(k, None)
    return events


def dashcam_events(tracks, width, height):
    events = []
    for tid, rows in tracks.items():
        tid = rows[0]["id"]
        cls = max(set(r["cls"] for r in rows), key=lambda c: sum(r["conf"] for r in rows if r["cls"] == c))
        if cls not in ROAD_USERS or len(rows) < 6:
            continue
        run = 0
        fired_until = -1
        for i in range(len(rows)):
            r = rows[i]
            x1, y1, x2, y2 = r["xyxy"]
            h = y2 - y1
            cx = (x1 + x2) / 2
            # need a box near enough, roughly in our path, and a trailing window to fit growth
            in_path = width * 0.2 < cx < width * 0.8
            j = i
            while j > 0 and r["t"] - rows[j - 1]["t"] <= 0.6:
                j -= 1
            if not in_path or h < TTC_MIN_HEIGHT * height or i - j < 3:
                run = 0
                continue
            t = np.array([rows[k]["t"] for k in range(j, i + 1)])
            hh = np.array([rows[k]["xyxy"][3] - rows[k]["xyxy"][1] for k in range(j, i + 1)])
            dhdt = np.polyfit(t, hh, 1)[0]
            ttc = h / dhdt if dhdt > 1e-3 else float("inf")
            run = run + 1 if ttc < TTC_WARN_S else 0
            if run >= TTC_SUSTAIN and r["t"] > fired_until:
                lvl = 2 if ttc < 0.7 else 1
                if LANG == "zh":
                    msg = (f"碰撞警示：{side_of(cx, width)}{ZH[cls]} #{tid} 快速接近，"
                           f"預估 {ttc:.1f} 秒內接觸，請立即減速！" if lvl == 2 else
                           f"注意：{side_of(cx, width)}{ZH[cls]} #{tid} 距離快速縮短（約 {ttc:.1f} 秒），請保持車距。")
                else:
                    msg = (f"Collision warning: {cname(cls)} #{tid} {side_of(cx, width)} is closing fast, "
                           f"contact expected within {ttc:.1f} s. Slow down now!" if lvl == 2 else
                           f"Caution: {cname(cls)} #{tid} {side_of(cx, width)} is closing in (about {ttc:.1f} s). "
                           f"Keep your distance.")
                events.append({"t": r["t"], "f": r["f"], "kind": "COLLISION_RISK", "level": lvl, "ids": [tid],
                               "ttc_s": round(ttc, 2), "message": msg})
                fired_until = r["t"] + HOLD_S
    return events


def loss_of_control_events(tracks, width, height):
    events = []
    margin = 0.01 * width

    def ok_box(r):
        x1, y1, x2, y2 = r["xyxy"]
        return (r["conf"] >= 0.3 and (y2 - y1) >= 0.05 * height          # near enough; confidence dips mid-spin
                and x1 > margin and x2 < width - margin and y2 < height - margin)  # not clipped by the frame edge

    for tid, rows in tracks.items():
        tid = rows[0]["id"]
        cls = max(set(r["cls"] for r in rows), key=lambda c: sum(r["conf"] for r in rows if r["cls"] == c))
        if cls not in {"car", "truck", "bus"}:
            continue
        ar = [(r["xyxy"][2] - r["xyxy"][0]) / max(1.0, r["xyxy"][3] - r["xyxy"][1]) for r in rows]
        fired_until = -1
        for i, r in enumerate(rows):
            cx = (r["xyxy"][0] + r["xyxy"][2]) / 2
            if r["t"] <= fired_until or r["t"] - rows[0]["t"] < 1.0 or not ok_box(r) or not (width * 0.15 < cx < width * 0.85):
                continue
            # shape over the preceding second must be clean and steady (a normal rear/front view)
            prev = [k for k in range(i) if 0 < r["t"] - rows[k]["t"] <= 1.0]
            if len(prev) < 4 or np.mean([ok_box(rows[k]) for k in prev]) < 0.8:
                continue
            steady = [ar[k] for k in prev if r["t"] - rows[k]["t"] > ASPECT_WIN_S]
            recent = [ar[k] for k in prev if r["t"] - rows[k]["t"] <= ASPECT_WIN_S]
            if len(steady) < 2 or not recent or np.std(steady) > 0.12 * np.mean(steady):
                continue
            base = float(np.mean(steady))
            if ar[i] < ASPECT_JUMP * base:
                continue
            later = [k for k in range(i, len(rows)) if rows[k]["t"] - r["t"] <= ASPECT_HOLD_S]
            if (rows[later[-1]]["t"] - r["t"] < ASPECT_HOLD_S * 0.8
                    or min(ar[k] for k in later) < ASPECT_JUMP * base * 0.85
                    or np.mean([ok_box(rows[k]) for k in later]) < 0.8):
                continue
            msg = (f"危險：前方{ZH[cls]} #{tid} 疑似失控打滑（車身突然橫向），請立即減速並與其保持距離！" if LANG == "zh" else
                   f"Danger: {cname(cls)} #{tid} ahead appears to be skidding (sudden sideways motion). "
                   f"Slow down now and keep clear!")
            events.append({"t": r["t"], "f": r["f"], "kind": "LOSS_OF_CONTROL", "level": 2, "ids": [tid],
                           "aspect_from_to": [round(base, 2), round(ar[i], 2)], "message": msg})
            fired_until = r["t"] + 3.0
    return events


# ---------------------------------------------------------------- animals
def animal_events(segs, width, height, static_ids=frozenset()):
    """ANIMAL_ON_ROAD: a dog/cat/horse/sheep/cow seen for a moment with decent confidence.
    L2 when a moving vehicle is close and closing in on it. An animal that is still in view
    ANIMAL_REPEAT_S after its last alert is reported again (v011: a dog first seen at the kerb
    later walked across the road right in front and got no second warning)."""
    events = []
    vehicles = [rows for rows in segs.values() if track_class(rows) in VEHICLES and not is_static(rows)]
    for rows in segs.values():
        cls = track_class(rows)
        if cls not in ANIMALS or len(rows) < 3 or np.mean([r["conf"] for r in rows]) < 0.35:
            continue
        # third sighting (past a one-frame flicker), then again every ANIMAL_REPEAT_S while it stays
        picks, last = [], None
        for k in range(2, len(rows)):
            if last is None or ("animal_repeat" not in ABLATE and rows[k]["t"] - last >= ANIMAL_REPEAT_S):
                picks.append(rows[k])
                last = rows[k]["t"]
        for r in picks:
            ax, ay = (r["xyxy"][0] + r["xyxy"][2]) / 2, (r["xyxy"][1] + r["xyxy"][3]) / 2
            ah = max(1.0, r["xyxy"][3] - r["xyxy"][1])
            danger = None
            for v in vehicles:
                near = [x for x in v if abs(x["t"] - r["t"]) <= 0.6]
                if len(near) < 2:
                    continue
                d = [np.hypot((x["xyxy"][0] + x["xyxy"][2]) / 2 - ax, (x["xyxy"][1] + x["xyxy"][3]) / 2 - ay) for x in near]
                if min(d) < 3 * max(ah, near[-1]["xyxy"][3] - near[-1]["xyxy"][1]) and d[-1] < d[0]:
                    danger = near[-1]
                    break
            where = side_of(ax, width)
            if danger:
                msg = (f"危險：畫面{where}的{ZH[cls]} #{r['id']} 正位於{cname(danger['cls'])} #{danger['id']} "
                       f"行進路線附近，請立即減速！" if LANG == "zh" else
                       f"Danger: {cname(cls)} #{r['id']} {where} is in the path of {cname(danger['cls'])} #{danger['id']}. "
                       f"Slow down now!")
                level, ids = 2, sorted({x["id"] for x in rows}) + [danger["id"]]
            else:
                msg = (f"注意：畫面{where}有{ZH[cls]}闖入道路，請減速慢行。" if LANG == "zh" else
                       f"Caution: a {cname(cls)} has entered the road {where}. Slow down.")
                level, ids = 1, sorted({x["id"] for x in rows})
            events.append({"t": r["t"], "f": r["f"], "kind": "ANIMAL_ON_ROAD", "level": level, "ids": ids,
                           "animal": cls, "message": msg, "_xy": (ax, ay, ah)})
    return events


# ---------------------------------------------------------------- emergency vehicles
COMPASS = ["北", "東北", "東", "東南", "南", "西南", "西", "西北"]
IMG_DIR = ["上方", "右上方", "右方", "右下方", "下方", "左下方", "左方", "左上方"]
COMPASS_EN = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
IMG_DIR_EN = ["top", "top right", "right", "bottom right", "bottom", "bottom left", "left", "top left"]


def heading(rows, north_deg=None):
    """Where a track came from and is going: {"from", "to"} words in the current language,
    "from_deg"/"to_deg" (0 = up or north, clockwise) and "ref" ("compass" when the camera's
    north is known, north_deg = image angle of north; else "frame"). None if it barely moved."""
    a, b = rows[0]["xyxy"], rows[-1]["xyxy"]
    dx = (b[0] + b[2] - a[0] - a[2]) / 2
    dy = (b[1] + b[3] - a[1] - a[3]) / 2
    if np.hypot(dx, dy) < 1:
        return None
    img_angle = (np.degrees(np.arctan2(dx, -dy)) + 360) % 360          # 0 = up, clockwise
    came_from = (img_angle + 180) % 360
    sector = lambda deg: int((deg + 22.5) // 45) % 8
    if north_deg is None:
        f, t = sector(came_from), sector(img_angle)
        words = (f"畫面{IMG_DIR[f]}", f"畫面{IMG_DIR[t]}") if LANG == "zh" else (IMG_DIR_EN[f], IMG_DIR_EN[t])
        return {"from": words[0], "to": words[1], "from_deg": f * 45, "to_deg": t * 45, "ref": "frame"}
    c_from, c_to = (came_from - north_deg) % 360, (img_angle - north_deg) % 360
    f, t = sector(c_from), sector(c_to)
    words = (COMPASS[f] + "方", COMPASS[t] + "方") if LANG == "zh" else (COMPASS_EN[f], COMPASS_EN[t])
    return {"from": words[0], "to": words[1], "from_deg": f * 45, "to_deg": t * 45, "ref": "compass"}


def heading_words(rows, north_deg=None):
    h = heading(rows, north_deg)
    return (h["from"], h["to"]) if h else (None, None)


def ev_message(looks, tid, hd, moving, level):
    """Emergency-vehicle alert text (shared by the offline and real-time pipelines)."""
    frm, to = (hd["from"], hd["to"]) if hd else (None, None)
    if LANG == "zh":
        what = "救護車／緊急車輛" if looks else "緊急車輛（警示燈閃爍）"
        if level == 2:
            return (f"{what} #{tid} 從{frm}駛來、往{to}行駛，請讓出道路！" if frm and moving
                    else f"{what} #{tid} 正在附近執勤，請注意讓道！")
        return f"注意：{what} #{tid} 從{frm}駛來（未偵測到閃爍警示燈）。" if frm else f"注意：畫面中有{what} #{tid}。"
    what = "Ambulance / emergency vehicle" if looks else "Emergency vehicle (flashing lights)"
    if hd and hd["ref"] == "frame":
        frm, to = f"the {frm} of the view", f"towards the {to}"
    elif hd:
        frm, to = f"the {frm}", f"{to}"
    if level == 2:
        return (f"{what} #{tid} approaching from {frm}, heading {to}. Make way!" if frm and moving
                else f"{what} #{tid} on duty nearby. Be ready to make way!")
    return (f"Caution: {what} #{tid} approaching from {frm} (no flashing lights detected)." if frm
            else f"Caution: {what} #{tid} in view.")


def light_box_ok(box, width, height, min_h=48):
    """Roof lights are only scored on a whole, near enough box. A box cut off by the frame edge changes
    what lies in its "roof" strip as the vehicle enters, and on a brightly painted car that reads as a lamp
    going on and off (w07_01 143.8 s: a blue car coming in at the bottom edge became EMERGENCY_VEHICLE)."""
    x1, y1, x2, y2 = box
    return y2 - y1 >= min_h and x1 > 2 and y1 > 2 and x2 < width - 2 and y2 < height - 2


def light_score(frame, box):
    """Share of strongly lit red / blue pixels on and just above a vehicle's roof:
    where an emergency light bar sits."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    h = y2 - y1
    X1, X2 = int(max(0, x1)), int(min(W, x2))
    Y1, Y2 = int(max(0, y1 - 0.15 * h)), int(min(H, y1 + 0.40 * h))
    if X2 - X1 < 6 or Y2 - Y1 < 4:
        return 0.0, 0.0
    hsv = cv2.cvtColor(frame[Y1:Y2, X1:X2], cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (vv > 200) & (ss > 140)
    red = (lit & ((hh < 8) | (hh > 172))).mean()
    blue = (lit & (hh > 100) & (hh < 130)).mean()
    return float(red), float(blue)


def flashing(ts, series, win_s=2.0, min_peak=0.015, min_flips=4):
    """Does a light-score series blink? A lamp that flashes goes nearly dark between
    flashes, so count full on/off cycles with hysteresis (on > 70% of the window's peak,
    off < 15%). Box jitter on a red car body or steady brake lights only wobbles a few
    percent around a level and never crosses both thresholds."""
    best = 0
    for i in range(len(ts)):
        w = [k for k in range(i, len(ts)) if ts[k] - ts[i] <= win_s]
        vals = np.array([series[k] for k in w])
        if len(vals) < 6 or vals.max() < min_peak:
            continue
        hi, lo = 0.7 * vals.max(), 0.15 * vals.max()      # "off" must be (almost) dark
        state, flips = None, 0
        for v in vals:
            if v >= hi:
                flips += state == "off"
                state = "on"
            elif v <= lo:
                flips += state == "on"
                state = "off"
        best = max(best, flips)
    return best >= min_flips, best


def emergency_events(video, stride, segs, width, height, fps_out, north_deg=None, moving_camera=False,
                     appearance_alerts=False):
    """EMERGENCY_VEHICLE: a car/truck/bus that the classifier calls an emergency vehicle
    and/or whose roof lights blink red/blue. Both together, or blinking alone, is L2
    (on a call); appearance alone on a moving vehicle is L1."""
    cand = {k: rows for k, rows in segs.items()
            if track_class(rows) in {"car", "truck", "bus"} and rows[-1]["t"] - rows[0]["t"] >= 1.0}
    if not cand:
        return [], set()
    # keyframes for the classifier: up to 3 of the largest unclipped boxes, spread out
    want = defaultdict(list)                       # frame -> [(key, box)]
    for k, rows in cand.items():
        ok = [r for r in rows if r["xyxy"][3] - r["xyxy"][1] >= 48 and r["xyxy"][0] > 2 and r["xyxy"][2] < width - 2]
        ok.sort(key=lambda r: -(r["xyxy"][2] - r["xyxy"][0]) * (r["xyxy"][3] - r["xyxy"][1]))
        picked = []
        for r in ok:
            if all(abs(r["f"] - p["f"]) > fps_out for p in picked):
                picked.append(r)
            if len(picked) == 3:
                break
        for r in picked:
            want[r["f"]].append((k, r["xyxy"]))
    row_at = defaultdict(list)                     # frame -> [(key, box)] for light scores
    for k, rows in cand.items():
        for r in rows:
            row_at[r["f"]].append((k, r["xyxy"]))
    crops, lights = defaultdict(list), defaultdict(list)
    cap = cv2.VideoCapture(str(video))
    src_i, f = -1, 0
    while cap.grab():
        src_i += 1
        if src_i % stride:
            continue
        if f in want or f in row_at:
            _, frame = cap.retrieve()
            for k, b in want.get(f, []):
                x1, y1, x2, y2 = b
                px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
                c = frame[int(max(0, y1 - py)):int(min(height, y2 + py)), int(max(0, x1 - px)):int(min(width, x2 + px))]
                if c.size:
                    crops[k].append(c)
            for k, b in row_at.get(f, []):
                if light_box_ok(b, width, height):   # far away: a few red pixels look like a lamp; cut off: see there
                    lights[k].append((f / fps_out, light_score(frame, b)))
        f += 1
    prob = {}
    if EV_MODEL.exists() and crops:
        from ultralytics import YOLO
        clf = YOLO(str(EV_MODEL))
        em_idx = [i for i, n in clf.names.items() if n == "emergency"][0]
        for k, cs in crops.items():
            ps = [float(r.probs.data[em_idx]) for r in clf.predict(cs, imgsz=224, verbose=False)]
            prob[k] = float(np.mean(ps))
    events, ev_keys = [], set()
    for k, rows in cand.items():
        p = prob.get(k, 0.0)
        ser = lights.get(k, [])
        ts = [t for t, _ in ser]
        blink_r, nr = flashing(ts, [v[0] for t, v in ser])
        blink_b, nb = flashing(ts, [v[1] for t, v in ser])
        blink = blink_r or blink_b
        looks = p >= EV_PROB
        moving = not is_static(rows)
        # Appearance alone stays off by default: the classifier learned from Western emergency
        # liveries and calls brightly wrapped Taiwanese buses/trucks "emergency" (seen on
        # Video_Project_2). It still names a vehicle whose lights are flashing.
        if not (blink or (appearance_alerts and p >= EV_PROB_ALONE and moving)):
            continue
        hd = heading(rows, None if moving_camera else north_deg)
        frm, to = (hd["from"], hd["to"]) if hd else (None, None)
        tid = rows[0]["id"]
        level = 2 if blink else 1
        msg = ev_message(looks, tid, hd, moving, level)
        first = rows[min(len(rows) - 1, int(fps_out))]      # after ~1 s of track, so direction is known
        fx1, fy1, fx2, fy2 = first["xyxy"]
        events.append({"_xy": ((fx1 + fx2) / 2, (fy1 + fy2) / 2, fy2 - fy1),
                       "t": first["t"], "f": first["f"], "kind": "EMERGENCY_VEHICLE", "level": level,
                       "ids": sorted({r["id"] for r in rows}), "emergency_prob": round(p, 2),
                       "flashing": blink, "flips_red_blue": [nr, nb], "from": frm, "to": to,
                       **({"from_deg": hd["from_deg"], "to_deg": hd["to_deg"], "ref": hd["ref"]} if hd else {}),
                       "message": msg})
        ev_keys.add(k)
    return events, ev_keys


def without_ev_stops(events, flashing_ids):
    """A fire engine or ambulance with its lights on that brakes hard is arriving at a scene, not a hazard
    (w07_02 4.2 s: the fire engine pulled up at the crash). Only HARD_DECEL is dropped; a collision is
    still an ACCIDENT."""
    if "ev_stop" in ABLATE:
        return events
    return [e for e in events if not (e["kind"] == "HARD_DECEL" and set(e.get("ids", ())) & flashing_ids)]


def dedupe(events, window_s=2.0):
    """One object broken into several tracks raises the same alert several times:
    keep the strongest of same-kind alerts close in time and place."""
    out = []
    for e in sorted(events, key=lambda e: (-e["level"], e["t"])):
        x, y, h = e["_xy"]
        if any(o["kind"] == e["kind"] and abs(o["t"] - e["t"]) <= window_s
               and np.hypot(o["_xy"][0] - x, o["_xy"][1] - y) <= 2.0 * max(h, o["_xy"][2]) for o in out):
            continue
        out.append(e)
    for e in out:
        e.pop("_xy", None)
    return sorted(out, key=lambda e: e["t"])


def detect_cuts(video, stride):
    """Processed-frame indices where a new shot starts (compilations, replays).
    A track that survives a cut would otherwise look like a teleporting vehicle."""
    cap = cv2.VideoCapture(str(video))
    cuts, prev, diffs, src_i, f = set(), None, [], -1, 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        src_i += 1
        if src_i % stride:
            continue
        _, frame = cap.retrieve()
        g = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            d = float(np.mean(np.abs(g - prev)))
            med = float(np.median(diffs[-30:])) if diffs else d
            if d > 25 and d > 4 * max(med, 2.0):
                cuts.add(f)
            diffs.append(d)
        prev, f = g, f + 1
    return sorted(cuts)


def stall_times(video, stride, freeze_diff=0.5, moving_diff=1.5, min_s=0.25):
    """Times (s) when the recording froze: the picture stops changing while traffic was
    moving, then jumps. Every car seems to stop dead at once, which is not braking.
    Short repeats (1-2 frames) are encoder frame padding and are ignored."""
    cap = cv2.VideoCapture(str(video))
    fps_out = (cap.get(cv2.CAP_PROP_FPS) or 30.0) / stride
    out, run, prev, diffs, src_i, f = [], [], None, [], -1, 0
    while cap.grab():
        src_i += 1
        if src_i % stride:
            continue
        _, frame = cap.retrieve()
        g = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            d = float(np.mean(np.abs(g - prev)))
            med = float(np.median(diffs[-30:])) if diffs else d
            if d < freeze_diff and med > moving_diff:
                run.append(f / fps_out)
            else:
                if run and run[-1] - run[0] >= min_s:
                    out += run
                run = []
                diffs.append(d)
        prev, f = g, f + 1
    return out


def during_stall(e, stalls):
    if e["kind"] not in ("HARD_DECEL", "ACCIDENT", "MOTO_CRASH"):
        return False
    t0, t1 = e["t"] - e.get("decel_s", 0.0) - 0.5, e["t"] + STAY_SLOW_S
    return any(t0 <= s <= t1 for s in stalls)


def night_frames(video, stride, thresh=70):
    """Processed-frame indices that are dark (median grey < thresh). At night headlight
    glare hides cars for a moment, which must not read as 'hidden by an impact'."""
    cap = cv2.VideoCapture(str(video))
    out, src_i, f = set(), -1, 0
    while cap.grab():
        src_i += 1
        if src_i % stride:
            continue
        _, fr = cap.retrieve()
        if float(np.median(cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2GRAY))) < thresh:
            out.add(f)
        f += 1
    return out


def split_at_cuts(tracks, cuts):
    out = {}
    for tid, rows in tracks.items():
        seg, cur = 0, [rows[0]]
        for a, b in zip(rows, rows[1:]):
            if any(a["f"] < c <= b["f"] for c in cuts):
                out[(tid, seg)] = cur
                seg, cur = seg + 1, []
            cur.append(b)
        out[(tid, seg)] = cur
    return out


def split_at_jumps(segs, fps_out):
    """Split a track wherever the box jumps further (or changes size more) between two
    samples than any real vehicle can. In dense traffic the tracker sometimes hands one
    car's ID to a lookalike; left in place that reads as 'very fast, then hard braking'."""
    out = {}
    for key, rows in segs.items():
        part, cur = 0, [rows[0]]
        for a, b in zip(rows, rows[1:]):
            ha, hb = a["xyxy"][3] - a["xyxy"][1], b["xyxy"][3] - b["xyxy"][1]
            wa, wb = a["xyxy"][2] - a["xyxy"][0], b["xyxy"][2] - b["xyxy"][0]
            steps = max(1.0, (b["t"] - a["t"]) * fps_out)
            d = np.hypot((a["xyxy"][0] + a["xyxy"][2] - b["xyxy"][0] - b["xyxy"][2]) / 2,
                         (a["xyxy"][1] + a["xyxy"][3] - b["xyxy"][1] - b["xyxy"][3]) / 2)
            size = max(ha, hb, wa, wb, 1.0)
            ratio = max(ha / max(hb, 1), hb / max(ha, 1), wa / max(wb, 1), wb / max(wa, 1))
            if d / size > 0.6 * steps or ratio > 1.7:
                out[(key, part)] = cur
                part, cur = part + 1, []
            cur.append(b)
        out[(key, part)] = cur
    return out


def stitch(segs, width, height, max_gap_s=1.5):
    """Re-join a vehicle track that vanishes mid-frame with one that appears at the
    same spot shortly after. Impacts, smoke and debris (or a tree, in v3) hide a
    car for a moment and the tracker restarts it under a new ID, which would hide
    exactly the moving->stopped transition we care about. Returns merged tracks;
    rows carry "stitch": True where a join happened."""
    def cls_of(rows):
        return max(set(r["cls"] for r in rows), key=lambda c: sum(r["conf"] for r in rows if r["cls"] == c))

    def centre(r):
        x1, y1, x2, y2 = r["xyxy"]
        return (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1

    def inside(r):
        x1, y1, x2, y2 = r["xyxy"]
        m = 0.03 * width
        return x1 > m and x2 < width - m and y1 > m and y2 < height - m

    items = sorted(segs.items(), key=lambda kv: kv[1][0]["t"])
    used, nxt = set(), {}
    for ka, ra in items:
        min_h = (MIN_H_FRAC_2W if cls_of(ra) in TWO_WHEEL and "stitch_overlap" not in ABLATE else 0.06) * height
        if cls_of(ra) not in VEHICLES or not inside(ra[-1]) or centre(ra[-1])[2] < min_h:
            continue
        ax, ay, ah = centre(ra[-1])
        # velocity over the last ~0.5 s, to predict where it should reappear
        tail = [r for r in ra if ra[-1]["t"] - r["t"] <= 0.5]
        if len(tail) >= 2 and tail[-1]["t"] > tail[0]["t"]:
            x0, y0, _ = centre(tail[0])
            vx, vy = (ax - x0) / (tail[-1]["t"] - tail[0]["t"]), (ay - y0) / (tail[-1]["t"] - tail[0]["t"])
        else:
            vx = vy = 0.0
        best = None
        for kb, rb in items:
            if kb in used or kb == ka or cls_of(rb) not in VEHICLES:
                continue
            gap = rb[0]["t"] - ra[-1]["t"]
            # the tracker often starts the new ID in the very frame of the impact while the
            # old one lingers a frame or two (Data_2 tree crash: #185 -> #278 at 8.7 s, gap 0)
            lo = 1e-9 if "stitch_overlap" in ABLATE else -STITCH_OVERLAP_S
            if not lo <= gap <= max_gap_s or rb[-1]["t"] <= ra[-1]["t"]:
                continue
            bx, by, bh = centre(rb[0])
            dist = np.hypot(bx - (ax + vx * gap), by - (ay + vy * gap)) / max(ah, bh)
            if dist <= 0.8 and 0.6 <= bh / max(ah, 1) <= 1.6 and (best is None or dist < best[0]):
                best = (dist, kb)
        if best:
            nxt[ka] = best[1]
            used.add(best[1])
    out = {}
    for ka, ra in items:
        if ka in used:
            continue
        rows, k = list(ra), ka
        while k in nxt:
            k = nxt[k]
            later = [r for r in segs[k] if r["t"] > rows[-1]["t"]]      # drop the overlapping frames
            if later:
                rows += [dict(later[0], stitch=True)] + later[1:]
        out[ka] = rows
    return out


SHOW_STATIC_CONF = 0.45   # a stationary track is drawn only if confidently detected (waiting cars yes,
                          # tree branches / road furniture misread as people no)
STRUCT_JUMP = 0.15        # box width/height change between samples that counts as truncation
STITCH_OVERLAP_S = 0.2   # a new ID may start up to this long before the old one ends
MAX_INTERP_S = 2.0        # fill gaps (occlusion by a pole, a missed frame) up to this long


EMERGENCY_ROWS = set()    # id() of the track row-lists recognised as emergency vehicles


def display_tracks(segs, fps_out):
    """Per processed frame, what to draw: one entry per stitched track, under one ID
    (the first ID of the chain), with boxes interpolated across short gaps - a vehicle
    passing behind a pole keeps its box (drawn dashed, labelled occluded)."""
    disp = defaultdict(list)
    max_gap = int(MAX_INTERP_S * fps_out)
    for rows in segs.values():
        cls = track_class(rows)
        static = is_static(rows) and rows[-1]["t"] - rows[0]["t"] >= 1.0
        if static and cls not in ANIMALS and np.mean([r["conf"] for r in rows]) < SHOW_STATIC_CONF:
            continue
        cid = rows[0]["id"]
        if id(rows) in EMERGENCY_ROWS:
            cls = "emergency"
        raw = {r["id"] for r in rows}
        for a, b in zip(rows, rows[1:] + [None]):
            disp[a["f"]].append({"cid": cid, "raw": raw, "cls": cls, "xyxy": a["xyxy"], "occluded": False})
            if b is None or b["f"] - a["f"] <= 1 or b["f"] - a["f"] > max_gap:
                continue
            for f in range(a["f"] + 1, b["f"]):
                k = (f - a["f"]) / (b["f"] - a["f"])
                box = [a["xyxy"][j] + k * (b["xyxy"][j] - a["xyxy"][j]) for j in range(4)]
                disp[f].append({"cid": cid, "raw": raw, "cls": cls, "xyxy": box, "occluded": True})
    return disp


def dashed_rect(img, p1, p2, col, th, dash=14):
    x1, y1 = p1
    x2, y2 = p2
    for xa in range(x1, x2, dash * 2):
        cv2.line(img, (xa, y1), (min(xa + dash, x2), y1), col, th)
        cv2.line(img, (xa, y2), (min(xa + dash, x2), y2), col, th)
    for ya in range(y1, y2, dash * 2):
        cv2.line(img, (x1, ya), (x1, min(ya + dash, y2)), col, th)
        cv2.line(img, (x2, ya), (x2, min(ya + dash, y2)), col, th)


def render(video, stride, events, disp, out_path, fps_out):
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
    font = load_font(int(h * 0.034))
    small = load_font(int(h * 0.024))
    events = sorted(events, key=lambda e: e["t"])
    src_i, f = -1, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        src_i += 1
        if src_i % stride:
            continue
        t = f / fps_out
        banners = [e for e in events if e["t"] <= t <= e["t"] + HOLD_S]
        objects = [e for e in events if "box" in e and e["t"] <= t <= e.get("t_end", e["t"] + MIN_SHOW_S)]
        hot = {}
        for e in banners:
            for i in e["ids"]:
                hot[i] = max(hot.get(i, 0), e["level"])
        shown = disp.get(f, [])
        for o in shown:
            x1, y1, x2, y2 = map(int, o["xyxy"])
            lvl = max([hot.get(i, 0) for i in o["raw"]] or [0])
            base = ((255, 200, 0) if o["cls"] in ("person", "bicycle", "motorcycle")
                    else (255, 0, 255) if o["cls"] in ANIMALS
                    else (0, 0, 255) if o["cls"] == "emergency" else (80, 220, 80))
            col = (0, 0, 255) if lvl == 2 else (0, 165, 255) if lvl == 1 else base
            th = 4 if lvl else 2
            if o["occluded"]:
                dashed_rect(frame, (x1, y1), (x2, y2), col, th)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, th)
        for e in objects:
            x1, y1, x2, y2 = map(int, e["box"])
            cv2.rectangle(frame, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), (0, 165, 255), 4)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")
        for o in shown:
            x1, y1 = o["xyxy"][:2]
            name = ("人" if LANG == "zh" else "person") if o["cls"] == "person" else cname(o["cls"])
            tag = f"{name} #{o['cid']}" + (("（遮擋）" if LANG == "zh" else " (occluded)") if o["occluded"] else "")
            d.text((x1, max(0, y1 - h * 0.03)), tag, font=small, fill=(255, 255, 255, 255),
                   stroke_width=2, stroke_fill=(0, 0, 0, 255))
        for e in objects:
            x1, y1 = e["box"][:2]
            d.text((x1 - 6, max(0, y1 - 6 - h * 0.03)), "掉落物" if LANG == "zh" else "debris", font=small, fill=(255, 190, 60, 255),
                   stroke_width=2, stroke_fill=(0, 0, 0, 255))
        draw_banners(d, sorted(banners, key=lambda e: -e["level"]), font, w, h)
        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        f += 1
    writer.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--moving-camera", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-foreign", action="store_true", help="skip the fallen-cargo / debris detector")
    ap.add_argument("--ev-appearance-alerts", action="store_true",
                    help="also alert on emergency-vehicle appearance without flashing lights (more false alarms)")
    ap.add_argument("--no-render", action="store_true", help="only write events.json, skip the alert video")
    ap.add_argument("--lang", choices=["en", "zh"], default="en", help="language of alert messages and labels")
    ap.add_argument("--north-deg", type=float, default=None,
                    help="image direction of north in degrees (0 = up, clockwise); gives compass directions")
    args = ap.parse_args()
    set_lang(args.lang)

    rows = [json.loads(l) for l in open(args.tracks)]
    tracks, by_frame = defaultdict(list), defaultdict(list)
    for r in rows:
        tracks[r["id"]].append(r)
        by_frame[r["f"]].append(r)
    cap = cv2.VideoCapture(args.video)
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    cap.release()
    fps_out = fps / args.stride

    cuts = detect_cuts(args.video, args.stride)
    print(f"scene cuts at: {[round(c / fps_out, 1) for c in cuts]}")
    segs = stitch(split_at_jumps(split_at_cuts(tracks, cuts), fps_out), w, h)
    print(f"stitched joins: {sum(r.get('stitch', False) for rows in segs.values() for r in rows)}")
    moving_ids = {r["id"] for rows in segs.values() if not is_static(rows) for r in rows}
    static_ids = frozenset({r["id"] for rows in segs.values() for r in rows} - moving_ids)
    if args.moving_camera:
        events = dashcam_events(segs, w, h) + loss_of_control_events(segs, w, h)
    else:
        struct_at = shot_structures(args.video, args.stride, cuts, 640, 360, by_frame=by_frame)
        events = fixed_camera_events(segs, by_frame, w, h, night_frames(args.video, args.stride), None, struct_at)
        stalls = stall_times(args.video, args.stride)
        if stalls:
            print(f"stream froze at: {sorted({round(s, 1) for s in stalls})}")
            events = [e for e in events if not during_stall(e, stalls)]
        if not args.no_foreign:
            events += foreign_object_events(args.video, args.stride, cuts, by_frame, fps_out, static_ids)
    ev, ev_keys = emergency_events(args.video, args.stride, segs, w, h, fps_out, args.north_deg, args.moving_camera,
                                   args.ev_appearance_alerts)
    events = without_ev_stops(events, {i for e in ev if e.get("flashing") for i in e["ids"]})
    events += dedupe(animal_events(segs, w, h, static_ids) + ev)
    EMERGENCY_ROWS.update(id(segs[k]) for k in ev_keys)
    events.sort(key=lambda e: e["t"])

    out = Path(args.out) if args.out else Path(args.tracks).with_name(Path(args.tracks).name.replace(".tracks.jsonl", "_alerts.mp4"))
    json.dump(events, open(out.with_suffix(".events.json"), "w"), ensure_ascii=False, indent=2)
    for e in events:
        print(f"{e['t']:7.2f}s  {e['kind']:<15} L{e['level']}  {e['message']}")
    print(f"{len(events)} events")
    if not args.no_render:
        render(args.video, args.stride, events, display_tracks(segs, fps_out), out, fps_out)
        print("video:", out)


if __name__ == "__main__":
    main()
