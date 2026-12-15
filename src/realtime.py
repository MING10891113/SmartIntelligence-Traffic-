"""Real-time mode: camera / RTSP stream in, live alerts out.

The offline pipeline (detect_track.py -> reason.py) looks at the whole video before
deciding anything. Here every frame is handled as it arrives:

    FrameSource (thread) -> YOLO + BoT-SORT (GPU if available) -> OnlineReasoner -> alerts
      keeps only the newest      one frame at a time,                re-runs the reason.py
      frame, so a slow model     tracker state kept between           rules on the last 8 s
      skips frames instead of    frames                               of every track, every
      falling behind                                                  0.5 s; reports each
                                                                      event once

Alerts go to the console, a JSON-lines log and (optionally) an HTTP webhook, and are
drawn on the live view (--show) and/or a recording (--save).

Rules available live: hard braking, accident, scooter crash, animal on road, emergency
vehicle (flashing lights, with direction); dashcam: collision risk, loss of control.
Not yet live (need the whole video in reason.py): fallen-object detector, re-joining
tracks across long occlusions, per-shot structure learning.

Usage (from the repo root):
    python src/realtime.py rtsp://user:pass@192.168.1.10:554/stream1 --show
    python src/realtime.py 0 --show                                   # webcam
    python src/realtime.py data/intersection.mp4 --show --north-deg 0 # file, paced like a camera
    python src/realtime.py data/intersection.mp4 --every-frame --stride 2 --save outputs/rt.mp4
    python src/realtime.py ... --webhook http://127.0.0.1:8000/alert  # POST each alert as JSON
    python src/realtime.py ... --model yolo11s.engine                 # TensorRT (see README)
    python src/realtime.py taipei:138 --show                          # Taipei City traffic camera 138
    python src/realtime.py screen:select --show                       # drag a box around any video on screen
    python src/realtime.py screen:100,200,1280,720                    # a fixed screen area
"""
import argparse
import json
import os
import queue
import re
import ssl
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reason as R                                   # noqa: E402  (rules shared with the offline pipeline)
from detect_track import ALL_IDS, class_label        # noqa: E402
from enhance import Enhancer                         # noqa: E402
from videocheck import require_readable              # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STRUCT_SAMPLE_S = 1.0     # structure learning: one frame a second ...
STRUCT_SAMPLES = 30       # ... the last 30 of them ...
STRUCT_MIN_SAMPLES = 8    # ... starting once 8 are in ...
STRUCT_REBUILD_S = 5.0    # ... rebuilt every 5 s
BUFFER_S = 8.0        # history kept per track (longest rule window + margin)
EVAL_EVERY_S = 0.5    # how often the rules are re-run
ACTIVE_S = 3.0        # a track not seen for this long is no longer evaluated
REPEAT_S = 10.0       # the same kind of alert for the same object is not repeated within this
SHOW_S = 4.0          # an alert stays on screen this long
PREDICT_S = 1.0       # a vehicle that disappears keeps a predicted (dashed) box this long
MAX_DELAY_S = 3.0     # an alert found later than this after the moment is dropped (too late to help)
FREEZE_DIFF = 0.5     # a frame this similar to the last one while traffic is moving = stream stalled
MOVING_DIFF = 1.5     # ... "traffic moving": typical frame-to-frame difference above this
IDENTICAL_DIFF = 0.02  # ... or practically the same picture (any view)
STALL_MIN_S = 0.25    # ... for at least this long (short repeats are encoder frame padding)
STOP_KINDS = {"HARD_DECEL", "ACCIDENT", "MOTO_CRASH"}
MIN_ALERT_FPS = 8.0   # below this many analysed frames per video second, braking and crashes are missed
JITTER_S = 1.5        # live streams (HLS) deliver ~1 s of frames at once: release them at their own pace
EV_CLASSES = {"car", "truck", "bus"}
EV_STOP_FLIPS = 3                   # blinking cycles that make a hard stop "an emergency vehicle arriving"
WINDOW = "Intelligent Traffic Video Analytics"
# Night: traffic cameras raise their gain, so the picture is not darker - but cars shrink to
# headlight glare and the detector's confidence drops to 0.08-0.2. With the day thresholds
# (a track starts at 0.25) such cars are never tracked at all.
NIGHT_CONF = 0.08
NIGHT_IMGSZ = 960     # glare blobs are small: lower thresholds only help at this resolution or above
NIGHT_TRACK = {"track_high_thresh": 0.10, "new_track_thresh": 0.10}
NIGHT_MIN_SEEN = 3    # at night draw a box only once the object was seen this many times


# ---------------------------------------------------------------- input
TAIPEI_BASE = os.environ.get("TAIPEI_CCTV_BASE", "https://hls.bote.gov.taipei")
TAIPEI_VIEW_S = 150   # the site allows 150 s of viewing per page load; one run = one view


def _tls_context():
    """Default certificate checking, minus Python 3.13's extra strict X.509 rules:
    the Taipei camera site's certificate has no Subject Key Identifier, which 3.13
    rejects ("Missing Subject Key Identifier") although browsers accept it. The
    certificate chain and host name are still verified."""
    ctx = ssl.create_default_context()
    ctx.verify_flags &= ~getattr(ssl, "VERIFY_X509_STRICT", 0)
    return ctx


def _http_json(url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout, context=_tls_context()) as r:
        return json.loads(r.read().decode("utf-8"))


def resolve_source(src, duration_s):
    """`taipei:<camera id>` -> HLS address of a Taipei City traffic camera
    (臺北市交通管制工程處, e.g. https://hls.bote.gov.taipei/live/index.html?id=138).
    The stream is started on request, as the camera's web page does, and each run is
    limited to the 150 s per view that the page itself allows. Continuous use needs
    the city's value-added-use authorisation (申請介接臺北市 CCTV)."""
    m = re.fullmatch(r"taipei:(\d+)", str(src).strip())
    if not m:
        return src, duration_s
    ccd = m.group(1)
    info = _http_json(f"{TAIPEI_BASE}/live/_api/camera/by-ccd/{ccd}")
    print(f"[source] Taipei camera {ccd}: {info.get('name')}  state={info.get('state')}", flush=True)
    _http_json(f"{TAIPEI_BASE}/api/initVideoWithIP", {"fqid": info["fqid"], "ccd_id": ccd, "name": info["name"]})
    for _ in range(30):                                   # the stream is converted on demand
        if _http_json(f"{TAIPEI_BASE}/api/checkVideoStatus", {"ccd_id": ccd}).get("status") == "ready":
            break
        time.sleep(2)
    else:
        raise SystemExit(f"Taipei camera {ccd}: stream did not become ready")
    if duration_s is None or duration_s > TAIPEI_VIEW_S:
        print(f"[source] limited to {TAIPEI_VIEW_S} s, the viewing time the camera page allows per view", flush=True)
        duration_s = TAIPEI_VIEW_S
    return f"{TAIPEI_BASE}/streamapi_{ccd}/index.m3u8?cookieCheck=1", duration_s


class ScreenSource(threading.Thread):
    """Capture part of the screen as a live source: any video playing on screen (a web
    camera page, a YouTube live stream, a video call) can be analysed this way.
        screen              whole main monitor
        screen:2            monitor 2
        screen:x,y,w,h      that rectangle (screen pixels)
        screen:select       drag a box on a screenshot of the main monitor (screen:select:2 = monitor 2)
    Only the newest capture is kept, like a live camera."""

    def __init__(self, spec, fps=15.0, duration_s=None, trim=True):
        super().__init__(daemon=True)
        import mss
        self.live, self.every_frame = True, False
        self.fps = float(fps)
        self.duration_s = duration_s
        arg = str(spec).strip()[len("screen"):].lstrip(":")
        with (getattr(mss, "MSS", None) or mss.mss)() as sct:
            mons = sct.monitors                        # [0] = all monitors, [1] = main, [2] ...
            if arg.startswith("select"):
                idx = int(arg.split(":")[1]) if ":" in arg else 1
                box = select_region(sct, mons[idx])
            elif re.fullmatch(r"\d+", arg or "1"):
                m = mons[int(arg or 1)]
                box = (m["left"], m["top"], m["width"], m["height"])
            elif re.fullmatch(r"-?\d+,-?\d+,\d+,\d+", arg):
                box = tuple(int(v) for v in arg.split(","))
            else:
                raise SystemExit(f"unknown screen source '{spec}' (use screen, screen:2, screen:x,y,w,h or screen:select)")
            if trim:
                box = trim_box(sct, box)
        x, y, w, h = box
        w, h = w - w % 2, h - h % 2                    # even size for the video writer
        if w < 64 or h < 64:
            raise SystemExit("the selected area is too small")
        self.box = {"left": x, "top": y, "width": w, "height": h}
        self.width, self.height = w, h
        self.q = queue.Queue(maxsize=1)
        self.stopped = False
        self.grabbed = self.dropped = self.epoch = 0
        print(f"[source] screen area x={x} y={y} w={w} h={h}  (reuse with: screen:{x},{y},{w},{h})", flush=True)

    def run(self):
        import mss
        with (getattr(mss, "MSS", None) or mss.mss)() as sct:                         # mss handles must be created in the thread that uses them
            t0 = time.monotonic()
            due = t0
            while not self.stopped:
                now = time.monotonic()
                if self.duration_s is not None and now - t0 > self.duration_s:
                    break
                frame = np.ascontiguousarray(np.asarray(sct.grab(self.box))[:, :, :3])   # BGRA -> BGR
                self.grabbed += 1
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                self.q.put((frame, now - t0, time.monotonic(), 0))
                due += 1.0 / self.fps
                wait = due - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -1.0:                      # fell behind: do not try to catch up
                    due = time.monotonic()
        self.q.put(None)

    def read(self):
        return self.q.get()

    def stop(self):
        self.stopped = True


def content_bounds(img, level=24, share=0.15):
    """Rows/columns of the picture inside black bars (a player window, letterboxing).
    Returns (x0, y0, x1, y1) or None when there are no bars worth removing."""
    g = img.max(axis=2) if img.ndim == 3 else img
    lit = g > level

    def longest_run(on):
        best, start = (0, 0), None
        for i, v in enumerate(list(on) + [False]):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if i - start > best[1] - best[0]:
                    best = (start, i)
                start = None
        return best

    y0, y1 = longest_run(lit.mean(axis=1) >= share)      # longest band of lit rows: skips title bars and player controls
    if y1 - y0 < 32:
        return None
    x0, x1 = longest_run(lit[y0:y1].mean(axis=0) >= share)
    h, w = g.shape
    if x1 - x0 < 32 or (x1 - x0) * (y1 - y0) < 0.2 * w * h:
        return None
    if (x1 - x0) >= 0.97 * w and (y1 - y0) >= 0.97 * h:  # nothing to remove
        return None
    return x0, y0, x1, y1


def trim_box(sct, box, seconds=1.0, shots=6):
    """Shrink a screen area to the video inside it, using the brightest value of each pixel
    over about a second so a dark scene is not mistaken for a black bar."""
    x, y, w, h = box
    area = {"left": x, "top": y, "width": w, "height": h}
    peak = None
    for _ in range(shots):
        f = np.asarray(sct.grab(area))[:, :, :3]
        peak = f.copy() if peak is None else np.maximum(peak, f)
        time.sleep(seconds / shots)
    b = content_bounds(peak)
    if b is None:
        return box
    x0, y0, x1, y1 = b
    print(f"[source] removed black borders: {w}x{h} -> {x1 - x0}x{y1 - y0}  (keep them with --screen-trim off)", flush=True)
    return (x + x0, y + y0, x1 - x0, y1 - y0)


def select_region(sct, monitor):
    """Show a screenshot and let the user drag a box around the video to analyse."""
    wait = int(os.environ.get("SCREEN_SELECT_DELAY", "5"))
    if wait > 0:
        print(f"[source] Capturing the screen in {wait} s: switch to the video and keep this window off it ...", flush=True)
        for left in range(wait, 0, -1):
            print(f"  {left} ...", flush=True)
            time.sleep(1)
    shot = np.ascontiguousarray(np.asarray(sct.grab(monitor))[:, :, :3])
    scale = min(1.0, 1280 / shot.shape[1], 720 / shot.shape[0])
    view = cv2.resize(shot, None, fx=scale, fy=scale) if scale < 1 else shot
    title = "Drag a box around the video, then press ENTER (C = cancel)"
    print("[source] " + title, flush=True)
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)   # keep it in front of the console window
    except cv2.error:
        pass
    x, y, w, h = cv2.selectROI(title, view, showCrosshair=False, fromCenter=False)
    cv2.destroyWindow(title)
    if w == 0 or h == 0:
        raise SystemExit("no area selected")
    return (monitor["left"] + int(x / scale), monitor["top"] + int(y / scale), int(w / scale), int(h / scale))


class FrameSource(threading.Thread):
    """Reads frames in the background.

    Live sources (camera index, rtsp://, http://): only the newest frame is kept, so when
    the detector is slower than the camera it skips frames instead of lagging behind.
    The stream is reopened if it drops.
    Files: paced at their own fps to imitate a camera (same frame skipping), or with
    every_frame=True handed over one by one (for testing; nothing is skipped)."""

    def __init__(self, src, every_frame=False, stride=1, start_s=0.0, duration_s=None):
        super().__init__(daemon=True)
        self.src = int(src) if str(src).isdigit() else str(src)
        self.live = isinstance(self.src, int) or "://" in self.src
        if not self.live:
            require_readable(self.src)                 # AV1 etc.: stop with a fix instead of "0 alerts"
        self.every_frame = every_frame and not self.live
        self.stride = max(1, stride)
        self.cap = self._open()
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open source: {src}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        if self.fps > 120 or self.fps < 1:
            self.fps = 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.start_frame = 0
        if not self.live and start_s:
            self.start_frame = int(start_s * self.fps)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        self.duration_s = duration_s
        self.end_frame = None if duration_s is None or self.live else self.start_frame + int(duration_s * self.fps)
        self.q = queue.Queue(maxsize=8 if self.every_frame else 1)
        self.stopped = False
        self.grabbed = 0
        self.dropped = 0
        self.epoch = 0                                 # bumped on every reconnect
        self._sync, self._last_pts = None, 0.0         # stream-time pacing of live sources

    def _open(self):
        cap = cv2.VideoCapture(self.src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # ask the backend not to queue old frames
        return cap

    def _pace(self, now, pts, t0):
        """Segment-based streams (HLS) hand over a second of frames in a burst; keeping only
        the newest would leave ~1 frame/s. Release each frame at the time its own timestamp
        says (plus a small buffer), so the detector sees an even stream. Returns stream time."""
        if pts <= 0:                                   # no usable timestamps: wall clock
            return now - t0
        if (self._sync is None or pts < self._last_pts - 1.0
                or self._sync[1] + (pts - self._sync[0]) + JITTER_S < now - 3.0):
            self._sync = (pts, now)                    # start, discontinuity, or fell far behind
        self._last_pts = pts
        release = self._sync[1] + (pts - self._sync[0]) + JITTER_S
        if release > now:
            time.sleep(release - now)
        return (self._sync[1] - t0) + (pts - self._sync[0])

    def _timed_out(self, t0):
        return self.live and self.duration_s is not None and time.monotonic() - t0 > self.duration_s

    def run(self):
        t0 = time.monotonic()
        idx = self.start_frame - 1
        backoff = 0
        while not self.stopped:
            ok = self.cap.grab()
            if not ok:
                if not self.live:
                    break
                # camera / network hiccup: reconnect with back-off (1, 2, 4 ... 10 s)
                if backoff == 0:
                    print(f"[source] stream lost at {time.monotonic() - t0:.1f}s, reconnecting ...", flush=True)
                self.cap.release()
                backoff = min(10.0, max(1.0, backoff * 2))
                end = time.monotonic() + backoff
                while time.monotonic() < end and not self.stopped and not self._timed_out(t0):
                    time.sleep(0.2)
                if self.stopped or self._timed_out(t0):
                    break
                self.cap = self._open()
                if self.cap.isOpened():
                    self.epoch += 1                    # tracks from before the gap are stale
                    self._sync = None
                    print(f"[source] reconnected at {time.monotonic() - t0:.1f}s", flush=True)
                continue
            backoff = 0
            idx += 1
            if self.end_frame is not None and idx >= self.end_frame:
                break
            if (idx - self.start_frame) % self.stride:
                continue
            ok, frame = self.cap.retrieve()
            if not ok:
                continue
            self.grabbed += 1
            if self.live:
                if self._timed_out(t0):
                    break
                media_t = self._pace(time.monotonic(), self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, t0)
            else:
                media_t = idx / self.fps
                if not self.every_frame:              # imitate a camera: frame i arrives at i/fps
                    wait = t0 + (idx - self.start_frame) / self.fps - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
            item = (frame, media_t, time.monotonic(), self.epoch)
            if self.every_frame:
                self.q.put(item)
            else:
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                self.q.put(item)
        self.q.put(None)

    def read(self):
        return self.q.get()

    def stop(self):
        self.stopped = True


# ---------------------------------------------------------------- reasoning
class OnlineReasoner:
    """Keeps the last BUFFER_S seconds of every track and re-runs the offline rules on
    that window. A rule that needs to see what happens *after* a moment (a hard brake
    must stay slow for 1.5 s) simply fires once that much has been observed, so each
    alert carries its detection delay."""

    def __init__(self, width, height, moving_camera=False, north_deg=None):
        self.w, self.h = width, height
        self.moving = moving_camera
        self.north = north_deg
        self.rows = defaultdict(deque)            # track id -> recent rows
        self.by_frame = defaultdict(list)         # frame no -> rows
        self.frame_t = deque()                    # (frame no, t) in arrival order, for pruning
        self.lights = defaultdict(deque)          # track id -> (t, (red, blue)) roof-light scores
        self.ev_prob = {}                         # track id -> emergency-vehicle probability
        self.emitted = deque()                    # recent alerts, to avoid repeats
        self.final = set()                        # (kind, id): wrecks are not reported twice
        self.night = False                        # headlight glare can hide a car: not an impact
        self.stalls = deque()                     # times the stream froze
        self.alias = {}                           # tracker id -> key of the track it continues
        self.n_split = 0
        self.last_eval = -1e9
        self._clf = None
        # fixed structure (poles, overhead arms, letterbox), learned from the stream itself the way the
        # offline pipeline learns it per shot: a box cut by a pole is not braking (Data_7: a bus and a
        # car passing the pole/arm were reported as hard braking before this)
        self.struct = None                        # (struct mask 640x360, x_lo, x_hi) once learned
        self.struct_frames = deque(maxlen=STRUCT_SAMPLES)
        self.struct_occ = deque(maxlen=STRUCT_SAMPLES)
        self.struct_last_sample = -1e9
        self.struct_last_build = -1e9

    def note_stall(self, t):
        """A frozen stream makes every car 'stop dead' at once - not braking."""
        self.stalls.append(t)
        while self.stalls and t - self.stalls[0] > BUFFER_S:
            self.stalls.popleft()

    def _during_stall(self, e):
        if e["kind"] not in STOP_KINDS:
            return False
        t0, t1 = e["t"] - e.get("decel_s", 0.0) - 0.5, e["t"] + R.STAY_SLOW_S
        return any(t0 <= s <= t1 for s in self.stalls)

    def reset(self):                              # scene cut: old tracks belong to another view
        self.struct = None
        self.struct_frames.clear()
        self.struct_occ.clear()
        self.rows.clear()
        self.by_frame.clear()
        self.frame_t.clear()
        self.lights.clear()
        self.alias.clear()
        self.emitted.clear()                      # positions of earlier alerts refer to the old view

    def _rejoin(self, r, seen_keys):
        """Impacts, smoke and debris hide a car for a moment and the tracker restarts it
        under a new ID - exactly at the moving->stopped moment we care about. A new vehicle
        track that starts where a just-lost one should be continues the old track
        (the live counterpart of reason.stitch)."""
        if r["cls"] not in R.VEHICLES:
            return None
        bx, by = (r["xyxy"][0] + r["xyxy"][2]) / 2, (r["xyxy"][1] + r["xyxy"][3]) / 2
        bh = r["xyxy"][3] - r["xyxy"][1]
        best = None
        for key, dq in self.rows.items():
            last = dq[-1]
            gap = r["t"] - last["t"]
            x1, y1, x2, y2 = last["xyxy"]
            m = 0.03 * self.w
            if (key in seen_keys or len(dq) < 3 or not 0 < gap <= 1.5 or last["cls"] not in R.VEHICLES
                    or not (x1 > m and x2 < self.w - m and y1 > m and y2 < self.h - m) or y2 - y1 < 0.06 * self.h):
                continue
            tail = [q for q in dq if last["t"] - q["t"] <= 0.5]
            vx = vy = 0.0
            if len(tail) >= 2 and tail[-1]["t"] > tail[0]["t"]:
                dt = tail[-1]["t"] - tail[0]["t"]
                vx = ((tail[-1]["xyxy"][0] + tail[-1]["xyxy"][2]) - (tail[0]["xyxy"][0] + tail[0]["xyxy"][2])) / 2 / dt
                vy = ((tail[-1]["xyxy"][1] + tail[-1]["xyxy"][3]) - (tail[0]["xyxy"][1] + tail[0]["xyxy"][3])) / 2 / dt
            ah = y2 - y1
            dist = np.hypot(bx - ((x1 + x2) / 2 + vx * gap), by - ((y1 + y2) / 2 + vy * gap)) / max(ah, bh)
            if dist <= 0.8 and 0.6 <= bh / max(ah, 1) <= 1.6 and (best is None or dist < best[0]):
                best = (dist, key)
        return best and best[1]

    @staticmethod
    def _jumped(a, b):
        """Same rule as reason.split_at_jumps: further / bigger change than a vehicle can make."""
        ha, hb = a["xyxy"][3] - a["xyxy"][1], b["xyxy"][3] - b["xyxy"][1]
        wa, wb = a["xyxy"][2] - a["xyxy"][0], b["xyxy"][2] - b["xyxy"][0]
        steps = max(1.0, (b["t"] - a["t"]) * 15.0)          # in 15 fps frames
        d = np.hypot((a["xyxy"][0] + a["xyxy"][2] - b["xyxy"][0] - b["xyxy"][2]) / 2,
                     (a["xyxy"][1] + a["xyxy"][3] - b["xyxy"][1] - b["xyxy"][3]) / 2)
        ratio = max(ha / max(hb, 1), hb / max(ha, 1), wa / max(wb, 1), wb / max(wa, 1))
        return d / max(ha, hb, wa, wb, 1.0) > 0.6 * steps or ratio > 1.7

    def add(self, f, t, frame, dets):
        seen = {self.alias.get(r["id"], r["id"]) for r in dets if r["id"] in self.alias or r["id"] in self.rows}
        for r in dets:
            key = self.alias.get(r["id"], r["id"])
            if key in self.rows and self._jumped(self.rows[key][-1], r):
                # the tracker handed this ID to another object (or kept it across a cut):
                # continue under a fresh key so the jump is not read as motion
                self.n_split += 1
                self.alias[r["id"]] = key = (r["id"], self.n_split)
            if key not in self.rows:
                old = self._rejoin(r, seen)
                if old is not None:
                    self.alias[r["id"]] = key = old
                    r = dict(r, stitch=True)
                    seen.add(old)
            self.rows[key].append(r)
            x1, y1, x2, y2 = r["xyxy"]
            if r["cls"] in EV_CLASSES and R.light_box_ok(r["xyxy"], self.w, self.h):
                self.lights[key].append((t, R.light_score(frame, r["xyxy"])))
        self.by_frame[f] = dets
        self.frame_t.append((f, t))
        if not self.moving:
            self._learn_structure(t, frame, dets)
        horizon = t - BUFFER_S
        for store in (self.rows, self.lights):
            for k in list(store):
                dq = store[k]
                while dq and (dq[0]["t"] if isinstance(dq[0], dict) else dq[0][0]) < horizon:
                    dq.popleft()
                if not dq:
                    del store[k]
        if len(self.alias) > 500:                 # forget aliases of tracks that have aged out
            self.alias = {a: k for a, k in self.alias.items() if k in self.rows}
        while self.frame_t and self.frame_t[0][1] < horizon:
            self.by_frame.pop(self.frame_t.popleft()[0], None)
        if t - self.last_eval < EVAL_EVERY_S:
            return []
        self.last_eval = t
        return self._evaluate(t, f, frame)

    def _learn_structure(self, t, frame, dets):
        """One sample a second; rebuild every STRUCT_REBUILD_S from the last STRUCT_SAMPLES samples
        (median picture -> persistent edges, minus places road users occupy much of the time)."""
        W, H = 640, 360
        if t - self.struct_last_sample >= STRUCT_SAMPLE_S:
            self.struct_last_sample = t
            self.struct_frames.append(cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2GRAY))
            m = np.zeros((H, W), np.uint8)
            for o in dets:
                x1, y1, x2, y2 = o["xyxy"]
                m[int(y1 * H / self.h):int(y2 * H / self.h) + 1, int(x1 * W / self.w):int(x2 * W / self.w) + 1] = 1
            self.struct_occ.append(m)
        if len(self.struct_frames) >= STRUCT_MIN_SAMPLES and t - self.struct_last_build >= STRUCT_REBUILD_S:
            self.struct_last_build = t
            med = np.median(np.stack(self.struct_frames), axis=0).astype(np.uint8)
            edges = cv2.Canny(cv2.GaussianBlur(med, (3, 3), 0), 60, 150)
            struct = cv2.dilate(edges, np.ones((7, 7), np.uint8)) > 0
            struct &= np.mean(np.stack(self.struct_occ), axis=0) < 0.3
            cols = np.where(med.mean(axis=0) > 15)[0]
            xl, xr = (int(cols[0]), int(cols[-1])) if len(cols) else (0, W - 1)
            self.struct = (struct, xl, xr)

    def _evaluate(self, now, f_now, frame):
        tracks = {tid: list(dq) for tid, dq in self.rows.items() if now - dq[-1]["t"] <= ACTIVE_S}
        if not tracks:
            return []
        if self.moving:
            events = R.dashcam_events(tracks, self.w, self.h) + R.loss_of_control_events(tracks, self.w, self.h)
        else:
            night = frozenset(self.by_frame) if self.night else frozenset()
            st = self.struct
            events = R.fixed_camera_events(tracks, self.by_frame, self.w, self.h, night, None,
                                           (lambda f, st=st: st) if st is not None else None)
            events = R.without_ev_stops(events, self._flashing_ids(events))
        located = R.animal_events(tracks, self.w, self.h) + self._emergency(tracks, now, f_now, frame)
        for e in located:
            e["pos"] = [round(e["_xy"][0]), round(e["_xy"][1])]   # image position, for receivers
        events += R.dedupe(located)
        new = []
        for e in sorted(events, key=lambda e: e["t"]):
            e.pop("_xy", None)
            if now - e["t"] > MAX_DELAY_S or self._during_stall(e):
                continue
            if self._is_new(e, now):
                e["detected_at"] = round(now, 2)
                e["delay_s"] = max(0.0, round(now - e["t"], 2))
                new.append(e)
        return new

    def _is_new(self, e, now):
        while self.emitted and now - self.emitted[0]["detected_at"] > REPEAT_S + BUFFER_S:
            self.emitted.popleft()
        ids = set(e["ids"])
        if any((e["kind"], i) in self.final for i in ids):
            return False
        for o in self.emitted:
            if o["kind"] != e["kind"] or abs(o["t"] - e["t"]) > REPEAT_S or e["level"] > o["level"]:
                continue
            if ids & set(o["ids"]):
                return False
            # same ambulance / animal under a new tracker ID: same kind, nearby, shortly after
            if "pos" in e and "pos" in o and np.hypot(e["pos"][0] - o["pos"][0], e["pos"][1] - o["pos"][1]) \
                    < 0.35 * np.hypot(self.w, self.h):
                return False
        self.emitted.append(e)
        if e["level"] == 2 and e["kind"] in ("ACCIDENT", "MOTO_CRASH", "EMERGENCY_VEHICLE", "LOSS_OF_CONTROL"):
            self.final.update((e["kind"], i) for i in ids)
        return True

    def _classify(self, frame, box):
        if not R.EV_MODEL.exists():
            return 0.0
        if self._clf is None:
            from ultralytics import YOLO
            self._clf = YOLO(str(R.EV_MODEL))
            self._em = [i for i, n in self._clf.names.items() if n == "emergency"][0]
        x1, y1, x2, y2 = box
        px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        c = frame[int(max(0, y1 - py)):int(min(self.h, y2 + py)), int(max(0, x1 - px)):int(min(self.w, x2 + px))]
        if not c.size:
            return 0.0
        return float(self._clf.predict(c, imgsz=224, verbose=False)[0].probs.data[self._em])

    def _flashing_ids(self, events):
        """Track ids among the HARD_DECEL alerts whose roof lights are blinking right now."""
        out = set()
        for e in events:
            if e["kind"] != "HARD_DECEL":
                continue
            for tid in e.get("ids", ()):
                ser = list(self.lights.get(self.alias.get(tid, tid), []))
                ts = [t for t, _ in ser]
                # 3 full on/off cycles (the alert itself needs 4): at the moment it stops, a fire engine that
                # just drove in has only a couple of seconds of light samples (w07_02: 3 red cycles at 5.6 s).
                # Steady brake lights give at most one cycle, amber indicators are not red or blue.
                if (R.flashing(ts, [v[0] for _, v in ser], min_flips=EV_STOP_FLIPS)[0]
                        or R.flashing(ts, [v[1] for _, v in ser], min_flips=EV_STOP_FLIPS)[0]):
                    out.add(tid)
        return out

    def _emergency(self, tracks, now, f_now, frame):
        out = []
        for tid, rows in tracks.items():
            if (R.track_class(rows) not in EV_CLASSES or rows[-1]["t"] - rows[0]["t"] < 1.0
                    or ("EMERGENCY_VEHICLE", tid) in self.final):
                continue
            ser = list(self.lights.get(tid, []))
            ts = [t for t, _ in ser]
            blink_r, nr = R.flashing(ts, [v[0] for _, v in ser])
            blink_b, nb = R.flashing(ts, [v[1] for _, v in ser])
            if not (blink_r or blink_b):
                continue
            if tid not in self.ev_prob and rows[-1]["f"] == f_now:
                self.ev_prob[tid] = self._classify(frame, rows[-1]["xyxy"])
            p = self.ev_prob.get(tid, 0.0)
            moving = not R.is_static(rows)
            hd = R.heading(rows, None if self.moving else self.north)
            frm, to = (hd["from"], hd["to"]) if hd else (None, None)
            msg = R.ev_message(p >= R.EV_PROB, tid, hd, moving, 2)
            x1, y1, x2, y2 = rows[-1]["xyxy"]
            out.append({"_xy": ((x1 + x2) / 2, (y1 + y2) / 2, y2 - y1), "t": round(now, 3), "f": rows[-1]["f"],
                        "kind": "EMERGENCY_VEHICLE", "level": 2, "ids": [tid], "emergency_prob": round(p, 2),
                        "flashing": True, "flips_red_blue": [nr, nb], "from": frm, "to": to,
                        **({"from_deg": hd["from_deg"], "to_deg": hd["to_deg"], "ref": hd["ref"]} if hd else {}),
                        "message": msg})
        return out


# ---------------------------------------------------------------- output
class Webhook(threading.Thread):
    """POSTs each alert as JSON without holding up the video loop."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.q, self.failed = url, queue.Queue(), 0

    def send(self, event):
        self.q.put(event)

    def run(self):
        while True:
            e = self.q.get()
            try:
                req = urllib.request.Request(self.url, data=json.dumps(e, ensure_ascii=False).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=3).read()
            except Exception as ex:                      # a dead receiver must not stop the system
                self.failed += 1
                if self.failed <= 3:
                    print(f"[webhook] {ex}", flush=True)


class Renderer:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.font = R.load_font(int(height * 0.034))
        self.small = R.load_font(int(height * 0.024))

    def draw(self, frame, dets, predicted, alerts, now, hud):
        hot = {}
        for e in alerts:
            for i in e["ids"]:
                hot[i] = max(hot.get(i, 0), e["level"])
        th = max(2, self.h // 360)
        for o, occluded in [(d, False) for d in dets] + [(p, True) for p in predicted]:
            x1, y1, x2, y2 = map(int, o["xyxy"])
            lvl = hot.get(o["id"], 0)
            base = ((255, 200, 0) if o["cls"] in ("person", "bicycle", "motorcycle")
                    else (255, 0, 255) if o["cls"] in R.ANIMALS else (80, 220, 80))
            col = (0, 0, 255) if lvl == 2 else (0, 165, 255) if lvl == 1 else base
            if occluded:
                R.dashed_rect(frame, (x1, y1), (x2, y2), col, th)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, th * (2 if lvl else 1))
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")
        for o, occluded in [(d_, False) for d_ in dets] + [(p, True) for p in predicted]:
            zh = R.LANG == "zh"
            name = ("人" if zh else "person") if o["cls"] == "person" else R.cname(o["cls"])
            d.text((o["xyxy"][0], max(0, o["xyxy"][1] - self.h * 0.03)),
                   f"{name} #{o['id']}" + (("（遮擋）" if zh else " (occluded)") if occluded else ""), font=self.small,
                   fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
        d.rectangle([0, 0, d.textbbox((0, 0), hud, font=self.small)[2] + 16, self.h * 0.04], fill=(0, 0, 0, 150))
        d.text((8, 2), hud, font=self.small, fill=(255, 255, 255, 255))
        R.draw_banners(d, sorted(alerts, key=lambda e: (-e["level"], -e["detected_at"])), self.font, self.w, self.h)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def predicted_boxes(reasoner, seen_ids, now, width, height):
    """Vehicles that just vanished (behind a pole, a bus): keep a box where they should be."""
    out = []
    for tid, dq in reasoner.rows.items():
        if tid in seen_ids or not dq or dq[-1]["cls"] not in R.VEHICLES:
            continue
        last = dq[-1]
        gap = now - last["t"]
        if not 0 < gap <= PREDICT_S:
            continue
        tail = [r for r in dq if last["t"] - r["t"] <= 0.5]
        if len(tail) < 3 or tail[-1]["t"] <= tail[0]["t"]:
            continue
        dt = tail[-1]["t"] - tail[0]["t"]
        vx = ((tail[-1]["xyxy"][0] + tail[-1]["xyxy"][2]) - (tail[0]["xyxy"][0] + tail[0]["xyxy"][2])) / 2 / dt
        vy = ((tail[-1]["xyxy"][1] + tail[-1]["xyxy"][3]) - (tail[0]["xyxy"][1] + tail[0]["xyxy"][3])) / 2 / dt
        x1, y1, x2, y2 = last["xyxy"]
        box = [x1 + vx * gap, y1 + vy * gap, x2 + vx * gap, y2 + vy * gap]
        if box[0] > 0 and box[1] > 0 and box[2] < width and box[3] < height:
            out.append({"id": tid, "cls": last["cls"], "xyxy": box})
    return out


def parse_hours(spec):
    a, b = (int(v) for v in spec.split("-"))
    return a, b


def night_now(mode, live, hours):
    """auto: live sources show the present, so go by the clock (default 18:00-06:00);
    recorded files are left in day mode unless --night on."""
    if mode in ("on", "off"):
        return mode == "on"
    if not live:
        return False
    h, (a, b) = datetime.now().hour, hours
    return (h >= a or h < b) if a > b else (a <= h < b)


def apply_night(model, night, day_args):
    """Switch the tracker's thresholds in place (BoT-SORT reads them on every update)."""
    try:
        tr = model.predictor.trackers[0]
    except (AttributeError, IndexError, TypeError):
        return False
    for k, v in NIGHT_TRACK.items():
        setattr(tr.args, k, v if night else day_args.setdefault(k, getattr(tr.args, k)))
    return True


def pick_device(want):
    import torch
    if want != "auto":
        return want, want not in ("cpu", "mps")
    if torch.cuda.is_available():
        return "0", True
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", False
    return "cpu", False


# ---------------------------------------------------------------- main loop
def main(hub=None, source=None):
    """One analysis run. With --web, `hub` and `source` carry the web server and the video
    chosen on the console into the next run; returns (hub, next source or None)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="camera index (0), rtsp:// / http(s):// / .m3u8 URL, a video file, "
                                   "taipei:<id> for a Taipei City traffic camera, or screen / screen:select / "
                                   "screen:x,y,w,h to analyse part of the screen")
    ap.add_argument("--screen-fps", type=float, default=15.0, help="capture rate for screen sources")
    ap.add_argument("--screen-trim", choices=["on", "off"], default="on",
                    help="screen sources: cut away black bars and window edges around the video")
    ap.add_argument("--night", choices=["auto", "on", "off"], default="auto",
                    help="night settings (lower thresholds for cars seen as headlight glare); "
                         "auto = by the clock for live sources")
    ap.add_argument("--night-hours", default="18-6", help="hours counted as night in auto mode")
    ap.add_argument("--web", action="store_true",
                    help="serve the console (http://localhost:PORT/) and driver screen (/driver)")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--web-lan", action="store_true",
                    help="also accept other devices on the same network (e.g. a phone for /driver)")
    ap.add_argument("--web-open", action="store_true",
                    help="open the console in the default browser once the server is up")
    ap.add_argument("--web-hold", action="store_true",
                    help="keep the web pages up after the video ends (stop with Ctrl+C)")
    ap.add_argument("--lang", choices=["en", "zh"], default="en",
                    help="language of alerts, video labels and the web pages (en = English, zh = Traditional Chinese)")
    ap.add_argument("--camera", choices=["cctv", "dashcam"], default="cctv")
    ap.add_argument("--enhance", default="off",
                    help="clean up frames before YOLO: off (default), auto, or a list of "
                         "rain,jpeg,night,glare,blur (see src/enhance.py)")
    ap.add_argument("--model", default="yolo11s.pt", help="yolo11n/s/m .pt, or a TensorRT .engine")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--tracker", default=str(ROOT / "configs" / "botsort_tuned.yaml"))
    ap.add_argument("--device", default="auto", help="auto (GPU if present), cpu, 0, mps")
    ap.add_argument("--north-deg", type=float, default=None, help="image angle of north (0 = up, clockwise)")
    ap.add_argument("--max-box-frac", type=float, default=0.30)
    ap.add_argument("--show", action="store_true",
                    help="open a live window (quit with q, Esc or its close button; Ctrl+C in the terminal also works)")
    ap.add_argument("--save", default=None, help="record the annotated view to this .mp4")
    ap.add_argument("--events", default=None, help="alert log (JSON lines); default outputs/realtime/")
    ap.add_argument("--webhook", default=None, help="POST every alert as JSON to this URL")
    ap.add_argument("--dump-tracks", default=None,
                    help="also write every tracked box (JSON lines, same format as detect_track.py) for later analysis")
    ap.add_argument("--every-frame", action="store_true", help="files only: process every frame, no skipping")
    ap.add_argument("--stride", type=int, default=1, help="files only: use every Nth frame")
    ap.add_argument("--start", type=float, default=0.0, help="files only: start at this second")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds of video")
    args = ap.parse_args()
    if source is not None:
        args.source = source
    R.set_lang(args.lang)

    print(f"[start] loading model {args.model} ...", flush=True)
    from ultralytics import YOLO
    device, half = pick_device(args.device)
    model = YOLO(args.model)
    enhancer = Enhancer(args.enhance)     # only the YOLO input changes; lights and debris use the original
    print(f"[start] model ready ({device})", flush=True)
    if str(args.source).startswith("screen"):
        src = ScreenSource(args.source, args.screen_fps, args.duration, trim=args.screen_trim == "on")
        if args.show:
            print("[source] keep the result window outside the captured area (or on another monitor), "
                  "otherwise it captures itself", flush=True)
    else:
        source, duration = resolve_source(args.source, args.duration)
        src = FrameSource(source, args.every_frame, args.stride, args.start, duration)
    W, H = src.width, src.height
    dummy = np.zeros((H, W, 3), np.uint8)
    fp16 = {"half": True} if half else {}             # FP16 only on CUDA (newer ultralytics warns on half=False)
    model.predict(dummy, imgsz=args.imgsz, device=device, verbose=False, **fp16)   # warm-up
    print(f"source {args.source}  {W}x{H} @ {src.fps:.1f} fps  live={src.live}  device={device} half={half}  "
          f"model={args.model} imgsz={args.imgsz}", flush=True)

    reasoner = OnlineReasoner(W, H, args.camera == "dashcam", args.north_deg)
    render = args.show or args.save or args.web
    renderer = Renderer(W, H) if render else None
    meta = {"source": str(args.source), "model": args.model, "device": device,
            "width": W, "height": H, "camera": args.camera, "lang": args.lang,
            "north_deg": args.north_deg, "started": datetime.now().isoformat()}
    if hub is not None:                                # next video, same web server
        hub.reset(meta)
    elif args.web:
        from web_server import WebHub, lan_ip
        host = "0.0.0.0" if args.web_lan else "127.0.0.1"
        try:
            hub = WebHub(host, args.web_port, meta)
        except OSError as e:
            raise SystemExit(f"[web] cannot use port {args.web_port} ({e.strerror}). Another analysis may still be "
                             f"running: close its window, or add --web-port {args.web_port + 1}.")
        print(f"[web] console  http://localhost:{args.web_port}/", flush=True)
        print(f"[web] driver   http://localhost:{args.web_port}/driver", flush=True)
        if args.web_lan and lan_ip():
            print(f"[web] on other devices: http://{lan_ip()}:{args.web_port}/driver", flush=True)
        if args.web_open:
            import webbrowser
            webbrowser.open(f"http://localhost:{args.web_port}/")
    kind_totals, last_stats = Counter(), 0.0
    writer, rec_t, out_fps = None, None, src.fps
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        out_fps = src.fps / max(1, args.stride) if args.every_frame else src.fps
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))
    ev_path = Path(args.events) if args.events else ROOT / "outputs" / "realtime" / f"events_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    ev_log = open(ev_path, "a", encoding="utf-8")
    hook = Webhook(args.webhook) if args.webhook else None
    dump = open(args.dump_tracks, "w") if args.dump_tracks else None
    if hook:
        hook.start()

    votes = defaultdict(Counter)
    last_seen = {}
    on_screen = []
    prev_g, diffs, freeze_run = None, deque(maxlen=30), []
    loop_t, lat = deque(maxlen=30), []
    seen_t, slow, slow_told = deque(maxlen=30), False, False
    n, n_events, n_frozen, t_start, cur_epoch = 0, 0, 0, time.monotonic(), 0
    hours = parse_hours(args.night_hours)
    night, night_checked, night_applied, day_track = None, -1e9, False, {}
    src.start()
    try:
        while True:
            item = src.read()
            if item is None or (hub and hub.pending()):    # finished, or another video was chosen
                break
            frame, t, captured, epoch = item
            if epoch != cur_epoch:                     # stream came back after a gap: start tracking afresh
                cur_epoch = epoch
                reasoner.reset()
                votes.clear()
                night_applied = False
                prev_g = None
                try:
                    model.predictor.trackers[0].reset()
                except Exception:
                    pass
            # scene cut (camera switched / replay): restart tracking.
            # frozen stream (same picture again while traffic moves): skip the frame.
            g = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_g is not None:
                dd = float(np.mean(np.abs(g - prev_g)))
                med = float(np.median(diffs)) if diffs else dd
                # identical pictures also count on their own: in a mostly static view (Data_7, a wide
                # intersection) the usual difference is only ~0.1, so "while traffic moves" never held
                if (dd < FREEZE_DIFF and med > MOVING_DIFF) or dd < IDENTICAL_DIFF:
                    freeze_run.append(t)
                    if freeze_run[-1] - freeze_run[0] >= STALL_MIN_S:   # short repeats are encoder padding
                        for ft in freeze_run:
                            reasoner.note_stall(ft)
                    n_frozen += 1
                    prev_g = g
                    continue
                freeze_run = []
                if dd > 25 and dd > 4 * max(med, 2.0):
                    print(f"[{t:8.2f}s] scene cut: tracking restarted", flush=True)
                    reasoner.reset()
                    votes.clear()                      # the tracker may reuse IDs from 1 again
                    night_applied = False
                    try:
                        model.predictor.trackers[0].reset()
                    except Exception:
                        pass
                diffs.append(dd)
            prev_g = g

            if time.monotonic() - night_checked > 30:
                night_checked = time.monotonic()
                want = night_now(args.night, src.live, hours)
                if want != night:
                    night, night_applied = want, False
                    reasoner.night = night
                    enhancer.extra = ("night",) if night else ()   # lit streets are too bright for auto to call night
                    print(f"[{t:8.2f}s] night mode {'on' if night else 'off'}", flush=True)
            res = model.track(enhancer(frame), persist=True, tracker=args.tracker,
                              conf=min(args.conf, NIGHT_CONF) if night else args.conf,
                              imgsz=max(args.imgsz, NIGHT_IMGSZ) if night else args.imgsz,
                              classes=list(ALL_IDS), device=device, verbose=False, **fp16)[0]
            if not night_applied:                      # tracker exists after the first call
                night_applied = apply_night(model, night, day_track)
            dets = []
            if res.boxes.id is not None:
                for xyxy, cid, cf, tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                              res.boxes.conf.cpu().numpy(), res.boxes.id.cpu().numpy()):
                    x1, y1, x2, y2 = map(float, xyxy)
                    if (x2 - x1) * (y2 - y1) > args.max_box_frac * W * H:
                        continue
                    tid = int(tid)
                    votes[tid][int(cid)] += float(cf)               # confidence-weighted class vote per track
                    last_seen[tid] = t
                    dets.append({"f": n, "t": round(t, 3), "id": tid,
                                 "cls": class_label(votes[tid].most_common(1)[0][0]), "conf": round(float(cf), 3),
                                 "xyxy": [round(v, 1) for v in (x1, y1, x2, y2)]})
            if n % 300 == 0:                                        # forget long-gone tracks
                for tid in [k for k, s in last_seen.items() if t - s > 30]:
                    votes.pop(tid, None)
                    last_seen.pop(tid, None)

            new_events = reasoner.add(n, t, frame, dets)
            if dump:
                for r in dets:
                    dump.write(json.dumps(dict(r, key=reasoner.alias.get(r["id"], r["id"]))) + "\n")
            for e in new_events:
                n_events += 1
                print(f"[{t:8.2f}s] L{e['level']} {e['kind']:<17} (+{e['delay_s']:.1f}s)  {e['message']}", flush=True)
                ev_log.write(json.dumps(e, ensure_ascii=False) + "\n")
                ev_log.flush()
                if hook:
                    hook.send(e)
                if hub:
                    kind_totals[e["kind"]] += 1
                    hub.publish_alert(e)
                on_screen.append(e)
            on_screen = [e for e in on_screen if t - e["detected_at"] <= SHOW_S]

            now = time.monotonic()
            loop_t.append(now)
            fps = (len(loop_t) - 1) / (loop_t[-1] - loop_t[0]) if len(loop_t) > 1 else 0.0
            # frames analysed per second of video: the rules need several looks within half a second
            seen_t.append(t)
            span = seen_t[-1] - seen_t[0]
            if len(seen_t) == seen_t.maxlen and span > 0:
                slow = (len(seen_t) - 1) / span < MIN_ALERT_FPS
                if slow and not slow_told:
                    slow_told = True
                    print(f"[warn] only {(len(seen_t) - 1) / span:.1f} frames per second are analysed; hard braking and "
                          f"crashes need {MIN_ALERT_FPS:.0f}+ and will be missed. Use the GPU (setup_gpu.bat), "
                          f"or a lighter setup: --model yolo11n.pt --imgsz 640", flush=True)
            if render:
                hud = f"{fps:4.1f} FPS  {'延遲' if R.LANG == 'zh' else 'latency'} {1000 * (now - captured):4.0f} ms  {device}"
                pred = predicted_boxes(reasoner, {reasoner.alias.get(d_["id"], d_["id"]) for d_ in dets}, t, W, H)
                shown = dets
                if night:                              # weak night detections: show once confirmed
                    shown = [d_ for d_ in dets
                             if len(reasoner.rows.get(reasoner.alias.get(d_["id"], d_["id"]), ())) >= NIGHT_MIN_SEEN]
                if night:
                    hud += "  夜間" if R.LANG == "zh" else "  night"
                if enhancer.label():
                    hud += f"  {'增強' if R.LANG == 'zh' else 'enh'} {enhancer.label()}"
                if slow:
                    hud += "  幀率過低" if R.LANG == "zh" else "  TOO SLOW"
                view = renderer.draw(frame, shown, pred, on_screen, t, hud)
                if hub:
                    hub.publish_frame(view)
                    if time.monotonic() - last_stats >= 1.0:
                        last_stats = time.monotonic()
                        hub.publish_stats({
                            "t": round(t, 1), "fps": round(fps, 1), "latency_ms": round(1000 * (now - captured)),
                            "night": bool(night), "slow": bool(slow), "min_fps": MIN_ALERT_FPS, "frames": n, "skipped": src.dropped,
                            "objects": dict(Counter(d_["cls"] for d_ in shown)),
                            "alerts_by_kind": dict(kind_totals), "active": [e["kind"] for e in on_screen]})
                if writer:
                    # skipped frames: repeat this one so the recording plays back in real time
                    copies = 1 if args.every_frame or rec_t is None else max(1, round((t - rec_t) * out_fps))
                    for _ in range(copies):
                        writer.write(view)
                    rec_t = t if rec_t is None else rec_t + copies / out_fps
                if args.show:
                    cv2.imshow(WINDOW, view)
                    key = cv2.waitKey(1) & 0xFF
                    # q / Q / Esc, or the window's close button (q alone is easy to miss with a
                    # Chinese input method on, Caps Lock, or another window focused)
                    if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
            lat.append(time.monotonic() - captured)
            n += 1
            if n % 100 == 0:
                print(f"... {n} frames  {fps:.1f} FPS  latency {1000 * np.median(lat[-100:]):.0f} ms  "
                      f"dropped {src.dropped}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        if writer:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
        ev_log.close()
        if dump:
            dump.close()

    wall = time.monotonic() - t_start
    summary = {"source": str(args.source), "device": device, "model": args.model, "imgsz": args.imgsz,
               "frames_processed": n, "frames_skipped": src.dropped, "frames_frozen": n_frozen,
               "wall_s": round(wall, 1),
               "fps": round(n / wall, 2) if wall else 0,
               "latency_ms_median": round(1000 * float(np.median(lat)), 1) if lat else None,
               "latency_ms_p95": round(1000 * float(np.percentile(lat, 95)), 1) if lat else None,
               "night": bool(night), "alerts": n_events, "events_log": str(ev_path)}
    json.dump(summary, open(ev_path.with_suffix(".summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    if hub and not hub.pending():
        zh = R.LANG == "zh"
        hub.close(("分析已結束" if zh else "Analysis finished") if n else ("沒有收到任何畫面" if zh else "No frames received"))
        if args.web_hold:
            print("[web] video finished; replay or pick another on the console, Ctrl+C to quit", flush=True)
            try:
                while not hub.pending():
                    time.sleep(0.3)
            except KeyboardInterrupt:
                pass
    if hook:
        time.sleep(1.0)                                   # let queued webhooks go out
    return hub, hub.take_request() if hub else None


def run():
    hub = source = None
    while True:
        try:
            hub, source = main(hub, source)
        except SystemExit as e:
            if hub is None or source is None:          # first video, or no web console: stop as before
                raise
            # a video picked on the web console cannot be played: say why there, keep serving
            print(f"[web] {e}", flush=True)
            hub.close(str(e).splitlines()[0])
            try:
                while not hub.pending():
                    time.sleep(0.3)
            except KeyboardInterrupt:
                break
            source = hub.take_request()
        if source is None:
            break
        print(f"[web] now playing: {source}", flush=True)


if __name__ == "__main__":
    run()
