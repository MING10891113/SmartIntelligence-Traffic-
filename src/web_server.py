"""Small web server for the real-time mode (src/realtime.py --web).

    /            control-room console (web/console.html)
    /driver      driver alert screen   (web/driver.html), phone-friendly, speaks alerts
    /stream.mjpg the annotated video as MJPEG
    /events      Server-Sent Events: "alert" for every new alert, "stats" about once a second
    /api/state   JSON snapshot: source info, latest stats, recent alerts
    /api/videos  videos found in data/, for the picker on the console
    /api/play    POST {"video": <name from /api/videos>} to analyse it, {} to replay the current
                 file. Only accepted from this computer.

Standard library only. Binds to 127.0.0.1 unless --web-lan is given (then phones on the same
Wi-Fi can open the driver screen).
"""
import json
import queue
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
PAGES = {"/": "console.html", "/console": "console.html", "/driver": "driver.html"}
MAX_STREAM_W = 1280
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}


def list_videos():
    """Video files under data/, as paths relative to it."""
    return sorted(p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.rglob("*")
                  if p.suffix.lower() in VIDEO_EXT and p.is_file())


def _dumps(obj):
    return json.dumps(obj, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))           # no packet is sent; picks the outgoing interface
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


class WebHub:
    def __init__(self, host, port, meta):
        self.meta = meta
        self.cond = threading.Condition()
        self.jpeg, self.frame_id = None, 0
        self.subs, self.sub_lock = set(), threading.Lock()
        self.alerts = deque(maxlen=100)
        self.stats = {}
        self.closed = False
        self.request = None                           # source the console asked to play next
        self.request_lock = threading.Lock()
        self.httpd = ThreadingHTTPServer((host, port), _make_handler(self))
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    # ---- control (console -> analysis loop) ----
    def ask_to_play(self, source):
        with self.request_lock:
            self.request = source

    def pending(self):
        return self.request is not None

    def take_request(self):
        with self.request_lock:
            source, self.request = self.request, None
        return source

    def reset(self, meta):
        """A new run on the same server: forget the old events and tell open pages."""
        self.meta = meta
        self.alerts.clear()
        self.stats = {}
        self._broadcast("hello", self.state())

    # ---- publishing (called from the analysis loop) ----
    def publish_frame(self, bgr):
        h, w = bgr.shape[:2]
        if w > MAX_STREAM_W:
            bgr = cv2.resize(bgr, (MAX_STREAM_W, int(h * MAX_STREAM_W / w)))
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            with self.cond:
                self.jpeg, self.frame_id = buf.tobytes(), self.frame_id + 1
                self.cond.notify_all()

    def publish_alert(self, event):
        e = dict(event, wall_time=time.time())
        self.alerts.append(e)
        self._broadcast("alert", e)

    def publish_stats(self, stats):
        self.stats = stats
        self._broadcast("stats", stats)

    def close(self, note="Analysis finished"):
        self.meta["ended"] = note
        self._broadcast("end", {"message": note})

    def _broadcast(self, name, data):
        msg = f"event: {name}\ndata: {_dumps(data)}\n\n".encode("utf-8")
        with self.sub_lock:
            for q in list(self.subs):
                try:
                    q.put_nowait(msg)
                except queue.Full:                    # a stalled client misses messages, never blocks us
                    pass

    def state(self):
        return {"meta": self.meta, "stats": self.stats, "alerts": list(self.alerts)}


def _make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path in PAGES:
                    f = WEB_DIR / PAGES[path]
                    if not f.exists():
                        return self._send(404, f"missing {f}".encode(), "text/plain; charset=utf-8")
                    return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
                if path == "/api/state":
                    return self._send(200, _dumps(hub.state()).encode("utf-8"), "application/json; charset=utf-8")
                if path == "/api/videos":
                    return self._json(200, self._videos())
                if path == "/stream.mjpg":
                    return self._mjpeg()
                if path == "/events":
                    return self._sse()
                self._send(404, b"not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _json(self, code, data):
            self._send(code, _dumps(data).encode("utf-8"), "application/json; charset=utf-8")

        def _local(self):
            """True for a browser on this computer (not a phone on the Wi-Fi, not a foreign host name)."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            return self.client_address[0] in ("127.0.0.1", "::1") and host in LOCAL_HOSTS

        def _videos(self):
            source = Path(str(hub.meta.get("source", "")))
            try:
                current = source.resolve().relative_to(DATA_DIR).as_posix()
            except (ValueError, OSError):
                current = None
            return {"videos": list_videos(), "current": current, "replay": source.is_file(),
                    "control": self._local()}

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= 4096:
                    self.close_connection = True
                    return self._json(413, {"error": "request too large"})
                body = self.rfile.read(length)
                if self.path != "/api/play":
                    return self._json(404, {"error": "not found"})
                # JSON only: another web site cannot send it to us without a CORS preflight
                if not self._local() or not self.headers.get("Content-Type", "").startswith("application/json"):
                    return self._json(403, {"error": "videos can only be changed from this computer"})
                try:
                    name = json.loads(body or b"{}").get("video")
                except (ValueError, AttributeError):
                    return self._json(400, {"error": "bad request"})
                if name is None:                           # replay
                    source = str(hub.meta.get("source", ""))
                    if not Path(source).is_file():
                        return self._json(400, {"error": "only video files can be replayed"})
                elif name in list_videos():
                    source = str(DATA_DIR / name)
                else:
                    return self._json(404, {"error": "unknown video"})
                hub.ask_to_play(source)
                self._json(200, {"ok": True})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = -1
            while True:
                with hub.cond:
                    hub.cond.wait_for(lambda: hub.frame_id != last or hub.closed, timeout=5)
                    jpeg, last = hub.jpeg, hub.frame_id
                if jpeg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            q = queue.Queue(maxsize=200)
            with hub.sub_lock:
                hub.subs.add(q)
            try:
                self.wfile.write(f"event: hello\ndata: {_dumps(hub.state())}\n\n".encode("utf-8"))
                self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=15)
                    except queue.Empty:
                        msg = b": keep-alive\n\n"
                    self.wfile.write(msg)
                    self.wfile.flush()
            finally:
                with hub.sub_lock:
                    hub.subs.discard(q)

    return Handler
