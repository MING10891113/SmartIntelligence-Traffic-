"""Small web server for the real-time mode (src/realtime.py --web).

    /            control-room console (web/console.html)
    /driver      driver alert screen   (web/driver.html), phone-friendly, speaks alerts
    /stream.mjpg the annotated video as MJPEG
    /events      Server-Sent Events: "alert" for every new alert, "stats" about once a second
    /api/state   JSON snapshot: source info, latest stats, recent alerts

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
        self.httpd = ThreadingHTTPServer((host, port), _make_handler(self))
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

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
                if path == "/stream.mjpg":
                    return self._mjpeg()
                if path == "/events":
                    return self._sse()
                self._send(404, b"not found", "text/plain")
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
