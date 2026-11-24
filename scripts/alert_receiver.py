"""Minimal alert receiver for src/realtime.py --webhook.

Prints every alert and appends it to a log. This is the place to forward alerts to
drivers or a control centre (LINE Messaging API, MQTT, a roadside sign, a phone app).

Usage:
    python scripts/alert_receiver.py --port 8000
    python src/realtime.py rtsp://... --webhook http://127.0.0.1:8000/alert

Each POST body is one alert as JSON, for example:
    {"kind": "EMERGENCY_VEHICLE", "level": 2, "t": 66.9, "ids": [815],
     "from": "東北方", "to": "西南方", "pos": [419, 406], "delay_s": 0.0,
     "message": "緊急車輛（警示燈閃爍） #815 從東北方駛來、往西南方行駛，請讓出道路！"}
level 2 = 危險 (danger), level 1 = 注意 (caution).
"""
import argparse
import json
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log", default="alerts_received.jsonl")
    args = ap.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                e = json.loads(body)
            except json.JSONDecodeError:
                self.send_response(400)
                self.end_headers()
                return
            tag = "危險" if e.get("level") == 2 else "注意"
            print(f"{datetime.now():%H:%M:%S}  [{tag}] {e.get('kind')}: {e.get('message')}", flush=True)
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(e, received_at=datetime.now().isoformat()), ensure_ascii=False) + "\n")
            # TODO: forward to drivers / control centre here
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    print(f"listening on http://0.0.0.0:{args.port}/alert", flush=True)
    HTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
