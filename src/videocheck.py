"""
Stop early, with a clear message, when OpenCV cannot decode a video file.

Without this a video in a codec OpenCV lacks (AV1 is the usual one from YouTube) opens fine,
reads 0 frames and the run ends with "0 alerts", which looks like "nothing happened"
(TestSet amb06, 2026-12-01).
"""
import shutil
import subprocess
from pathlib import Path

import cv2


def codec_of(path):
    """Video codec name from ffprobe, or from OpenCV's FOURCC; '' if neither knows."""
    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "stream=codec_name", "-of", "csv=p=0", str(path)],
                                 capture_output=True, text=True, timeout=20)
            if out.stdout.strip():
                return out.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass
    cap = cv2.VideoCapture(str(path))
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    four = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ")
    return four if four.isprintable() else ""


def require_readable(path):
    """Raise SystemExit unless the first frame of a local video file can be decoded."""
    p = Path(str(path))
    if not p.exists():
        raise SystemExit(f"video not found: {p}")
    cap = cv2.VideoCapture(str(p))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if ok:
        return
    codec = codec_of(p) or "unknown"
    fixed = p.with_name(p.stem + "_h264.mp4")
    raise SystemExit(
        f"cannot decode {p.name} (video codec: {codec}). OpenCV here cannot read this codec; "
        f"AV1 from YouTube is the usual cause.\n"
        f"Convert it to H.264 and run again:\n"
        f'  ffmpeg -i "{p}" -c:v libx264 -crf 18 -an "{fixed}"\n'
        f"When downloading with yt-dlp, ask for H.264: -f \"bv*[vcodec^=avc1]+ba/b[vcodec^=avc1]/b\"")
