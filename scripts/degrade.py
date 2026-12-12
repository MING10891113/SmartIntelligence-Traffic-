"""
Synthetic bad-weather and bad-camera versions of a clean frame or video, for testing
src/enhance.py and the detector (report section 4.3).

    rain   thin slanted bright streaks and a light haze
    night  2.2 gamma darkening to about a quarter of the brightness, plus sensor noise
    glare  night, plus 2-4 headlight blobs with a soft halo
    jpeg   JPEG quality 8 (heavy 8x8 blocks, like a low-bitrate stream)
    blur   Gaussian blur sigma 2.5 (out-of-focus or dirty lens)
    noise0002, noise0005, noise0010
           Gaussian sensor noise with variance 0.002 / 0.005 / 0.010 on a 0-1 scale
           (MATLAB imnoise(I, 'gaussian', 0, v)): sigma 11 / 18 / 26 grey levels

Frames:  from degrade import degrade; bad = degrade(frame, "rain", seed=idx)
Videos:  python scripts/degrade.py in.mp4 out.mp4 --kind rain [--max-s 30]
"""
import argparse

import cv2
import numpy as np

NOISE_VAR = {"noise0002": 0.002, "noise0005": 0.005, "noise0010": 0.010}
KINDS = ("rain", "night", "glare", "jpeg", "blur") + tuple(NOISE_VAR)


def _night(img, rng):
    x = (img.astype(np.float32) / 255.0) ** 2.2 * 0.6
    x = x * 255.0 + rng.normal(0, 6, img.shape).astype(np.float32)
    return np.clip(x, 0, 255).astype(np.uint8)


def degrade(img, kind, seed=0):
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    if kind == "rain":
        layer = np.zeros((h, w), np.uint8)
        n = int(w * h / 900)
        x0 = rng.integers(0, w, n)
        y0 = rng.integers(0, h, n)
        length = rng.integers(h // 40, h // 15, n)
        ang = np.deg2rad(rng.normal(75, 4, n))
        for x, y, L, a in zip(x0, y0, length, ang):
            cv2.line(layer, (int(x), int(y)), (int(x + L * np.cos(a)), int(y + L * np.sin(a))),
                     int(rng.integers(120, 220)), 1, cv2.LINE_AA)
        out = cv2.addWeighted(img, 0.85, np.full_like(img, 170), 0.15, 0)      # haze
        return cv2.add(out, cv2.merge([layer] * 3))
    if kind == "night":
        return _night(img, rng)
    if kind == "glare":
        out = _night(img, rng).astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for _ in range(int(rng.integers(2, 5))):
            cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.35, 0.9) * h
            r = rng.uniform(0.04, 0.09) * w
            d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
            out += (255.0 * np.exp(-d2) + 90.0 * np.exp(-d2 / 9.0))[:, :, None]   # core + halo
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 8])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), 2.5)
    if kind in NOISE_VAR:
        sigma = 255.0 * NOISE_VAR[kind] ** 0.5
        return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32),
                       0, 255).astype(np.uint8)
    raise ValueError(f"unknown kind {kind} (use {', '.join(KINDS)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--kind", choices=KINDS, required=True)
    ap.add_argument("--max-s", type=float, default=None, help="stop after this many seconds")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(a.dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok or (a.max_s and i >= a.max_s * fps):
            break
        out.write(degrade(f, a.kind, seed=i))
        i += 1
    out.release()
    print(f"{i} frames -> {a.dst}")


if __name__ == "__main__":
    main()
