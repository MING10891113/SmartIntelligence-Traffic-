"""
Image clean-up before YOLO: rain, night, headlight glare, compression artefacts, sensor noise, blur.

Each step is cheap (OpenCV only, a few ms at 720p) so it can run in real time:

    rain   bright thin streaks that a 5x5 median removes are replaced by the median
    jpeg   8x8 block edges are smoothed with an edge-keeping bilateral filter at half size
    noise  grainy sensor noise: two bilateral passes whose strength follows the measured noise
    night  sensor noise is smoothed, then dark frames are brightened with a gamma chosen from
           the mean brightness, on the lightness channel only so colours do not shift
    glare  the brightest tones (headlights, reflections) are compressed so the car body
           around them keeps its contrast
    blur   unsharp mask

Steps run in that order. "auto" measures the frame about once a second and turns on only
the steps it needs; a clean daytime frame passes through unchanged.

Use from the command line of detect_track.py / realtime.py / run_pipeline.py:
    --enhance off            (default) frames go to YOLO as they are
    --enhance auto           measure and choose
    --enhance night,glare    fixed list
Only the YOLO input changes: flashing-light and debris checks still look at the original frame.
"""
import cv2
import numpy as np

STEPS = ("rain", "jpeg", "noise", "night", "glare", "blur")

# auto thresholds, measured on clean and degraded frames (scripts/eval_enhance.py)
DARK_MEDIAN = 60        # median brightness (0-255) below this counts as night
GLARE_FRAC = 0.002      # share of pixels at 250+ in a frame whose darkest quarter is below ...
GLARE_LOW = 40          # ... this and whose median is below ...
GLARE_MEDIAN = 90       # ... this (bright sky or a white car in daylight is not glare)
BLUR_VAR = 80.0         # variance of the Laplacian at 640 px wide below this counts as blurred
BLOCK_RATIO = 1.25      # gradient on 8x8 block borders / elsewhere above this counts as compressed
NOISE_SIGMA = 5.0       # estimated noise (grey levels) above this counts as noisy; clean video is 0-3
RAIN_FRAC = 0.02        # share of pixels on thin, bright, near-vertical streaks


def parse(spec):
    """'off' -> None, 'auto' -> 'auto', 'night,glare' -> ('night', 'glare')."""
    spec = (spec or "off").strip().lower()
    if spec in ("off", "none", ""):
        return None
    if spec == "auto":
        return "auto"
    steps = tuple(s.strip() for s in spec.split(",") if s.strip())
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise SystemExit(f"--enhance: unknown step {', '.join(bad)} (use off, auto or a list of {', '.join(STEPS)})")
    return tuple(s for s in STEPS if s in steps)


def _small_gray(img, width=640):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _streaks(gray, level=18):
    """Thin bright lines: brighter than the 5x5 median and gone after a 3x3 opening."""
    med = cv2.medianBlur(gray, 5)
    bright = cv2.subtract(gray, med)
    mask = (bright > level).astype(np.uint8)
    thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.subtract(mask, thick), med


def _inside_bars(gray, level=12):
    """Row and column slices inside letterbox bars, so black borders do not read as night."""
    rows = np.flatnonzero(gray.mean(axis=1) > level)
    cols = np.flatnonzero(gray.mean(axis=0) > level)
    if len(rows) < gray.shape[0] // 4 or len(cols) < gray.shape[1] // 4:
        return slice(None), slice(None)              # a genuinely dark frame: keep all of it
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def noise_sigma(gray):
    """Immerkaer's fast estimate of Gaussian noise (grey levels). It reads about 2/3 of the true
    sigma on our footage because of clipping and texture; NOISE_SIGMA is set on this scale."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(gray.astype(np.float32), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6)


def measure(img):
    """Numbers auto mode decides on. Also useful in reports."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rs, cs = _inside_bars(gray)
    full = gray[rs]                                  # keep all columns: blocks sit on the frame's 8-px grid
    g = _small_gray(gray[rs, cs])
    mean = float(g.mean())
    sat = float((g >= 250).mean())
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    # blockiness on the full-size picture: JPEG/H.264 blocks sit on an 8-pixel grid
    dx = np.abs(np.diff(full.astype(np.int16), axis=1))
    col = dx.mean(axis=0)
    on = col[7::8].mean() if col[7::8].size else 0.0
    off = np.delete(col, np.s_[7::8]).mean() if col.size > 8 else 1.0
    block = float(on / max(off, 1e-3))
    streak, _ = _streaks(g)
    rain = float(cv2.morphologyEx(streak, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8)).mean())   # falling, not texture
    noise = noise_sigma(gray[rs, cs])
    return {"mean": round(mean, 1), "noise": round(noise, 2), "median": float(np.median(g)), "low": float(np.percentile(g, 25)), "saturated": round(sat, 4), "sharpness": round(lap, 1),
            "blockiness": round(block, 3), "streaks": round(rain, 4)}


def choose(m):
    """Steps auto mode turns on for these measurements."""
    out = []
    if m["streaks"] > RAIN_FRAC:
        out.append("rain")
    if m["blockiness"] > BLOCK_RATIO:
        out.append("jpeg")
    if m["noise"] > NOISE_SIGMA:
        out.append("noise")
    if m["median"] < DARK_MEDIAN:
        out.append("night")
    if m["saturated"] > GLARE_FRAC and m["low"] < GLARE_LOW and m["median"] < GLARE_MEDIAN:
        out.append("glare")
    if m["sharpness"] < BLUR_VAR and "night" not in out:   # dark frames always look soft
        out.append("blur")
    return tuple(s for s in STEPS if s in out)


def derain(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask, _ = _streaks(gray)
    if not mask.any():
        return img
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    fill = cv2.medianBlur(img, 5)
    out = img.copy()
    out[mask.astype(bool)] = fill[mask.astype(bool)]
    return out


def deblock(img):
    """Half size keeps it cheap and makes the filter reach across a whole 8x8 block."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small, 5, 60, 5)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def denoise(img):
    return cv2.bilateralFilter(img, 5, 30, 5)


def denoise_strong(img, est=None):
    """Two 5x5 bilateral passes; colour range 2x the true noise (about 3x the estimate).
    Tried at 0.002/0.005/0.010 noise: beat one pass, a Gaussian, a 3x3 median and
    half-size non-local means (which also took 200 ms)."""
    if est is None:
        est = noise_sigma(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    c = float(np.clip(3.0 * est, 10, 90))
    return cv2.bilateralFilter(cv2.bilateralFilter(img, 5, c, 5), 5, c, 5)


def _tone_lut(mean, night, glare):
    x = np.arange(256, dtype=np.float32) / 255.0
    if night:
        # gamma that moves the mean brightness towards 0.45, at most 2.5x brighter
        m = max(mean / 255.0, 0.02)
        gamma = float(np.clip(np.log(0.45) / np.log(m), 0.35, 1.0))
        x = x ** gamma
    if glare:
        knee = 0.75
        hi = x > knee
        x[hi] = knee + (x[hi] - knee) * 0.35          # squeeze the top quarter into ~9%
        x = x / x.max()
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def tone(img, night, glare):
    # CLAHE was tried here and lowered recall (it also raises noise): plain gamma it is
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.LUT(lab[:, :, 0], _tone_lut(float(_small_gray(img).mean()), night, glare))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sharpen(img, amount=1.5, sigma=2.0):
    soft = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, soft, -amount, 0)


def apply(img, steps):
    if not steps:
        return img
    out = img
    if "rain" in steps:
        out = derain(out)
    if "jpeg" in steps:
        out = deblock(out)
    if "noise" in steps:
        out = denoise_strong(out)
    elif "night" in steps and "jpeg" not in steps:   # brightening also brightens sensor noise
        out = denoise(out)
    if "night" in steps or "glare" in steps:
        out = tone(out, "night" in steps, "glare" in steps)
    if "blur" in steps:
        out = sharpen(out)
    return out


class Enhancer:
    """Per-stream state for auto mode: re-measure every `every` frames, keep the choice in between."""

    def __init__(self, spec, every=15):
        self.mode = parse(spec) if isinstance(spec, str) or spec is None else spec
        self.every = every
        self.n = 0
        self.steps = () if self.mode == "auto" else (self.mode or ())
        self.last = None
        self.extra = ()            # steps a caller adds on top of auto, e.g. realtime night mode adds "night"

    @property
    def on(self):
        return self.mode is not None

    def __call__(self, img):
        if self.mode is None:
            return img
        if self.mode == "auto" and self.n % self.every == 0:
            self.last = measure(img)
            self.steps = choose(self.last)
        self.n += 1
        return apply(img, self.active())

    def active(self):
        if self.mode != "auto" or not self.extra:
            return self.steps
        return tuple(s for s in STEPS if s in self.steps or s in self.extra)

    def label(self):
        if self.mode is None:
            return ""
        steps = self.active()
        return "+".join(steps) if steps else ("auto: none" if self.mode == "auto" else "")
