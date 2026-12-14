"""
Intelligent Traffic Video Analytics - Module 1 prototype
Vehicle / pedestrian / cyclist detection + multi-object tracking,
plus a first, minimal taste of the "Reason" layer: a simple
stationary-object (stopped-vehicle) heuristic over tracked trajectories.

Model: YOLO (COCO-pretrained) for detection
Tracker: ByteTrack (via ultralytics' built-in .track())
Annotation: supervision

Usage (from the repo root):
    python src/detect_track.py --source data/intersection.mp4 --stride 2 --imgsz 1280 --conf 0.12 --tracker configs/botsort_lowconf.yaml
"""
import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from enhance import Enhancer   # same folder (src/)
from videocheck import require_readable

# COCO class ids relevant to the proposal's "Detect" stage.
VEHICLE_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CYCLIST_IDS = {1: "bicycle"}
PEDESTRIAN_IDS = {0: "person"}
ANIMAL_IDS = {15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow"}   # COCO animals seen on Taiwan roads
ALL_IDS = {**VEHICLE_IDS, **CYCLIST_IDS, **PEDESTRIAN_IDS, **ANIMAL_IDS}

STOP_HISTORY_LEN = 15       # frames of center-point history kept per track
STOP_DISPLACEMENT_PX = 6.0  # a vehicle moving less than this (in px, summed
                             # frame-to-frame over the window) is "stationary"


def class_label(cid: int) -> str:
    return ALL_IDS.get(cid, str(cid))


def tiled_detector(model_path, imgsz, conf, classes, top_frac, cols, zoom, iou=0.5):
    """Extra detections for far-away (small) road users on a fixed camera.

    The top part of the frame is cut into `cols` overlapping tiles, each enlarged
    `zoom` times and run through the detector again; the boxes are merged with the
    full-frame ones (class-aware NMS) BEFORE tracking, so the tracker sees one list.
    Far riders that the full frame finds at 0.1-0.3 confidence come out higher this
    way (Data_2 140-142 s: the fallen rider 0.47 vs not found). Used through
    Ultralytics' on_predict_postprocess_end callback, registered before the tracker's."""
    import torch
    import torchvision
    from ultralytics.engine.results import Boxes

    tiler = YOLO(model_path)

    def add_tiles(predictor):
        for result in predictor.results:
            img = result.orig_img
            H, W = img.shape[:2]
            y1 = int(H * top_frac)
            tw, pad = W // cols, int(0.05 * W)
            extra = []
            for k in range(cols):
                x0, x1 = max(0, k * tw - pad), min(W, (k + 1) * tw + pad)
                crop = cv2.resize(img[0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
                r = tiler.predict(crop, imgsz=imgsz, conf=conf, classes=classes, verbose=False)[0]
                if len(r.boxes):
                    d = r.boxes.data.clone().cpu()
                    d[:, [0, 2]] = d[:, [0, 2]] / zoom + x0
                    d[:, [1, 3]] = d[:, [1, 3]] / zoom
                    # a box cut by the tile's inner edge is a fragment; the neighbouring tile or the
                    # full frame has the whole object
                    inner = ((d[:, 0] <= x0 + 2) & (x0 > 0)) | ((d[:, 2] >= x1 - 2) & (x1 < W)) | (d[:, 3] >= y1 - 2)
                    extra.append(d[~inner])
            if not extra:
                continue
            full = result.boxes.data.cpu() if len(result.boxes) else torch.zeros((0, 6))
            alld = torch.cat([full] + extra)
            if len(alld) == 0:
                continue
            keep = torchvision.ops.batched_nms(alld[:, :4], alld[:, 4], alld[:, 5].long(), iou)
            result.boxes = Boxes(alld[keep], result.orig_shape)

    return add_tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tracker", default=str(Path(__file__).resolve().parent.parent / "configs" / "botsort_tuned.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame (output fps = fps/N)")
    ap.add_argument("--max-box-frac", type=float, default=0.30,
                    help="drop boxes covering more than this fraction of the frame (dashcam hood / A-pillar)")
    ap.add_argument("--moving-camera", action="store_true",
                    help="dashcam footage: pixel motion != world motion, so skip the stopped-vehicle heuristic")
    ap.add_argument("--tile-top", type=float, default=0.0,
                    help="EXPERIMENTAL, fixed camera: also detect on enlarged tiles of the top part of the "
                         "frame (e.g. 0.5 = top half) for far-away riders; 0 = off. About 3-4x slower on CPU. "
                         "On Data_2 it kept far riders tracked longer (140 s: 0.2 s -> 3.2 s) but did not "
                         "yet turn the missed crashes into alerts")
    ap.add_argument("--enhance", default="off",
                    help="clean up frames before YOLO: off (default), auto, or a list of "
                         "rain,jpeg,night,glare,blur (see src/enhance.py)")
    ap.add_argument("--tile-cols", type=int, default=3)
    ap.add_argument("--tile-zoom", type=float, default=2.0)
    args = ap.parse_args()

    src = Path(args.source)
    require_readable(src)
    out_path = Path(args.out) if args.out else src.with_name(src.stem + "_annotated.mp4")
    summary_path = out_path.with_suffix(".summary.json")
    tracks_path = out_path.with_suffix(".tracks.jsonl")   # per-frame track dump for the reasoning layer

    model = YOLO(args.model)

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    fps = fps / args.stride
    total_frames //= args.stride
    scale = max(1.0, height / 432.0)           # keep labels legible on 720p/1080p

    tracks_f = open(tracks_path, "w")
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    box_annotator = sv.BoxAnnotator(thickness=int(2 * scale))
    label_annotator = sv.LabelAnnotator(text_scale=0.45 * scale, text_thickness=max(1, int(scale)))
    trace_annotator = sv.TraceAnnotator(trace_length=20, thickness=int(2 * scale))

    first_last_seen = {}                      # track_id -> [first_s, last_s]
    class_votes = defaultdict(Counter)        # track_id -> confidence-weighted class votes
    position_history = defaultdict(lambda: deque(maxlen=STOP_HISTORY_LEN))
    stopped_alert_ids = set()                 # vehicle track_ids currently flagged stationary
    frame_idx = 0
    max_concurrent = defaultdict(int)

    if args.tile_top > 0:      # must be registered before .track() adds the tracker's callback
        model.add_callback("on_predict_postprocess_end",
                           tiled_detector(args.model, args.imgsz, args.conf, list(ALL_IDS.keys()),
                                          args.tile_top, args.tile_cols, args.tile_zoom))

    enhancer = Enhancer(args.enhance)

    def enhanced_stream():
        """Same as model.track(source=...), but each frame is cleaned up first."""
        cap = cv2.VideoCapture(str(src))
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % args.stride == 0:
                yield model.track(enhancer(img), classes=list(ALL_IDS.keys()), tracker=args.tracker,
                                  conf=args.conf, imgsz=args.imgsz, persist=True, verbose=False)[0]
            i += 1
        cap.release()

    stream = enhanced_stream() if enhancer.on else model.track(
        source=str(src),
        classes=list(ALL_IDS.keys()),
        tracker=args.tracker,
        conf=args.conf,
        imgsz=args.imgsz,
        vid_stride=args.stride,
        persist=True,
        stream=True,
        verbose=False,
    )

    for result in stream:
        if args.max_frames and frame_idx >= args.max_frames:
            break
        frame = result.orig_img.copy()
        detections = sv.Detections.from_ultralytics(result)
        if len(detections) > 0 and args.max_box_frac:
            detections = detections[detections.area < args.max_box_frac * width * height]

        current_counts = defaultdict(int)
        labels = []

        if detections.tracker_id is not None:
            for i in range(len(detections)):
                cid = int(detections.class_id[i])
                tid = int(detections.tracker_id[i])
                # Edge-of-frame crops get misclassified (a car's rear edge looks like
                # a "person"), so each track takes the confidence-weighted majority
                # of its class votes rather than the per-frame class.
                class_votes[tid][cid] += float(detections.confidence[i])
                cid = class_votes[tid].most_common(1)[0][0]
                detections.class_id[i] = cid      # keep box colour consistent with the voted class
                cname = class_label(cid)
                current_counts[cname] += 1
                t_s = round(frame_idx / fps, 2)
                if tid not in first_last_seen:
                    first_last_seen[tid] = [t_s, t_s]
                first_last_seen[tid][1] = t_s

                x1, y1, x2, y2 = detections.xyxy[i]
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                hist = position_history[tid]
                hist.append((cx, cy))

                is_stopped = False
                if not args.moving_camera and cid in VEHICLE_IDS and len(hist) == STOP_HISTORY_LEN:
                    disp = sum(
                        np.hypot(hist[k + 1][0] - hist[k][0], hist[k + 1][1] - hist[k][1])
                        for k in range(len(hist) - 1)
                    )
                    if disp < STOP_DISPLACEMENT_PX * scale:
                        is_stopped = True
                        stopped_alert_ids.add(tid)

                tracks_f.write(json.dumps({"f": frame_idx, "t": round(frame_idx / fps, 3), "id": tid,
                                           "cls": cname, "conf": round(float(detections.confidence[i]), 3),
                                           "xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)]}) + "\n")
                tag = " [STOPPED]" if is_stopped else ""
                labels.append(f"{cname} #{tid}{tag}")

            for cname, c in current_counts.items():
                max_concurrent[cname] = max(max_concurrent[cname], c)

        if len(detections) > 0 and detections.tracker_id is not None:
            annotated = trace_annotator.annotate(scene=frame, detections=detections)
            annotated = box_annotator.annotate(scene=annotated, detections=detections)
            annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
        else:
            annotated = frame

        # Live HUD: current frame counts + any stationary-vehicle alert,
        # a minimal stand-in for the proposal's "Reason -> Alert" stages.
        hud_y = int(28 * scale)
        hud_text = " | ".join(f"{k}: {v}" for k, v in sorted(current_counts.items())) or "no detections"
        cv2.putText(annotated, hud_text, (12, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (255, 255, 255), max(2, int(2 * scale)))
        current_tids = set(int(t) for t in detections.tracker_id) if detections.tracker_id is not None else set()
        if stopped_alert_ids & current_tids:
            cv2.putText(
                annotated, "ALERT: stationary vehicle detected", (12, hud_y + int(26 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (0, 140, 255), max(2, int(2 * scale)),
            )

        writer.write(annotated)
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"...processed {frame_idx}/{total_frames} frames")

    writer.release()
    tracks_f.close()

    summary = {
        "source": str(src),
        "output_video": str(out_path),
        "frames_processed": frame_idx,
        "fps": fps,
        "resolution": [width, height],
        "unique_objects_by_class": dict(Counter(class_label(v.most_common(1)[0][0]) for v in class_votes.values())),
        "max_concurrent_by_class": dict(max_concurrent),
        "stationary_vehicle_tracks_flagged": sorted(stopped_alert_ids),
        "model": args.model,
        "enhance": args.enhance,
        "tracks": {str(k): {"class": class_label(class_votes[k].most_common(1)[0][0]), "first_seen_s": v[0], "last_seen_s": v[1]} for k, v in sorted(first_last_seen.items())},
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nAnnotated video: {out_path}")
    print(f"Summary JSON:    {summary_path}")


if __name__ == "__main__":
    main()
