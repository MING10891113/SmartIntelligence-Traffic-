# Intelligent Traffic Video Analytics

[![中文](https://img.shields.io/badge/語言-中文-d6336c?style=for-the-badge)](README.md) [![English](https://img.shields.io/badge/Language-English-1f6feb?style=for-the-badge)](README.en.md)

> English translation of [README.md](README.md). If the two differ, the Chinese README is the current one.

Detects vehicles, pedestrians and animals in intersection video, uses rule-based scene reasoning to recognise accidents, fallen objects, approaching emergency vehicles and similar situations, and overlays alerts on the video (English by default, Chinese with `--lang zh`).

## System design

Two-stage pipeline: the slower AI detection runs once and saves every frame's tracks; all later decisions only read that record, so re-running after a rule change takes just a few minutes.

```mermaid
flowchart LR
    V[Video<br/>intersection CCTV / dashcam] --> D["① Detection & tracking<br/>src/detect_track.py<br/>YOLO11 + BoT-SORT"]
    D --> T[(tracks.jsonl<br/>per-frame tracks)]
    T --> R["② Reasoning<br/>src/reason.py<br/>track cleanup + event rules"]
    V --> R
    R --> A[Alert video<br/>alert text + direction]
    R --> E[(events.json)]
    E --> G["③ Scoring<br/>eval/eval_gt.py"]
    H[Manual labels] --> G
```

| File | Description |
|---|---|
| `scripts/run_pipeline.py` | Runs ① + ② in one step, with parameters chosen by camera type |
| `src/realtime.py` | Real-time mode: camera / RTSP stream input, frame-by-frame detection + live rules, alerts pushed as they happen |
| `scripts/alert_receiver.py` | Example server that receives real-time alerts (webhook); the place to forward them to drivers or a control centre |
| `src/detect_track.py` | YOLO11 + BoT-SORT detection and tracking (vehicles, scooters, pedestrians, cats, dogs, horses, sheep, cows); outputs per-frame position, class and confidence |
| `src/reason.py` | Track cleanup, scene understanding, event rules and alert overlay (English / Chinese) |
| `configs/botsort_tuned.yaml` | General setting: lost targets are kept for 5 s |
| `configs/botsort_lowconf.yaml` | Small-object setting: tracking starts at confidence 0.20 (distant scooters / scooters in shadow) |
| `models/emergency_cls.pt` | Our own "emergency vehicle vs. normal vehicle" classifier (11 MB) |
| `scripts/train_emergency_cls.py` | Retrains the classifier above |
| `eval/eval_gt.py`, `eval/v3_gt.json` | Recall and false alarms against manual labels |
| `eval/results/` | Event output of each test (events.json) and test ground truth |
| `docs/presentation/` | Proposal slides PDF and speaker notes for slides 4–6 |
| `docs/images/` | Result screenshots |

### Event types

| Event | Camera | How it is decided |
|---|---|---|
| HARD_DECEL hard braking | Fixed | Speed drops below 30% of its peak within 0.6 s and stays there for 1.5 s |
| ACCIDENT accident | Fixed | Touches another vehicle while braking hard, or is briefly hidden while braking hard (impact, dust) |
| MOTO_CRASH scooter crash | Fixed | Rider stops abruptly, or the box shape changes suddenly (falling over) while slowing down and not occluded |
| FOREIGN_OBJECT fallen object | Fixed | Fast / slow dual background finds a new object that stays; once it lands and stops it stays boxed for at least 3 s |
| ANIMAL_ON_ROAD animal on road | Both | Cat, dog, horse, sheep or cow detected; raised to "danger" when a vehicle nearby is approaching |
| EMERGENCY_VEHICLE emergency vehicle | Both | Red / blue roof lights flashing (at least 4 clear on→off changes within 2 s); the classifier labels "ambulance / emergency vehicle"; can report direction (e.g. "coming from the northeast") |
| COLLISION_RISK collision risk | Dashcam | Time to collision (TTC) estimated from how fast the box grows, below 1.2 s |
| LOSS_OF_CONTROL loss of control | Dashcam | The aspect ratio of the car ahead jumps within 0.6 s (the body suddenly turns sideways) |

## Usage

```bash
pip install -r requirements.txt

# One step (output goes to outputs/<video name>/)
python scripts/run_pipeline.py data/intersection.mp4                  # fixed intersection camera
python scripts/run_pipeline.py data/dashcam.mp4 --camera dashcam      # dashcam
python scripts/run_pipeline.py data/intersection.mp4 --skip-detect    # rules changed only: reuse the last tracks
python scripts/run_pipeline.py data/intersection.mp4 --max-frames 300 # quick test on the first 300 frames
```

Step by step:

```bash
# ① Detection & tracking (fixed intersection camera, small-object setting)
python src/detect_track.py --source data/intersection.mp4 --stride 2 --imgsz 1280 --conf 0.12 \
       --tracker configs/botsort_lowconf.yaml --out outputs/intersection_annotated.mp4

# ② Reasoning and alerts
python src/reason.py --video data/intersection.mp4 --tracks outputs/intersection_annotated.tracks.jsonl \
       --stride 2 --north-deg 0

# Dashcam video: add --moving-camera to both steps
# ③ Score against manual labels
python eval/eval_gt.py --gt eval/v3_gt.json --events outputs/xxx_alerts.events.json
```

`reason.py` options:
- `--north-deg`: angle of "north" in the image (0 = straight up, clockwise). When set, emergency-vehicle directions use north/south/east/west; otherwise descriptions like "upper left of the frame".
- `--ev-appearance-alerts`: raise emergency-vehicle alerts from appearance alone (no flashing lights). Off by default; see the limitations below.
- `--no-foreign`: skip fallen-object detection (faster).

> Videos are not kept in Git; they are stored in the cloud (this repository's GitHub Release `data-videos`), listed in `eval/annotations/videos.csv`. YOLO pretrained weights download automatically on the first run.
>
> | Task | Command (on Windows you can double-click the files in `scripts/windows/`) |
> |---|---|
> | Download all videos to `data/` | `python scripts/videos.py pull` (`videos_pull.bat`) |
> | Upload and register a new video | `python scripts/videos.py push video.mp4 --id v010 --source-url <source URL>` (drag the video onto `videos_push.bat`) |
> | See which videos are downloaded / uploaded | `python scripts/videos.py status` |
>
> It uses the GitHub account `git push` is already signed in with, nothing else to set up; it only downloads files that are missing or changed, and checks them with SHA-256. Commit `videos.csv` after uploading.

## Real-time mode

```mermaid
flowchart LR
    S[Camera / RTSP stream] --> F["Reader thread<br/>keeps only the newest frame"]
    F --> Y["YOLO11 + BoT-SORT<br/>every frame, GPU used automatically"]
    Y --> O["Live reasoning<br/>rules on the last 8 s of tracks every 0.5 s"]
    O --> A[On-screen alerts]
    O --> J[(events.jsonl)]
    O --> W[Webhook push]
```

```bash
python src/realtime.py rtsp://user:password@192.168.1.10:554/stream1 --show --north-deg 0
python src/realtime.py 0 --show                                  # USB camera
python src/realtime.py data/intersection.mp4 --show              # video file, played at camera speed (simulated live)
python src/realtime.py ... --save outputs/live.mp4               # record the view
python src/realtime.py ... --webhook http://127.0.0.1:8000/alert # POST every alert as JSON
python scripts/alert_receiver.py --port 8000                     # example receiver
```

- **Does not slow down over time**: when detection can't keep up with the camera, old frames are skipped and only the newest is processed, so latency stays constant.
- **Rules available live**: hard braking, accident, scooter fall, animal on road, emergency vehicle (with direction); collision risk and loss of control for dashcams. Each alert includes its "detection delay": braking-type alerts watch for 1.5 s to confirm the vehicle really stopped, about 1.7 s delay; animals and emergency vehicles are almost immediate.
- **Stream problems**:
  - Automatic reconnect after a disconnect (retries after 1, 2, 4… up to 10 s).
  - While the picture is frozen (network lag, identical frames) no hard braking is judged, so every car doesn't "stop suddenly" at once and cause false alarms.
  - Tracking is reset on a camera change or reconnect.
- **Occlusion fill-in**: when a vehicle is hidden behind a lamp post, its position is predicted from its speed and drawn as a dashed box (up to 1 s).
- **Not real-time yet**: fallen-object detection (needs the whole video to build the background and intersection structure) still runs offline only.

### Using a GPU
1. Go to [pytorch.org](https://pytorch.org/get-started/locally/), choose the CUDA version for your graphics card, and install the GPU build of PyTorch.
2. No extra option needed: `--device auto` uses the GPU and turns on FP16.
3. For more speed, convert to TensorRT: `yolo export model=yolo11s.pt format=engine half=True`, then use `--model yolo11s.engine`.

Model choice: `yolo11n` on CPU; on GPU `yolo11s` / `yolo11m` with `--imgsz 960` or `1280` to catch distant scooters.

### Windows laptop quick start (`scripts/windows/`, double-click or run from Command Prompt)
1. `setup_gpu.bat`: installs the packages and PyTorch for CUDA 12.6 (NVIDIA driver 560 or newer); it should end with `CUDA OK: True`.
2. `benchmark.bat "video path.mp4"`: measures the speed of each model and resolution on this computer and suggests a setting (target: 10+ frames per second).
3. `run_realtime.bat`: opens the live window, press `q` to quit; recordings and alert logs are saved in `outputs\realtime\`.
   - `run_realtime.bat`: the laptop's built-in camera
   - `run_realtime.bat "video path.mp4"`: a video file, played at camera speed
   - `run_realtime.bat rtsp://user:password@IP:554/stream1`: a network camera
   - The 2nd and 3rd arguments set the model and resolution, e.g. `run_realtime.bat "video.mp4" yolo11m.pt 960`
   - A phone can also act as a network camera: install a camera app that offers an RTSP stream and use the address it shows
4. `run_web.bat`: same, but with the web interface (console + phone driver screen); by default you draw a box around a video on screen. See "Web interface" below.

### Screen capture (`screen:select`)
Anything playing on screen can be analysed: a camera on a web page, a YouTube live stream, a video call.
```
scripts\windows\run_realtime.bat screen:select
```
1. The program first takes a screenshot; drag a box around the video and press Enter to confirm (C to cancel).
2. The terminal prints the area, e.g. `screen:100,150,960,540`; use that string next time instead of drawing again.
3. Keep the result window **outside** the selected area, or on a second screen, or it will capture itself.

Other forms: `screen` (whole main screen), `screen:2` (second screen); `--screen-fps` sets captures per second, default 15.

### Night mode (`--night auto|on|off`)
Night cameras raise their gain automatically, so the picture is not darker, but vehicles become just headlight blobs with detection confidence mostly 0.08–0.2; the day setting (tracking starts at confidence 0.25) loses them completely.
- `auto` (default): live sources (camera, stream, screen capture) switch it on between 18:00 and 06:00 by the computer's clock; video files keep the day setting. Change the hours with `--night-hours 18-6`.
- Night setting: detection confidence 0.08, resolution at least 960, tracking threshold 0.10 (`configs/botsort_night.yaml`); an object is boxed only after 3 sightings, to avoid flickering false boxes; short disappearances caused by headlight glare are not treated as impact occlusion.
- Measured (night recording at Minquan E. Rd. / Dunhua N. Rd., Taipei, yolo11s): stable tracked objects went from 8 to 11. Resolution and thresholds only help when changed together; changing just one makes almost no difference.
- Limits: scooters with high beams and distant views are still often missed; the real fix is fine-tuning the model on night intersection images, or a better source picture (enlarge the player, pick the highest quality, connect to the original stream).

### Taipei City traffic cameras (`taipei:<camera id>`)
```
scripts\windows\run_realtime.bat taipei:138
python src/realtime.py taipei:138 --show
```
- The camera id is the `id` at the end of the Taipei City Traffic Engineering Office live-video address, e.g. `https://hls.bote.gov.taipei/live/index.html?id=138` (`BOT138` on tw.live is the same camera).
- The program follows the web player's steps: it asks the server to start transcoding and reads once the stream is ready: HLS, 720×480, about 1 s per segment.
- **At most 150 s per run**, matching the web page's own "150 s per view" limit; run it again to keep watching.
- Long-term or value-added use of Taipei's live video requires an access licence from the Taipei City Traffic Engineering Office. For class demos and short tests, stay within the limits above.
- Camera orientation differs by location; to say directions like "coming from the northeast", work out north from the picture and add `--north-deg`.
- HLS delivers about 1 s of video at a time; the program feeds it into the analysis evenly by video timestamp, so the view runs about 1.5 s behind the web page.

### Web interface: console + driver screen (`--web`)
```
scripts\windows\run_web.bat                 (draw a box around a video on screen; the console opens in the browser)
python src/realtime.py taipei:138 --web --web-open
python src/realtime.py video.mp4 --web --web-lan --web-hold
```
| Console `http://localhost:8080/` | Driver screen `/driver` |
|---|---|
| ![Console](docs/images/web_console.jpg) | ![Driver screen](docs/images/web_driver.jpg) |

- **Console** (for a traffic control centre): live analysis view, a ticker styled like a roadside message sign (CMS), event log (filter by type), road users of each type in view, events so far, and the direction of the latest emergency vehicle. An alert sound can be turned on.
- **Driver screen** (for a phone): normally a green "Road ahead clear"; on an alert it switches to a triangle warning sign, a direction compass and a description; danger alerts stay 20 s, caution alerts 12 s. After tapping "Turn on voice alerts" it reads alerts aloud (English; Mandarin with `--lang zh`), vibrates for danger alerts, and keeps the screen on.
- **Phone connection**: add `--web-lan`; the terminal prints `http://<laptop IP>:8080/driver`, which a phone on the same Wi-Fi can open. The first time, Windows asks about the firewall; allow "private networks".
- No extra packages needed (Python standard-library HTTP server; MJPEG for the video, Server-Sent Events for events). Pages reconnect by themselves after a disconnect.
- `--web-hold`: keeps the web pages open after the video ends, handy for demos; quit with Ctrl+C. `--web-port` changes the port.
- **Language**: alert text, video labels and both web pages are in English by default. `--lang zh` switches all of them to Chinese; to see only the pages in Chinese, add `?lang=zh` to the address (the alert text still follows `--lang`). The offline `src/reason.py` and `scripts/run_pipeline.py` take the same `--lang`.
- When capturing the screen, keep the browser **off the selected video** (e.g. split the screen with Win+← / Win+→), or the console will analyse its own picture.
- Limits: a phone browser in the background or with the screen off gets no alerts; voice needs a voice for that language (English or Chinese) on the phone.

### Test results (CPU, 2 cores)

| Test | Result |
|---|---|
| Speed: yolo11n / yolo11s, 640 | 10.4 / 5.9 frames per second; median latency 97 / 175 ms |
| Normal traffic (own intersection recording, 48–72 s) | 0 false alarms; vehicle with flashing lights detected, direction correct |
| Crash compilation 4–18 s (car hits tree) | Tree crash detected (1.7 s delay) |
| 8 animal photos | 6 raised alerts, all classes correct |
| Network stream cut for 7 s | Reconnected automatically, the same ambulance was not alerted twice, webhook received normally |

GPU speed has not been measured yet (this development machine has no GPU). Run it on a computer with a graphics card; the `fps` and `latency_ms` printed at the end are the measured values.

## Screenshots

| Accident (car hits tree) + debris | Cargo falling off a truck |
|---|---|
| ![Accident](docs/images/accident_tree.jpg) | ![Fallen object](docs/images/fallen_cargo.jpg) |
| **Emergency vehicle (flashing lights) + occlusion fill-in (dashed)** | **Animal on road** |
| ![Emergency vehicle](docs/images/emergency_occlusion.jpg) | ![Animal](docs/images/animal.jpg) |

> The emergency-vehicle picture is a test clip of our own intersection video with synthetic flashing lights; the animal picture is a public COCO photo.

## Current progress

- **Done**
  - **Input**: 7 videos (6 online crash videos + 1 self-recorded intersection video).
  - **Detection & tracking**: YOLO11 with BoT-SORT boxes cars, trucks, buses, scooters, pedestrians and animals and keeps the same ID on each; vehicles hidden behind lamp posts keep a dashed box.
  - **Reasoning (first version)**: track rules detect hard braking, accidents, scooter falls and fallen objects on the road.
  - **Alerts (first version)**: text overlaid on the video (English by default, Chinese with `--lang zh`), in two levels (Caution / Danger), with direction.
  - **Results**:
    - Crash compilation (6 labelled events): 2 detected (tree crash, truck cargo spill); false alarms inside labelled windows reduced from 2 to 0.
    - Normal-traffic video: false alarms reduced from 38 to 3 (the "hard braking" alarms caused by the video itself freezing are now filtered out).
- **In progress**
  - **Live streams / real-time**: `src/realtime.py` takes cameras and RTSP streams, detects frame by frame and raises alerts as they happen (with webhook push); 6–10 frames per second and about 0.1–0.2 s latency on CPU. The GPU path is written but not yet measured on a graphics card; fallen-object detection is not real-time yet.
  - **Ambulance / emergency vehicles**: detects flashing red/blue roof lights and reports the direction; classifier validation set (329 images) 84% recall, 1.7% false positives. Flashing lights tested on synthetic footage only (detection and direction correct; a steady red light control was not flagged).
  - **Animals**: recognises dogs, cats, cows and more; 6 of 8 public photos raised alerts, one cat was labelled as a dog. Still needs real road footage.
  - **Web interface**: the console and the driver screen (phone) connect to the live analysis; the driver screen reads alerts aloud (English or Mandarin) and vibrates. Not yet run continuously at a real intersection.
- **Planned**
  - Pushing alerts to drivers: the driver screen has to stay open in the browser; background push (app or Web Push) and a physical roadside sign are not connected yet.

## Known limitations
- The detector is a COCO-pretrained model; it handles fallen riders and distant scooters in rain or at night poorly and needs fine-tuning on our own videos.
- The emergency-vehicle classifier was trained mostly on European/American and Indian vehicles; at Taiwanese intersections it mistakes buses and trucks with painted ads for emergency vehicles, so by default alerts are raised only for flashing lights. The classifier also cannot tell ambulances, fire engines and police cars apart.
- Animal alerts do not yet tell the road from the sidewalk.
- Rule thresholds were tuned on a few videos and may overfit; more labelled data is needed to validate them.
- Real-time mode:
  - Fallen-object detection and learning the intersection structure (lamp posts, signal arms) run offline only; in real-time mode, vehicle boxes cut by lamp posts are more likely to be misjudged as hard braking.
  - Braking-type alerts need 1.5 s of confirmation, about 1.7 s delay.
  - Below 3 frames per second, flashing lights may be missed.
- The frozen-picture filter also treats freeze-frames and slow motion in edited videos as lag, so no hard-braking alerts are raised during them; live cameras are not affected.

## Team upload log

Updated automatically by GitHub Actions on every push: see [docs/team-activity/README.md](docs/team-activity/README.md) (in Chinese).
