# 智慧交通影像分析

<details>
<summary><b>🌐 English version</b> (click to expand)</summary>

> Translation of the Chinese README below. If the two differ, the Chinese text is the current one.

Detects vehicles, pedestrians and animals in intersection video, uses rule-based scene reasoning to recognise accidents, fallen objects, approaching emergency vehicles and similar situations, and overlays alerts on the video (English by default, Chinese with `--lang zh`).

VideoDataset link:https://drive.google.com/drive/folders/1f7UJc97Yp2cnyJ62IwZjB3ccGoP46yFJ?usp=drive_link

### System design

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

#### Event types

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

### Usage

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

### Real-time mode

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

#### Using a GPU
1. Go to [pytorch.org](https://pytorch.org/get-started/locally/), choose the CUDA version for your graphics card, and install the GPU build of PyTorch.
2. No extra option needed: `--device auto` uses the GPU and turns on FP16.
3. For more speed, convert to TensorRT: `yolo export model=yolo11s.pt format=engine half=True`, then use `--model yolo11s.engine`.

Model choice: `yolo11n` on CPU; on GPU `yolo11s` / `yolo11m` with `--imgsz 960` or `1280` to catch distant scooters.

#### Windows laptop quick start (`scripts/windows/`, double-click or run from Command Prompt)
**One click** (uses the project's own `.venv`):

| File | What it does |
|---|---|
| `setup.bat` | First time on a computer: creates `.venv`, installs packages, switches on an NVIDIA GPU if present, downloads the videos |
| `demo.bat` | Starts the program with the web pages (`demo.bat phone` also allows a phone; `demo.bat "data\video.mp4"` picks the source) |
| `update.bat` | Gets the latest `main`, new packages and new videos |

The other files, which also use `.venv` when it exists:

1. `setup_gpu.bat`: installs the packages and PyTorch for CUDA 12.6 (NVIDIA driver 560 or newer); it should end with `CUDA OK: True`.
2. `benchmark.bat "video path.mp4"`: measures the speed of each model and resolution on this computer and suggests a setting (target: 10+ frames per second).
3. `run_realtime.bat`: opens the live window, press `q` to quit; recordings and alert logs are saved in `outputs\realtime\`.
   - `run_realtime.bat`: the laptop's built-in camera
   - `run_realtime.bat "video path.mp4"`: a video file, played at camera speed
   - `run_realtime.bat rtsp://user:password@IP:554/stream1`: a network camera
   - The 2nd and 3rd arguments set the model and resolution, e.g. `run_realtime.bat "video.mp4" yolo11m.pt 960`
   - A phone can also act as a network camera: install a camera app that offers an RTSP stream and use the address it shows
4. `run_web.bat`: same, but with the web interface (console + phone driver screen); by default you draw a box around a video on screen. See "Web interface" below.

#### Screen capture (`screen:select`)
Anything playing on screen can be analysed: a camera on a web page, a YouTube live stream, a video call.
```
scripts\windows\run_realtime.bat screen:select
```
1. The program first takes a screenshot; drag a box around the video and press Enter to confirm (C to cancel).
2. The terminal prints the area, e.g. `screen:100,150,960,540`; use that string next time instead of drawing again.
3. Keep the result window **outside** the selected area, or on a second screen, or it will capture itself.

Other forms: `screen` (whole main screen), `screen:2` (second screen); `--screen-fps` sets captures per second, default 15. Black bars and window edges around the video are cut away automatically, so the box can be loose; `--screen-trim off` keeps the whole box.

#### Night mode (`--night auto|on|off`)
Night cameras raise their gain automatically, so the picture is not darker, but vehicles become just headlight blobs with detection confidence mostly 0.08–0.2; the day setting (tracking starts at confidence 0.25) loses them completely.
- `auto` (default): live sources (camera, stream, screen capture) switch it on between 18:00 and 06:00 by the computer's clock; video files keep the day setting. Change the hours with `--night-hours 18-6`.
- Night setting: detection confidence 0.08, resolution at least 960, tracking threshold 0.10 (`configs/botsort_night.yaml`); an object is boxed only after 3 sightings, to avoid flickering false boxes; short disappearances caused by headlight glare are not treated as impact occlusion.
- Measured (night recording at Minquan E. Rd. / Dunhua N. Rd., Taipei, yolo11s): stable tracked objects went from 8 to 11. Resolution and thresholds only help when changed together; changing just one makes almost no difference.
- Limits: scooters with high beams and distant views are still often missed; the real fix is fine-tuning the model on night intersection images, or a better source picture (enlarge the player, pick the highest quality, connect to the original stream).

#### Videos OpenCV cannot read
If a file is in a codec OpenCV here cannot decode (AV1 from YouTube is the usual one), `realtime.py`, `detect_track.py` and `run_pipeline.py` stop at once with the codec name and the `ffmpeg` command that converts it to H.264, instead of reading 0 frames and reporting 0 alerts. A video picked on the web console that cannot be read shows the message there and the console keeps running.

#### Splitting a compilation (`scripts/split_clips.py`)
Compilations put many camera clips back to back; the rules need one camera per file. `python scripts/split_clips.py w10.mp4 --prefix w10_` (Windows: drag the video onto `scripts\windows\split_clips.bat`) cuts at every camera change, the same way real-time mode detects a scene cut, drops title cards, black screens and pieces under 3 s, and writes `<name>_clips\w10_01.mp4 …` plus `clips.csv` with each clip's start and end in the original. `--dry-run` only lists the cuts.

#### Image clean-up before YOLO (`--enhance off|auto|<steps>`)
Rain, night, headlight glare, compression, sensor noise and a blurred lens cost the detector boxes. `src/enhance.py` cleans each frame before it goes to YOLO; flashing-light and debris checks still look at the original frame. OpenCV only, 4–22 ms per 720p frame on CPU.

| Step | What it does |
|---|---|
| `rain` | thin, bright, falling streaks are replaced by a 5×5 median |
| `jpeg` | 8×8 compression blocks are smoothed (bilateral filter at half size) |
| `noise` | grainy sensor noise: two bilateral passes, strength set from the measured noise |
| `night` | noise is smoothed, then the lightness channel is brightened with a gamma chosen from the mean brightness |
| `glare` | the brightest tones (headlights) are compressed so the car around them keeps its contrast |
| `blur` | unsharp mask |

- `off` (default): no change. `auto`: measures the frame once a second (brightness, saturated pixels, sharpness, 8×8 blockiness, noise level, streaks; letterbox bars are ignored) and turns on only what it needs. A clean daytime frame passes unchanged. You can also give a fixed list: `--enhance night,glare`.
- In real-time mode, night mode adds the `night` step, because lit city streets are too bright for `auto` to call them night.
- Works with `realtime.py`, `detect_track.py` and `run_pipeline.py`. The HUD shows the active steps, e.g. `enh rain`.
- Synthetic test (`scripts/eval_enhance.py`, 72 frames from 6 videos, yolo11s at 640; recall of the boxes YOLO finds on the clean frame): rain 54% → **82%**, compression 68% → **79%**, blur 79% → 82%, noise (Gaussian variance 0.002 / 0.005 / 0.010) 91% → **97%**, 84% → **91%**, 77% → **83%**, night 78% → 80%, glare 67% → 67%, clean frames 100% → 100% (unchanged). Full table: `eval/results/enhance.md`. Make test videos with `scripts/degrade.py`.
- Real footage: with `--enhance auto` the full pipeline gives the same alerts as without it on Data_2 (recall 3/7, 0 false alarms) and Data_7 (0 alerts), so the clean-up does not break the existing results.
- Real bad-weather clips (18 fixed-camera clips of snow, ice, rain and night; `eval/results/weather_real.md`): boxes per frame 8.24 → 8.25 and alerts 10 → 9. On real footage the clean-up barely changes anything; the synthetic gains do not carry over.
- Limits: glare cannot be undone where the picture is saturated white; the night step barely helps, because YOLO already copes with a darker picture, and the bigger night problem is the small, dim objects (see night mode). The numbers are on synthetic degradations, not on real rain or night footage with labels.

#### Taipei City traffic cameras (`taipei:<camera id>`)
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

#### Web interface: console + driver screen (`--web`)
```
scripts\windows\run_web.bat                 (draw a box around a video on screen; the console opens in the browser)
python src/realtime.py taipei:138 --web --web-open
python src/realtime.py video.mp4 --web --web-lan --web-hold
```
| Console `http://localhost:8080/` | Driver screen `/driver` |
|---|---|
| ![Console](docs/images/web_console.jpg) | ![Driver screen](docs/images/web_driver.jpg) |

- **Console** (for a traffic control centre): live analysis view, a ticker styled like a roadside message sign (CMS), event log (filter by type), road users of each type in view, events so far, and the direction of the latest emergency vehicle. An alert sound can be turned on.
- **Driver screen** (for a phone): normally a green "Road ahead clear"; on an alert it switches to a triangle warning sign, a direction compass and a description; danger alerts stay 20 s, caution alerts 12 s. After tapping "Turn on voice alerts" it sounds a warning tone (1 beep for caution, 3 fast beeps for danger), then reads the alert aloud (English; Mandarin with `--lang zh`), vibrates for danger alerts, and keeps the screen on.
- **Phone connection**: add `--web-lan`; the terminal prints `http://<laptop IP>:8080/driver`, which a phone on the same Wi-Fi can open. The first time, Windows asks about the firewall; allow "private networks".
- No extra packages needed (Python standard-library HTTP server; MJPEG for the video, Server-Sent Events for events). Pages reconnect by themselves after a disconnect.
- `--web-hold`: keeps the web pages open after the video ends, handy for demos; quit with Ctrl+C. `--web-port` changes the port.
- **Replay and video picker**: above the video on the console, "Replay" runs the current file again and the "Video" list switches to any video in `data/`. Use `--web-hold` so they still work after a video ends. Only the computer running the program can switch videos, not phones.
- **Language**: alert text, video labels and both web pages are in English by default. `--lang zh` switches all of them to Chinese; to see only the pages in Chinese, add `?lang=zh` to the address (the alert text still follows `--lang`). The offline `src/reason.py` and `scripts/run_pipeline.py` take the same `--lang`.
- When capturing the screen, keep the browser **off the selected video** (e.g. split the screen with Win+← / Win+→), or the console will analyse its own picture.
- Limits: a phone browser in the background or with the screen off gets no alerts; voice needs a voice for that language (English or Chinese) on the phone.

#### Test results (CPU, 2 cores)

| Test | Result |
|---|---|
| Speed: yolo11n / yolo11s, 640 | 10.4 / 5.9 frames per second; median latency 97 / 175 ms |
| Normal traffic (own intersection recording, 48–72 s) | 0 false alarms; vehicle with flashing lights detected, direction correct |
| Crash compilation 4–18 s (car hits tree) | Tree crash detected (1.7 s delay) |
| 8 animal photos | 6 raised alerts, all classes correct |
| Network stream cut for 7 s | Reconnected automatically, the same ambulance was not alerted twice, webhook received normally |

GPU speed has not been measured yet (this development machine has no GPU). Run it on a computer with a graphics card; the `fps` and `latency_ms` printed at the end are the measured values.

### Screenshots

| Accident (car hits tree) + debris | Cargo falling off a truck |
|---|---|
| ![Accident](docs/images/accident_tree.jpg) | ![Fallen object](docs/images/fallen_cargo.jpg) |
| **Emergency vehicle (flashing lights) + occlusion fill-in (dashed)** | **Animal on road** |
| ![Emergency vehicle](docs/images/emergency_occlusion.jpg) | ![Animal](docs/images/animal.jpg) |

> The emergency-vehicle picture is a test clip of our own intersection video with synthetic flashing lights; the animal picture is a public COCO photo.

### Current progress

#### Score table (Dec 14; offline pipeline, `eval/eval_gt.py`)

| Video | Labelled events | Detected (type matches) | False alarms in "no alert" windows | Wrong type | Unlabelled alerts |
|---|---|---|---|---|---|
| data2 (crash compilation) | 7 | 3 | 0 | 0 | 0 |
| data7 (1 min normal traffic) | 0 | — | 0 | 0 | 0 |
| v010 (deer, handheld) | 1 | 1 | 0 | 0 | 0 |
| v011 (dog, dashcam) | 3 | 3 | 0 | 0 | 0 |
| Ghahremannezhad (2022) dataset, 29 videos | video level | 8/29 (28%) | — | — | — |

Missed in data2: 3 scooter crashes far away (the detector hardly sees the riders) and 1 slow stop facing the camera. Details: `docs/report/04_results.md`. Not scored yet: 3 ambulance clips and 18 bad-weather clips (no labels yet).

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

### Known limitations
- The detector is a COCO-pretrained model; it handles fallen riders and distant scooters in rain or at night poorly and needs fine-tuning on our own videos.
- The emergency-vehicle classifier was trained mostly on European/American and Indian vehicles; at Taiwanese intersections it mistakes buses and trucks with painted ads for emergency vehicles, so by default alerts are raised only for flashing lights. The classifier also cannot tell ambulances, fire engines and police cars apart.
- Animal alerts do not yet tell the road from the sidewalk.
- Rule thresholds were tuned on a few videos and may overfit; more labelled data is needed to validate them.
- Real-time mode:
  - Fallen-object detection and learning the intersection structure (lamp posts, signal arms) run offline only; in real-time mode, vehicle boxes cut by lamp posts are more likely to be misjudged as hard braking.
  - Braking-type alerts need 1.5 s of confirmation, about 1.7 s delay.
  - Below 3 frames per second, flashing lights may be missed.
- The frozen-picture filter also treats freeze-frames and slow motion in edited videos as lag, so no hard-braking alerts are raised during them; live cameras are not affected.

</details>

偵測路口影片中的車輛、行人與動物，用規則式情境推理判斷事故、掉落物、緊急車輛接近等狀況，並在影片上疊加警示（預設英文，`--lang zh` 改為中文）。

## 系統設計

兩段式流程：先跑一次較慢的 AI 偵測、存下每幀軌跡，之後所有判斷都只讀這份紀錄，改規則重跑只要幾分鐘。

```mermaid
flowchart LR
    V[影片<br/>路口監視器／行車記錄器] --> D["① 偵測與追蹤<br/>src/detect_track.py<br/>YOLO11 + BoT-SORT"]
    D --> T[(tracks.jsonl<br/>每幀軌跡)]
    T --> R["② 推理<br/>src/reason.py<br/>軌跡整理＋事件規則"]
    V --> R
    R --> A[警示影片<br/>文字警示＋方位]
    R --> E[(events.json)]
    E --> G["③ 評分<br/>eval/eval_gt.py"]
    H[人工標註] --> G
```

| 檔案 | 說明 |
|---|---|
| `scripts/run_pipeline.py` | 一鍵執行 ①＋②，依鏡頭類型自動帶入參數 |
| `src/realtime.py` | 即時模式：攝影機／RTSP 串流輸入，逐幀偵測＋即時規則，警示即時推送 |
| `scripts/alert_receiver.py` | 接收即時警示（webhook）的範例伺服器，之後可在這裡轉發給駕駛或控制中心 |
| `src/detect_track.py` | YOLO11 + BoT-SORT 偵測與追蹤（車輛、機車、行人、貓狗馬羊牛），輸出每幀位置、類別、信心值 |
| `src/reason.py` | 軌跡整理、場景理解、事件規則與警示疊加（英文／中文） |
| `configs/botsort_tuned.yaml` | 一般設定：遺失目標保留 5 秒 |
| `configs/botsort_lowconf.yaml` | 小目標設定：信心值 0.20 就開始追蹤（遠處／陰影下的機車） |
| `models/emergency_cls.pt` | 自行訓練的「緊急車輛 vs 一般車」分類器（11 MB） |
| `scripts/train_emergency_cls.py` | 重新訓練上述分類器 |
| `eval/eval_gt.py`、`eval/v3_gt.json` | 依人工標註計算召回率與誤報 |
| `eval/results/` | 各測試的事件輸出（events.json）與測試標準答案 |
| `docs/presentation/` | 提案簡報 PDF 與第 4–6 頁講稿 |
| `docs/images/` | 成果截圖 |

### 事件類型

| 事件 | 鏡頭 | 判斷方式 |
|---|---|---|
| HARD_DECEL 急煞 | 固定 | 0.6 秒內速度降到峰值 30% 以下，並維持 1.5 秒 |
| ACCIDENT 事故 | 固定 | 急煞時與其他車接觸，或急煞時曾短暫被遮蔽（撞擊、煙塵） |
| MOTO_CRASH 機車事故 | 固定 | 騎士急停，或框形狀突變（倒下）且同時減速、沒被遮擋 |
| FOREIGN_OBJECT 掉落物 | 固定 | 快／慢雙背景找出新出現且停留的物體；落地靜止後持續框住至少 3 秒 |
| ANIMAL_ON_ROAD 動物闖入 | 兩者 | 偵測到貓、狗、馬、羊、牛；附近有車輛正在靠近時升為「危險」 |
| EMERGENCY_VEHICLE 緊急車輛 | 兩者 | 車頂紅／藍警示燈閃爍（2 秒內至少 4 次明確亮→暗）；分類器負責標示「救護車／緊急車輛」；可輸出方位（例如「從東北方駛來」） |
| COLLISION_RISK 碰撞風險 | 行車記錄器 | 由框的放大速度推算碰撞時間（TTC），小於 1.2 秒 |
| LOSS_OF_CONTROL 失控 | 行車記錄器 | 前車框的寬高比在 0.6 秒內暴增（車身突然轉橫） |

## 使用方式

```bash
pip install -r requirements.txt

# 一鍵執行（輸出到 outputs/<影片名>/）
python scripts/run_pipeline.py data/intersection.mp4                  # 固定路口監視器
python scripts/run_pipeline.py data/dashcam.mp4 --camera dashcam      # 行車記錄器
python scripts/run_pipeline.py data/intersection.mp4 --skip-detect    # 只改規則時，沿用上次的軌跡
python scripts/run_pipeline.py data/intersection.mp4 --max-frames 300 # 快速試跑前 300 幀
```

分步驟執行：

```bash
# ① 偵測與追蹤（固定路口監視器，小目標設定）
python src/detect_track.py --source data/intersection.mp4 --stride 2 --imgsz 1280 --conf 0.12 \
       --tracker configs/botsort_lowconf.yaml --out outputs/intersection_annotated.mp4

# ② 推理與警示
python src/reason.py --video data/intersection.mp4 --tracks outputs/intersection_annotated.tracks.jsonl \
       --stride 2 --north-deg 0

# 行車記錄器影片：兩個步驟都加上 --moving-camera
# ③ 對照人工標註評分
python eval/eval_gt.py --gt eval/v3_gt.json --events outputs/xxx_alerts.events.json
```

`reason.py` 參數：
- `--north-deg`：畫面中「北方」的角度（0 = 正上方，順時針）。設定後緊急車輛方向會用東西南北表示，否則用「畫面左上方」這類描述。
- `--ev-appearance-alerts`：只看外觀（沒有閃爍燈）也發緊急車輛警示。預設關閉，原因見下方限制。
- `--no-foreign`：略過掉落物偵測（較快）。

> 影片不放進 Git，統一存在雲端（本倉庫的 GitHub Release `data-videos`），清單在 `eval/annotations/videos.csv`。YOLO 預訓練權重第一次執行時會自動下載。
>
> | 要做的事 | 指令（Windows 可直接雙擊 `scripts/windows/` 裡的檔案） |
> |---|---|
> | 下載所有影片到 `data/` | `python scripts/videos.py pull`（`videos_pull.bat`） |
> | 上傳新影片並登記 | `python scripts/videos.py push 影片.mp4 --id v010 --source-url <來源網址>`（把影片拖到 `videos_push.bat` 上） |
> | 看哪些影片已下載／已上傳 | `python scripts/videos.py status` |
>
> 用的是 `git push` 已經登入的 GitHub 帳號，不用另外設定；只會下載缺少或內容有變的檔案，並用 SHA-256 檢查是否完整。上傳後記得提交 `videos.csv`。

## 即時模式

```mermaid
flowchart LR
    S[攝影機／RTSP 串流] --> F["讀取執行緒<br/>只留最新一幀"]
    F --> Y["YOLO11 + BoT-SORT<br/>逐幀，GPU 自動啟用"]
    Y --> O["即時推理<br/>每 0.5 秒對最近 8 秒軌跡套用規則"]
    O --> A[畫面警示]
    O --> J[(events.jsonl)]
    O --> W[Webhook 推送]
```

```bash
python src/realtime.py rtsp://帳號:密碼@192.168.1.10:554/stream1 --show --north-deg 0
python src/realtime.py 0 --show                                  # USB 攝影機
python src/realtime.py data/intersection.mp4 --show              # 影片檔，以攝影機速度播放（模擬即時）
python src/realtime.py ... --save outputs/live.mp4               # 錄下畫面
python src/realtime.py ... --webhook http://127.0.0.1:8000/alert # 每則警示以 JSON POST 出去
python scripts/alert_receiver.py --port 8000                     # 接收端範例
```

- **不會越跑越慢**：偵測速度跟不上攝影機時直接跳過舊畫面，只處理最新一幀，延遲維持固定。
- **即時可用的規則**：急煞、事故、機車倒地、動物闖入、緊急車輛（含來向）；行車記錄器的碰撞風險、失控。每則警示附「偵測延遲」：急煞類需觀察 1.5 秒確認車輛真的停住，約延遲 1.7 秒；動物、緊急車輛幾乎立即。
- **串流異常處理**：
  - 斷線自動重連（1、2、4…最多 10 秒重試）。
  - 畫面凍結（網路卡頓、整段相同畫面）時不判斷急煞，避免所有車同時「急停」造成誤報。
  - 換鏡頭或重新連線時重設追蹤。
- **遮擋補框**：車輛被燈柱擋住時，依原本速度預測位置，畫虛線框（最多 1 秒）。
- **尚未即時化**：掉落物偵測（需要整段影片建立背景與路口結構），目前仍只在離線模式。

### 使用 GPU
1. 到 [pytorch.org](https://pytorch.org/get-started/locally/) 選擇顯示卡對應的 CUDA 版本，安裝 GPU 版 PyTorch。
2. 執行時不用加參數，`--device auto` 會自動使用 GPU 並開啟 FP16。
3. 想更快可轉成 TensorRT：`yolo export model=yolo11s.pt format=engine half=True`，再用 `--model yolo11s.engine`。

模型選擇：CPU 用 `yolo11n`；GPU 可用 `yolo11s`／`yolo11m`，搭配 `--imgsz 960` 或 `1280` 抓遠處機車。

### Windows 筆電快速開始（`scripts/windows/`，可直接雙擊或在命令提示字元執行）
**一鍵執行**（使用專案自己的 `.venv`）：

| 檔案 | 用途 |
|---|---|
| `setup.bat` | 新電腦第一次使用：建立 `.venv`、安裝套件、有 NVIDIA 顯卡就啟用、下載影片 |
| `demo.bat` | 啟動程式和網頁（`demo.bat phone` 讓手機也能連；`demo.bat "data\影片.mp4"` 指定來源） |
| `update.bat` | 取得最新的 `main`、新套件和新影片 |

其他檔案（有 `.venv` 時也會使用它）：

1. `setup_gpu.bat`：安裝套件與 CUDA 12.6 版 PyTorch（NVIDIA 驅動 560 以上），最後應顯示 `CUDA OK: True`。
2. `benchmark.bat "影片路徑.mp4"`：在這台電腦上測試各模型與解析度的速度，並建議設定（目標每秒 10 幀以上）。
3. `run_realtime.bat`：開啟即時視窗，按 `q` 結束；錄影與警示紀錄存在 `outputs\realtime\`。
   - `run_realtime.bat`：筆電內建鏡頭
   - `run_realtime.bat "影片路徑.mp4"`：影片檔，以攝影機速度播放
   - `run_realtime.bat rtsp://帳號:密碼@IP:554/stream1`：網路攝影機
   - 第 2、3 個參數可指定模型與解析度，例如 `run_realtime.bat "影片.mp4" yolo11m.pt 960`
   - 手機也能當網路攝影機：安裝提供 RTSP 串流的攝影機 App，把它顯示的網址填進去即可
4. `run_web.bat`：同上，但改用網頁介面（監看台＋手機駕駛端），預設框選螢幕上的影片；說明見下方「網頁介面」。

### 擷取螢幕畫面（`screen:select`）
任何正在螢幕上播放的影像都能分析：網頁上的監視器、YouTube 直播、視訊會議畫面。
```
scripts\windows\run_realtime.bat screen:select
```
1. 程式會先截一張螢幕，用滑鼠框出影片的範圍，按 Enter 確認（按 C 取消）。
2. 終端機會印出這個範圍，例如 `screen:100,150,960,540`；下次直接用這串就不必再框。
3. 分析結果視窗要放在框選範圍**外面**，或放到第二個螢幕，否則會把自己的畫面也拍進去。

其他寫法：`screen`（整個主螢幕）、`screen:2`（第 2 個螢幕）；`--screen-fps` 設定每秒擷取張數，預設 15。影片周圍的黑邊和視窗邊框會自動裁掉，框選時框大一點也沒關係；加 `--screen-trim off` 則保留整個框。

### 夜間模式（`--night auto|on|off`）
夜間監視器會自動拉高增益，畫面並不比較暗，但車輛只剩車頭燈光團，偵測信心多半只有 0.08–0.2，日間設定（信心 0.25 才開始追蹤）會完全追不到。
- `auto`（預設）：直播來源（攝影機、串流、螢幕擷取）依電腦時間在 18:00–06:00 自動啟用；影片檔維持日間設定。時段可用 `--night-hours 18-6` 調整。
- 夜間設定：偵測信心 0.08、解析度至少 960、追蹤門檻 0.10（`configs/botsort_night.yaml`）；同一物體出現 3 次才畫框，避免閃爍的誤框；車頭燈眩光造成的短暫消失不當成撞擊遮蔽。
- 實測（臺北民權東路／敦化北路口夜間錄影，yolo11s）：穩定追蹤物體由 8 個增加到 11 個。解析度與門檻要一起調整才有效，只調其中一項幾乎沒有差別。
- 限制：開大燈的機車、遠景鏡頭仍常漏抓；根本改善需要用夜間路口影像微調模型，或提高來源畫質（放大播放器、選最高畫質、直接接原始串流）。

### 讀不到的影片
如果影片的編碼這裡的 OpenCV 不支援（最常見的是 YouTube 的 AV1），`realtime.py`、`detect_track.py`、`run_pipeline.py` 會立刻停止，顯示編碼名稱和轉成 H.264 的 `ffmpeg` 指令，不會再讀到 0 張畫面卻顯示「0 則警示」。在網頁控制台選到讀不了的影片時，訊息會顯示在控制台上，控制台繼續運作。

### 拆開合輯影片（`scripts/split_clips.py`）
合輯影片把很多段監視器畫面接在一起，但判斷規則需要一個檔案只有一支鏡頭。`python scripts/split_clips.py w10.mp4 --prefix w10_`（Windows：把影片拖到 `scripts\windows\split_clips.bat` 上）會在每次換鏡頭時切開（和即時模式偵測換場景的方法相同），去掉片頭字卡、黑畫面和短於 3 秒的片段，輸出 `<檔名>_clips\w10_01.mp4 …` 以及 `clips.csv`（每段在原片中的起訖時間）。`--dry-run` 只列出切點。

### 影像前處理（`--enhance off|auto|<步驟>`）
雨天、夜間、車燈眩光、壓縮失真、感光雜訊、鏡頭模糊都會讓偵測器漏掉物體。`src/enhance.py` 在每張畫面送進 YOLO 前先處理；閃爍燈與掉落物判斷仍看原始畫面。只用 OpenCV，CPU 上每張 720p 畫面 4–22 毫秒。

| 步驟 | 作用 |
|---|---|
| `rain` | 細、亮、往下的雨絲用 5×5 中值取代 |
| `jpeg` | 平滑 8×8 壓縮方塊（半尺寸雙邊濾波） |
| `noise` | 顆粒狀感光雜訊：兩次雙邊濾波，強度依量到的雜訊大小調整 |
| `night` | 先平滑雜訊，再依平均亮度選 gamma，只提亮亮度通道（顏色不偏） |
| `glare` | 壓縮最亮的色階（車燈），讓周圍車身保有對比 |
| `blur` | 銳化（unsharp mask） |

- `off`（預設）：不處理。`auto`：每秒量一次畫面（亮度、過曝像素、清晰度、8×8 方塊感、雜訊大小、雨絲；會略過上下黑邊），只開需要的步驟，白天乾淨的畫面完全不變。也可以指定：`--enhance night,glare`。
- 即時模式開啟夜間模式時會自動加上 `night`，因為有路燈的市區夜景對 `auto` 來說不夠暗。
- `realtime.py`、`detect_track.py`、`run_pipeline.py` 都能用。畫面左上角會顯示目前的步驟，例如 `enh rain`。
- 合成測試（`scripts/eval_enhance.py`，6 支影片共 72 張，yolo11s、640；以 YOLO 在乾淨畫面找到的框為準，算找回幾成）：雨天 54% → **82%**、壓縮 68% → **79%**、模糊 79% → 82%、雜訊（高斯變異數 0.002／0.005／0.010）91% → **97%**、84% → **91%**、77% → **83%**、夜間 78% → 80%、眩光 67% → 67%、乾淨畫面 100% → 100%（不受影響）。完整表格：`eval/results/enhance.md`；測試影片可用 `scripts/degrade.py` 產生。
- 真實影片：開 `--enhance auto` 跑完整流程，Data_2（召回 3/7、誤報 0）與 Data_7（0 則警示）的警示和不開時完全相同，代表前處理不會破壞現有結果。
- 真實惡劣天候片段（18 段固定監視器的雪、結冰、雨、夜間；`eval/results/weather_real.md`）：每張畫面的物體數 8.24 → 8.25、警示 10 → 9。真實畫面上前處理幾乎沒有影響，合成測試的提升沒有延續到真實影片。
- 限制：已經過曝成全白的地方，眩光處理救不回來；夜間步驟效果很小，因為 YOLO 本來就能應付變暗的畫面，夜間真正的問題是又小又暗的物體（見夜間模式）。以上是合成的劣化，還不是有標註的真實雨天或夜間影片。

### 臺北市交通監視器（`taipei:<鏡頭編號>`）
```
scripts\windows\run_realtime.bat taipei:138
python src/realtime.py taipei:138 --show
```
- 鏡頭編號就是臺北市交通管制工程處即時影像網址最後的 `id`，例如 `https://hls.bote.gov.taipei/live/index.html?id=138`（tw.live 上的 `BOT138` 也是同一支）。
- 程式會照網頁播放器的流程，先請伺服器開始轉檔，等串流準備好再讀取：HLS，720×480，每段約 1 秒。
- **每次最多分析 150 秒**，和網頁本身「每次觀看 150 秒」的限制一致；要再看就重新執行一次。
- 臺北市的即時影像若要長期或加值使用，需向臺北市交通管制工程處申請介接授權。課堂展示、短時間測試請在上述限制內使用。
- 鏡頭方位因點而異，要說出「從東北方來」這類方向時，請依畫面判斷北方，加上 `--north-deg`。
- HLS 一次送來約 1 秒的畫面，程式會依影片時間戳平均送進分析，因此畫面會比網頁晚約 1.5 秒。

### 網頁介面：監看台＋駕駛端（`--web`）
```
scripts\windows\run_web.bat                 （框選螢幕上的影片，瀏覽器自動開啟監看台）
python src/realtime.py taipei:138 --web --web-open
python src/realtime.py 影片.mp4 --web --web-lan --web-hold
```
| 監看台 `http://localhost:8080/` | 駕駛端 `/driver` |
|---|---|
| ![監看台](docs/images/web_console.jpg) | ![駕駛端](docs/images/web_driver.jpg) |

- **監看台**（給交控中心）：即時分析畫面、仿路側資訊看板（CMS）的跑馬燈、事件紀錄（可依類型篩選）、畫面中各類用路人數、本次累計事件、最近一次緊急車輛的來向。可開「提示音」。
- **駕駛端**（給手機）：平常顯示綠色「Road ahead clear」（中文模式為「前方路況正常」）；有警示時換成三角警告標誌、來向羅盤與說明，危險級警示停留 20 秒、注意級 12 秒。按「Turn on voice alerts」後先響提示音（注意級 1 聲、危險級急促 3 聲），再念出警示（英文；`--lang zh` 時為中文），危險級會震動，並保持螢幕常亮。
- **手機連線**：加上 `--web-lan`，終端機會印出 `http://<筆電 IP>:8080/driver`，手機和筆電連同一個 Wi-Fi 即可開啟。Windows 第一次會跳出防火牆詢問，請允許「私人網路」。
- 不需安裝其他套件（Python 標準函式庫 HTTP 伺服器；畫面用 MJPEG、事件用 Server-Sent Events）。斷線時頁面會自動重連。
- `--web-hold`：影片結束後網頁不關，方便展示；按 Ctrl+C 結束。`--web-port` 可換埠號。
- **重播與選片**：監看台影像上方的「Replay／重新播放」會重跑目前的影片檔，「Video／影片」清單可切換 `data/` 裡的任一支影片。搭配 `--web-hold`，影片結束後仍可使用。只有執行程式的電腦能換片，手機不行。
- **語言**：警示文字、影片上的標籤和兩個網頁預設為英文。加 `--lang zh` 全部改成中文；只想看中文網頁時，網址後加 `?lang=zh`（警示內容仍依 `--lang`）。離線的 `src/reason.py` 也有同樣的 `--lang`。
- 螢幕擷取時請讓瀏覽器**不要蓋住被框選的影片**（例如 Win+← / Win+→ 左右分割），否則會分析到監看台自己的畫面。
- 限制：手機瀏覽器在背景或螢幕關閉時收不到警示；語音需手機有對應語言的語音（英文或中文）。

### 測試結果（CPU，2 核心）

| 測試 | 結果 |
|---|---|
| 速度：yolo11n／yolo11s，640 | 每秒 10.4／5.9 幀；延遲中位數 97／175 ms |
| 正常車流（自錄路口 48–72 秒） | 0 誤報；閃爍警示燈車輛偵測到，方向正確 |
| 事故合輯 4–18 秒（撞樹） | 撞樹事故偵測到（延遲 1.7 秒） |
| 動物照片 8 張 | 6 張觸發警示，類別全對 |
| 網路串流中斷 7 秒 | 自動重連，同一台救護車不重複警示，webhook 正常收到 |

### 測試結果（GPU：Google Colab T4，2026-12-13）

| 模型 | 解析度 | 每秒幀數 |
|---|---|---|
| yolo11n | 640 | 21.7 |
| yolo11s | 640 | 19.7 |
| yolo11m | 960 | 18.1 |
| yolo11m | 1280 | 16.1 |

雲端 GPU 的數字，不等於現場筆電；各模型差距小，代表瓶頸在讀取影片與 CPU。詳細與離線偵測比較見 [eval/results/colab_t4/](eval/results/colab_t4/README.md)。

## 成果截圖

| 事故（撞樹）＋碎片 | 卡車掉落物 |
|---|---|
| ![事故](docs/images/accident_tree.jpg) | ![掉落物](docs/images/fallen_cargo.jpg) |
| **緊急車輛（警示燈閃爍）＋遮擋補框（虛線）** | **動物闖入** |
| ![緊急車輛](docs/images/emergency_occlusion.jpg) | ![動物](docs/images/animal.jpg) |

> 緊急車輛畫面為自錄路口影片加上合成閃爍燈的測試片段；動物畫面為 COCO 公開照片。

## 目前進度

### 評分總表（12/14，離線流程，`eval/eval_gt.py`）

| 影片 | 標註事件 | 抓到（類型相符） | 「不該警示」區間誤報 | 類型錯誤 | 未標註警示 |
|---|---|---|---|---|---|
| data2（事故合輯） | 7 | 3 | 0 | 0 | 0 |
| data7（1 分鐘正常車流） | 0 | — | 0 | 0 | 0 |
| v010（鹿，手持） | 1 | 1 | 0 | 0 | 0 |
| v011（狗，行車記錄器） | 3 | 3 | 0 | 0 | 0 |
| Ghahremannezhad (2022) 資料集，29 支 | 影片層級 | 8/29（28%） | — | — | — |

data2 漏抓：3 起遠處機車翻車（偵測器幾乎沒看到騎士）、1 起朝鏡頭方向的慢速急停。詳細見 `docs/report/04_results.md`。尚未評分：3 支救護車影片、18 段惡劣天候片段（還沒有標註）。

- **已完成**
  - **輸入**：7 支影片（6 支網路事故影片＋1 支自錄路口影片）。
  - **偵測與追蹤**：YOLO11 搭配 BoT-SORT，框選汽車、卡車、公車、機車、行人、動物並持續追蹤同一 ID；車輛被燈柱遮擋時以虛線補框。
  - **推理（第一版）**：依軌跡判斷急煞、事故、機車倒地、路面掉落物。
  - **警示（第一版）**：文字疊加在影片上（英文或中文），分「注意」與「危險」兩級，並標示方位。
  - **測試結果**：
    - Data_2（事故合輯，人工標註 6 起）：抓到 2 起（撞樹、卡車掉落物），3 段「不該警示」區間 0 誤報，未標註的警示由 9 則降到 1 則（撞樹後倒在路上的樹）。漏抓的 3 起機車翻車是偵測器沒抓到遠處／被遮的機車；1 起急停是車朝鏡頭減速，速度估計看不出來。
    - Data_7（1 分鐘正常車流）：掉落物誤報由 5 則降到 0。
    - 動物影片：v010 奈良鹿 8 則動物警示（鹿被認成牛／狗／羊）、v011 狗過斑馬線 3 則全對。
    - 詳細數字與漏抓原因：[docs/progress-2026-12-15.md](docs/progress-2026-12-15.md)。
- **進行中**
  - **即時串流／即時運行**：`src/realtime.py` 已可接攝影機與 RTSP 串流，逐幀偵測並即時發出警示（含 webhook 推送）；在 CPU 上每秒 6–10 幀、延遲約 0.1–0.2 秒。GPU 版程式已完成但尚未在顯示卡上實測；掉落物偵測尚未即時化。
  - **救護車／緊急車輛**：偵測車頂紅藍燈閃爍並回報來向；分類器驗證集（329 張）召回 84%、誤判 1.7%。閃爍燈只用合成畫面測過（偵測與方向正確，穩定紅燈對照組無誤判）。
  - **動物**：可辨識狗、貓、牛等；公開照片 8 張中 6 張觸發警示，1 隻貓被判成狗。尚需真實道路影片驗證。
  - **網頁介面**：監看台與駕駛端（手機）已可接即時分析，駕駛端會念出警示（英文或中文）並震動；尚未在實際路口連續運行測試。
- **規劃中**
  - 推播給駕駛：目前駕駛端需開著網頁；背景推播（App 或 Web Push）與實體路側看板尚未串接。

## 已知限制
- 偵測器為 COCO 預訓練模型，對倒地騎士、雨天或夜間的遠處機車辨識不佳，需用自有影片微調。
- 緊急車輛分類器的訓練照片多為歐美／印度車輛，在台灣路口會把彩繪廣告的公車、貨車誤判成緊急車輛，因此預設只依「閃爍警示燈」發警示；分類器也分不出救護車、消防車與警車。
- 動物警示目前不分路面與人行道。
- 規則門檻由少數影片調整，有過擬合風險，需要更多標註資料驗證。
- 即時模式：
  - 掉落物偵測與路口結構學習（燈柱、號誌臂）只在離線模式，即時模式下被燈柱切到的車框較容易誤判急煞。
  - 急煞類警示需確認 1.5 秒，約延遲 1.7 秒。
  - 每秒少於 3 幀時，閃爍警示燈可能抓不到。
- 畫面凍結過濾會把影片剪輯中的定格與慢動作也當成卡頓，該段時間內不發急煞警示；現場攝影機不受影響。

<!-- team-activity:start -->
## 自動組員更新紀錄

最近上傳者：MING10891113；時間：2026-12-15 15:06:53 +08:00。

[每次上傳的帳號、時間、提交與檔案差異](docs/team-activity/README.md)

| 時間（Asia/Taipei） | 上傳帳號 | 變更摘要 |
|---|---|---|
| 2026-12-15 15:06:53 +08:00 | MING10891113 | [reason: ignore box merges and re-acquired tracks in the deceleration rule；reason: fewer fallen-object false alarms (animals, slow camera drift, start of a shot)；emergency lights: only score whole boxes, not ones cut by the frame edge；docs: record team upload 49478330285；docs: record team upload 49478334018；docs: record team upload 49478338509；emergency vehicles: no HARD_DECEL for a vehicle arriving with its lights blinking；docs: record team upload 49482640513；testset3: draft labels, realtime scores, w01 re-cut, w03 excluded；docs: record team upload 49483220102；checklist: Dec 15 status (PRs #23-#25, round-3 draft labels, demo on the desktop)；checklist: laptop speed from the Dec 13 measurement；docs: record team upload 49483296827；docs: record team upload 49483315530；Merge remote-tracking branch 'origin/ming/report-drafts' into ming/preview-all；Merge remote-tracking branch 'origin/ming/false-alarms' into ming/preview-all；Merge remote-tracking branch 'origin/ming/weather-real' into ming/preview-all；Merge remote-tracking branch 'origin/ming/checklist-dec14' into ming/preview-all；Merge remote-tracking branch 'origin/ming/amb06-contact' into ming/preview-all；Merge remote-tracking branch 'origin/ming/simultaneous-stops' into ming/preview-all；Merge remote-tracking branch 'origin/ming/track-noise' into ming/preview-all；Merge remote-tracking branch 'origin/ming/fo-animals' into ming/preview-all；Merge remote-tracking branch 'origin/ming/ev-edge' into ming/preview-all](docs/team-activity/pushes/49485080996.md) |
| 2026-12-15 14:55:00 +08:00 | MING10891113 | [checklist: laptop speed from the Dec 13 measurement](docs/team-activity/pushes/49483315530.md) |
| 2026-12-15 14:54:52 +08:00 | MING10891113 | [checklist: Dec 15 status (PRs #23-#25, round-3 draft labels, demo on the desktop)](docs/team-activity/pushes/49483296827.md) |
| 2026-12-15 14:54:19 +08:00 | MING10891113 | [testset3: draft labels, realtime scores, w01 re-cut, w03 excluded](docs/team-activity/pushes/49483220102.md) |
| 2026-12-15 14:50:19 +08:00 | MING10891113 | [emergency vehicles: no HARD_DECEL for a vehicle arriving with its lights blinking](docs/team-activity/pushes/49482640513.md) |
| 2026-12-15 14:19:58 +08:00 | MING10891113 | [reason: fewer fallen-object false alarms (animals, slow camera drift, start of a shot)](docs/team-activity/pushes/49478334018.md) |
| 2026-12-15 14:19:57 +08:00 | MING10891113 | [reason: ignore box merges and re-acquired tracks in the deceleration rule](docs/team-activity/pushes/49478330285.md) |
| 2026-12-15 12:32:35 +08:00 | MING10891113 | [reason: struck-by needs the other road user to cross this one's path](docs/team-activity/pushes/49463866545.md) |
| 2026-12-15 09:55:20 +08:00 | MING10891113 | [checklist：加上 PR #21、#22（amb06 事故、w07_01 同時急停）](docs/team-activity/pushes/49442375128.md) |
| 2026-12-15 09:55:01 +08:00 | MING10891113 | [兩台以上互不接觸的車在同一瞬間「急停」不報事故（畫面跳格）](docs/team-activity/pushes/49442328658.md) |
| 2026-12-15 09:47:30 +08:00 | MING10891113 | [事故判斷：撞擊常發生在停下之前，往前 1 秒找移動中的接觸對象（amb06 急煞 → 事故）](docs/team-activity/pushes/49441266300.md) |
| 2026-12-15 00:31:01 +08:00 | MING10891113 | [checklist：更新 12/14 進度（PR #16–#19）與新待辦](docs/team-activity/pushes/49335736065.md) |
| 2026-12-15 00:29:52 +08:00 | MING10891113 | [真實惡劣天候片段測試＋第 3 輪測資登記（18 段天候、3 支救護車）](docs/team-activity/pushes/49335469703.md) |
| 2026-12-15 00:10:50 +08:00 | MING10891113 | [機車倒地規則：行人要騎在機車／自行車上才算騎士，圍觀行人不再觸發 MOTO_CRASH](docs/team-activity/pushes/49331327912.md) |
| 2026-12-14 23:44:10 +08:00 | MING10891113 | [報告第 1、2、5、6 章初稿與參考文獻；README 加評分總表](docs/team-activity/pushes/49325528254.md) |
| 2026-12-14 23:42:07 +08:00 | MING10891113 | [讀不到的影片（AV1 等）直接報錯並給轉檔指令，不再顯示 0 則警示](docs/team-activity/pushes/49325079845.md) |
| 2026-12-14 22:37:20 +08:00 | ccalice07 | [論文資料集對照結果：本系統影片層級 8/29（28%）](docs/team-activity/pushes/49311125863.md) |
| 2026-12-14 11:21:49 +08:00 | ccalice07 | [報告第 3、4 章初稿（docs/report/）](docs/team-activity/pushes/49204803634.md) |
| 2026-12-14 10:54:05 +08:00 | ccalice07 | [新增 Colab 筆記本：在 Ghahremannezhad (2022) 公開資料集上跑我們的系統（論文對照）](docs/team-activity/pushes/49201558007.md) |
| 2026-12-14 10:52:35 +08:00 | ccalice07 | [即時模式：從串流學固定結構（電線桿、號誌臂）；畫面完全相同也算凍結 → Data_7 急煞誤報 2 → 0；Merge branch 'main' of https://github.com/MING10891113/smartintelligence-traffic-](docs/team-activity/pushes/49201391367.md) |
| 2026-12-14 10:39:50 +08:00 | ccalice07 | [checklist：更新 12/12 進度，新增救護車測試發現的待辦；docs: record team upload 48954505148；YOLO 前的影像前處理：雨天、夜間、車燈眩光、壓縮失真、模糊（--enhance）；docs: record team upload 48962502604；新增雜訊步驟 noise，測試雜訊強度改為高斯變異數 0.002、0.005、0.010；docs: record team upload 48964230283；重跑確認：加入 noise 後，Data_2、Data_7 開 --enhance auto 的警示與不開完全相同；docs: record team upload 48975830456；新增 split_clips.py：把合輯影片依換鏡頭切成一段一段；docs: record team upload 48984747392；Merge remote-tracking branch 'origin/ming/checklist-dec12'；Merge remote-tracking branch 'origin/ming/split-clips'；Merge remote-tracking branch 'origin/ming/image-enhance'；checklist：更新 GPU 實測項目說明（合併 MING 分支後）](docs/team-activity/pushes/49199945556.md) |
| 2026-12-14 10:30:41 +08:00 | ccalice07 | [Colab T4 GPU 實驗結果：大模型與切塊放大都沒有提升召回；即時速度](docs/team-activity/pushes/49198912822.md) |
| 2026-12-13 23:25:55 +08:00 | ccalice07 | [Colab 筆記本：結果存雲端硬碟、中斷後從斷掉的那組接著跑、顯示偵測進度](docs/team-activity/pushes/49127630688.md) |
| 2026-12-13 21:47:40 +08:00 | ccalice07 | [Colab 筆記本：GITHUB_TOKEN 或 GH_TOKEN 都可；fine-grained token 時提示改用 classic](docs/team-activity/pushes/49117415684.md) |
| 2026-12-13 21:40:56 +08:00 | ccalice07 | [Colab 說明：改用 classic token（fine-grained 讀不到別人帳號底下的協作專案）](docs/team-activity/pushes/49116745084.md) |
| 2026-12-13 21:22:05 +08:00 | ccalice07 | [新增 Colab 筆記本：一鍵跑 GPU 實驗（yolo11m 基準、yolo11x、切塊放大）與速度測試](docs/team-activity/pushes/49114840502.md) |
| 2026-12-12 12:02:50 +08:00 | xym0116 | [複查 data7、v010、v011 標註](docs/team-activity/pushes/48928511610.md) |
| 2026-12-12 11:59:54 +08:00 | xym0116 | [複查fix v011：修正狗的數量、位置與行人方向](docs/team-activity/pushes/48928218993.md) |
| 2026-12-12 01:34:07 +08:00 | ccalice07 | [GPU 工作改在 Google Colab：新增 docs/colab.md，更新計畫、進度文件、checklist](docs/team-activity/pushes/48837701069.md) |
| 2026-12-12 01:27:39 +08:00 | ccalice07 | [reason.py：遮擋判斷改用 by_frame.get，避免即時模式的 by_frame 對已清除的幀插入空項目](docs/team-activity/pushes/48836485017.md) |
| 2026-12-12 01:21:39 +08:00 | ccalice07 | [消融實驗：REASON_ABLATE 可逐項關閉本週的改良；scripts/ablation.py 產生對照表（執行中）；docs: record team upload 48831519874；消融實驗結果與 D（停在車道中）的結論寫入進度文件；Merge branch 'claude/ablation' of https://github.com/MING10891113/smartintelligence-traffic- into claude/ablation；Merge branch 'claude/ablation'](docs/team-activity/pushes/48835360946.md) |
| 2026-12-12 00:59:36 +08:00 | ccalice07 | [動物仍在畫面中時每 4 秒再警示一次：v011 召回 2/3 → 3/3](docs/team-activity/pushes/48831185866.md) |
| 2026-12-11 23:31:41 +08:00 | ccalice07 | [（驗證中）遠處騎士：切塊放大偵測 --tile-top、追蹤器 botsort_far；遮擋截斷與動物附近的掉落物防誤報；docs: record team upload 48754024462；v010 類型錯誤 3 → 0：遮擋造成的框截斷不算急煞；鏡頭晃動時暫停掉落物判斷；Merge branch 'claude/far-riders'](docs/team-activity/pushes/48814544762.md) |
| 2026-12-11 18:09:52 +08:00 | ccalice07 | [ci: show the latest 100 upload records in README；docs: record team upload 48760658150；Merge pull request #12 from MING10891113/ci/readme-100-records](docs/team-activity/pushes/48761004152.md) |
| 2026-12-11 18:07:39 +08:00 | ccalice07 | [ci: show the latest 100 upload records in README](docs/team-activity/pushes/48760658150.md) |
| 2026-12-11 17:21:37 +08:00 | ccalice07 | [修正 Python 3.13 連臺北市監視器失敗（CERTIFICATE_VERIFY_FAILED: Missing Subject Key Identifier）；資料夾改名：data/Thrid-Person View → data/third_person；補齊 events.csv（data2、data7、v010、v011）並產生 eval/gt；評分改為比對事件類型；進度文件：補上類型相符的評分表、標註與分支合併狀態；Merge branch 'main' of https://github.com/MING10891113/smartintelligence-traffic-](docs/team-activity/pushes/48753333153.md) |
| 2026-12-11 17:10:09 +08:00 | ccalice07 | [事故召回：修正撞樹漏抓；掉落物加 1 秒確認；12/15 進度報告、更新各影片結果與 README 進度、時程；Merge branch 'claude/accident-recall'](docs/team-activity/pushes/48751523095.md) |
| 2026-12-10 14:45:44 +08:00 | ccalice07 | [掉落物誤報修正（驗證中）：比對 3–20 秒前的中位數背景，並避開仍貼著移動車輛的候選；Merge branch 'claude/fallen-object-fp'；Data_2、Data_7 事件輸出；掉落物修正前後對照](docs/team-activity/pushes/48489978860.md) |
| 2026-12-09 10:18:58 +08:00 | ccalice07 | [videos.csv：補上 data2、data7、v010、v011 的鏡頭類型、長度、天氣與光線](docs/team-activity/pushes/48212062750.md) |
| 2026-12-01 15:18:36 +08:00 | AkmalAgzamov1 | [One-click bat files: setup, demo, update; existing ones use .venv；docs: record team upload 46597218365；Merge pull request #11 from MING10891113/akmal/one-click-bats](docs/team-activity/pushes/46597296564.md) |
| 2026-12-01 15:18:00 +08:00 | AkmalAgzamov1 | [One-click bat files: setup, demo, update; existing ones use .venv](docs/team-activity/pushes/46597218365.md) |
| 2026-12-01 15:05:09 +08:00 | AkmalAgzamov1 | [Driver screen warning beep; replay and video picker on the console；docs: record team upload 46595365321；Merge pull request #10 from MING10891113/akmal/beep-replay-picker](docs/team-activity/pushes/46595505884.md) |
| 2026-12-01 15:04:05 +08:00 | AkmalAgzamov1 | [Driver screen warning beep; replay and video picker on the console](docs/team-activity/pushes/46595365321.md) |
| 2026-12-01 14:57:27 +08:00 | AkmalAgzamov1 | [Update videodataset link；docs: record team upload 46593689775；Merge pull request #8 from MING10891113/MING10891113-patch-1](docs/team-activity/pushes/46594478803.md) |
| 2026-12-01 14:51:21 +08:00 | MING10891113 | [Update videodataset link](docs/team-activity/pushes/46593689775.md) |
| 2026-12-01 14:03:46 +08:00 | AkmalAgzamov1 | [幀率太低時警告：急煞與事故規則需要每秒 8 張以上；docs: record team upload 46583878577；合併 main 到 ming/low-fps-warning：上傳紀錄衝突兩邊都保留；docs: record team upload 46587482987；Merge pull request #7 from MING10891113/ming/low-fps-warning](docs/team-activity/pushes/46587556308.md) |
| 2026-12-01 14:03:09 +08:00 | AkmalAgzamov1 | [螢幕擷取自動裁掉影片周圍的黑邊與視窗邊框；docs: record team upload 46581394059；Merge pull request #6 from MING10891113/ming/screen-trim-letterbox；docs: record team upload 46585305953；合併 main 到 ming/low-fps-warning：上傳紀錄衝突兩邊都保留](docs/team-activity/pushes/46587482987.md) |
| 2026-12-01 13:45:35 +08:00 | AkmalAgzamov1 | [螢幕擷取自動裁掉影片周圍的黑邊與視窗邊框；docs: record team upload 46581394059；Merge pull request #6 from MING10891113/ming/screen-trim-letterbox](docs/team-activity/pushes/46585305953.md) |
| 2026-12-01 13:33:57 +08:00 | MING10891113 | [幀率太低時警告：急煞與事故規則需要每秒 8 張以上](docs/team-activity/pushes/46583878577.md) |
| 2026-12-01 13:13:40 +08:00 | MING10891113 | [螢幕擷取自動裁掉影片周圍的黑邊與視窗邊框](docs/team-activity/pushes/46581394059.md) |
| 2026-12-01 13:06:14 +08:00 | ccalice07 | [新增動物測試影片 v010、v011](docs/team-activity/pushes/46580512634.md) |
| 2026-12-01 11:55:29 +08:00 | ccalice07 | [videos.py：Python 讀不到 Windows 憑證時（如 MSYS2），改用 PowerShell 匯出系統憑證](docs/team-activity/pushes/46572025115.md) |
| 2026-12-01 11:52:23 +08:00 | ccalice07 | [videos.py：Windows 上自動信任系統與 Git 內附的憑證，修正 MSYS2 等 Python 出現 CERTIFICATE_VERIFY_FAILED](docs/team-activity/pushes/46571660175.md) |
| 2026-12-01 11:49:27 +08:00 | AkmalAgzamov1 | [docs: show the English README on the main page as a collapsible section；docs: record team upload 46571018661；Merge pull request #4 from MING10891113/akmal/readme-english-section](docs/team-activity/pushes/46571307005.md) |
| 2026-12-01 11:46:59 +08:00 | AkmalAgzamov1 | [docs: show the English README on the main page as a collapsible section](docs/team-activity/pushes/46571018661.md) |
| 2026-12-01 11:45:28 +08:00 | MING10891113 | [README: driver screen speaks English or Chinese](docs/team-activity/pushes/46570836828.md) |
| 2026-12-01 11:45:18 +08:00 | MING10891113 | [English alerts and web pages by default (--lang en&#124;zh)；Merge main (README split into Chinese and English) and carry the language notes into README.en.md](docs/team-activity/pushes/46570816186.md) |
| 2026-12-01 11:42:23 +08:00 | AkmalAgzamov1 | [docs: README in Chinese only, add English README with language buttons；docs: record team upload 46570370643；Merge pull request #2 from MING10891113/akmal/readme-zh-en](docs/team-activity/pushes/46570463887.md) |
| 2026-12-01 11:41:35 +08:00 | AkmalAgzamov1 | [docs: README in Chinese only, add English README with language buttons](docs/team-activity/pushes/46570370643.md) |
| 2026-12-01 11:36:35 +08:00 | ccalice07 | [動物測試：奈良鹿（v010）與狗過斑馬線（v011）的事件輸出與截圖](docs/team-activity/pushes/46569772634.md) |
| 2026-12-01 11:28:32 +08:00 | AkmalAgzamov1 | [docs: add weekly checklist and final date (Dec 22) to plan；docs: record team upload 46568071449；Merge pull request #1 from MING10891113/akmal/weekly-checklist](docs/team-activity/pushes/46568781407.md) |
| 2026-12-01 11:22:44 +08:00 | AkmalAgzamov1 | [docs: add weekly checklist and final date (Dec 22) to plan](docs/team-activity/pushes/46568071449.md) |
| 2026-12-01 11:09:59 +08:00 | MING10891113 | [Console: stop the video overlapping other panels on narrow or short windows；Merge branch 'main' of https://github.com/MING10891113/smartintelligence-traffic-](docs/team-activity/pushes/46566495471.md) |
| 2026-12-01 11:00:25 +08:00 | MING10891113 | [Use mss.MSS when available (mss.mss is deprecated in newer mss)；Merge branch 'main' of https://github.com/MING10891113/smartintelligence-traffic-](docs/team-activity/pushes/46565313143.md) |
| 2026-12-01 10:58:14 +08:00 | MING10891113 | [Show progress while starting, and a countdown before screen selection](docs/team-activity/pushes/46565045274.md) |
| 2026-12-01 10:30:54 +08:00 | MING10891113 | [docs: add group project document from Google Docs；docs: record team upload 45140720873；Add video annotation format, templates and helper scripts；docs: record team upload 45341181645；Merge docs/add-project-doc: annotation format, templates and helper scripts；Move dataset videos to the cloud (GitHub Release) with scripts/videos.py](docs/team-activity/pushes/46561652925.md) |
| 2026-12-01 09:08:25 +08:00 | MING10891113 | [Add web console and driver screen for live analysis](docs/team-activity/pushes/46550918341.md) |
| 2026-12-01 00:07:45 +08:00 | MING10891113 | [即時模式新增夜間模式：依時間自動啟用，降低偵測與追蹤門檻並提高解析度](docs/team-activity/pushes/46458258104.md) |
| 2026-11-30 23:46:02 +08:00 | MING10891113 | [即時視窗可用 q/Q/Esc 或關閉按鈕結束（避免中文輸入法、大寫鎖定時按 q 無效）](docs/team-activity/pushes/46454092349.md) |
| 2026-11-30 23:25:04 +08:00 | MING10891113 | [即時模式新增螢幕擷取來源（screen:select / screen:x,y,w,h）](docs/team-activity/pushes/46450068498.md) |
| 2026-11-30 23:14:12 +08:00 | MING10891113 | [即時模式支援臺北市交通監視器（taipei:&lt;編號&gt;），並修正 HLS 串流只剩每秒 1–2 幀](docs/team-activity/pushes/46447949943.md) |
| 2026-11-30 22:40:21 +08:00 | MING10891113 | [新增 Windows 筆電即時模式腳本與速度測試](docs/team-activity/pushes/46441563922.md) |
| 2026-11-30 21:23:09 +08:00 | ccalice07 | [docs: add plan.md with roles, structure cleanup and timeline (draft)](docs/team-activity/pushes/46427852695.md) |
| 2026-11-25 09:57:09 +08:00 | MING10891113 | [新增第三人稱視角影片 Data_2、Data_7，.gitignore 開放該資料夾 mp4](docs/team-activity/pushes/45529447594.md) |
| 2026-11-24 14:51:47 +08:00 | MING10891113 | [新增即時串流模式（src/realtime.py），支援 GPU、斷線重連與 webhook 推送](docs/team-activity/pushes/45343609837.md) |
| 2026-11-24 14:32:14 +08:00 | ccalice07 | [Add video annotation format, templates and helper scripts](docs/team-activity/pushes/45341181645.md) |
| 2026-11-24 12:55:03 +08:00 | MING10891113 | [新增一鍵執行腳本、成果截圖與簡報講稿，README 進度依簡報分類](docs/team-activity/pushes/45329662014.md) |
| 2026-11-23 16:41:53 +08:00 | ccalice07 | [docs: add group project document from Google Docs](docs/team-activity/pushes/45140720873.md) |
| 2026-11-17 14:40:45 +08:00 | ccalice07 | [ci: add automatic team upload records](docs/team-activity/pushes/44032990447.md) |
<!-- team-activity:end -->
