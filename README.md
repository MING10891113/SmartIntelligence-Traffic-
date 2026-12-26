# AI-Based Road Hazard Detection and Early Warning from Fixed Traffic CCTV

Final project for **IN312 Introduction to Artificial Intelligence**, Yuan Ze University (IBPI).
Team: John (1133506), Alice (1133516), Morris (1133520), Akmal (1133571).

The system watches a fixed traffic camera and warns people when something dangerous happens on the road: a crash, a scooter fall, a sudden stop, cargo or debris left on the road, an animal in the lane, or an approaching emergency vehicle. Each alert says what happened, where it is in the view and, where it applies, the direction of travel. Alerts are drawn on the video, shown on a web console for a traffic control room, and sent to a phone page for drivers that beeps, reads the alert aloud and vibrates.

| | |
|---|---|
| **Report** (IEEE format) | [`docs/report/IN312_final_report.pdf`](docs/report/IN312_final_report.pdf) |
| **Slides** | [`docs/presentation/AI_Road_Hazard_Final_Presentation.pptx`](docs/presentation/AI_Road_Hazard_Final_Presentation.pptx) |
| **Reference paper** | H. Ghahremannezhad, H. Shi and C. Liu, "Real-time accident detection in traffic surveillance using deep learning," IEEE IST 2022 |
| **Chinese README** | [`docs/README.zh.md`](docs/README.zh.md) (development notes of the team) |

![Control-room console](docs/images/web_console.jpg)

---

## Contents

1. [How it works](#1-how-it-works)
2. [Results](#2-results)
3. [Repository layout](#3-repository-layout)
4. [Installation](#4-installation)
5. [Data](#5-data)
6. [Reproducing the results](#6-reproducing-the-results)
7. [Real-time mode and live demo](#7-real-time-mode-and-live-demo)
8. [Limitations](#8-limitations)
9. [Acknowledgements](#9-acknowledgements)

---

## 1. How it works

```mermaid
flowchart LR
    I["Input<br/>video file · USB / RTSP camera<br/>Taipei city CCTV · screen capture"] --> P["Pre-processing (optional)<br/>rain · noise · night · glare"]
    P --> D["Detection<br/>YOLO11, COCO-pretrained"]
    D --> T["Tracking<br/>BoT-SORT"]
    T --> C["Track post-processing<br/>stitching · truncation · freeze check"]
    C --> R["Rule-based reasoning<br/>8 hazard rules"]
    R --> A["Alerts<br/>video overlay · web console<br/>driver phone · webhook"]
    R --> E[("events.json")] --> S["Evaluation<br/>eval/eval_gt.py vs. hand labels"]
```

1. **Detect** — YOLO11 (Ultralytics, COCO-pretrained, not fine-tuned) finds cars, scooters, buses, trucks, bicycles, people and animals in every frame. Offline we use `yolo11m` at 1280 px with a low confidence threshold of 0.12, because distant scooters and vehicles in shadow are only found at low scores.
2. **Track** — BoT-SORT gives every object an ID and follows it across frames, so each object has a trajectory and a speed. Speed is measured in *box heights per second*, so near and far objects are comparable.
3. **Clean the tracks** — our own post-processing between the tracker and the rules:
   - *track stitching*: at the moment of a crash the tracker often gives the car a new ID; a new track that appears where the old one should be is joined back to it;
   - *truncation check*: a box cut by a pole, the frame edge or another road user is not treated as a stop;
   - *freeze check*: when a stream stalls, no braking alerts are raised.
4. **Reason** — eight rules decide whether a hazard is present:

| Event | Rule (`src/reason.py`) |
|---|---|
| Hard braking | speed falls below 30% of a peak (≥ 1.0) within 0.6 s and stays low for 1.5 s |
| Accident | hard braking while touching another road user, or while briefly hidden (impact, dust) |
| Scooter crash | the rider stops suddenly, or the box changes shape (falls over) while slowing |
| Fallen object | a fast and a slow background disagree, and the region passes a ten-step filter chain (shadows, scooter boxes and camera shake are rejected) |
| Animal on road | animal detected; *Danger* if a vehicle approaches; repeated every 4 s while in view |
| Emergency vehicle | at least 4 on–off changes of red or blue roof lights within 2 s; direction reported |
| Collision risk\* | time to collision from box growth below 1.2 s |
| Loss of control\* | width-to-height ratio of the vehicle ahead grows 1.5× within 0.6 s |

\* dashboard-camera mode only.

5. **Warn** — alerts have two levels (*Caution* / *Danger*) and are sent to the video overlay, the web console, the driver page and an optional webhook.

The system has two modes that share the same rule code (`src/reason.py`):

- **Offline** (`scripts/run_pipeline.py`): detection runs once and saves every track to `tracks.jsonl`; the rules then re-run on the saved tracks in minutes. All results in the report come from this mode.
- **Real-time** (`src/realtime.py`): a reader thread keeps only the newest frame, so latency stays constant, and the rules run every 0.5 s on the last 8 s of tracks.

## 2. Results

All numbers are from the report (Section IV) and the files in [`eval/results/`](eval/results/).

**Final system on our four labelled videos** (YOLO11m, 1280 px, every second frame):

| Video | Content | Recall | False alarms | Wrong-type alerts | Unlabelled alerts |
|---|---|---|---|---|---|
| Data_2 | roadside crash compilation (rain, sun, day, night) | 2/10 | 0 | 0 | 0 |
| Data_7 | one minute of normal traffic, Taipei | – (no events) | 0 | 0 | 0 |
| v010 | deer on a crossing (hand-held camera) | 1/1 | 0 | 0 | 0 |
| v011 | dogs crossing (camera in a car) | 3/3 | 0 | 0 | 0 |
| **Total** | | **6/14** | **0** | **0** | **0** |

*Recall*: a labelled event with an alert of the matching type in its time window. *False alarm*: an alert inside a window labelled "must stay quiet". Most misses on Data_2 are distant or night-time scooter crashes that the pretrained detector does not see at all.

**First version (1 Dec) vs. final system**:

| Measure | First | Final |
|---|---|---|
| Data_2 unlabelled alerts | 9 | 0 |
| Data_7 false alarms (fallen object, e.g. a bus shadow) | 5 | 0 |
| v010 wrong-type alerts | 3 | 0 |
| v011 recall | 2/3 | 3/3 |
| Data_7 false alarms, real-time mode (YOLO11n) | 2 | 0 |

**Ablation** ([`eval/results/ablation.md`](eval/results/ablation.md)): we switched off each of ten improvements one at a time on the same tracks; seven of them change the result on at least one video. For example, without track stitching the tree crash in Data_2 is missed.

**Reference paper's public dataset** ([`eval/results/paper/`](eval/results/paper/README.md)): run unchanged on the 29 clips of Ghahremannezhad et al., the system raises a crash-type alert on **8 of 29** clips. The clips have no per-second labels, so this is counted per clip and is not directly comparable with the paper's own figures. The short `.avi` clips (2.7–8.5 s, crash in the first seconds) leave our rules too little track history; this is the main weakness the comparison exposes.

**Speed**: on a 2-core laptop-class CPU, YOLO11n at 640 px runs at 10.4 frames/s (median latency 97 ms); on a Google Colab T4 GPU, YOLO11m at 1280 px runs at 16.1 frames/s ([`eval/results/colab_t4/`](eval/results/colab_t4/README.md)).

| Accident (car hits a tree) | Fallen tree left on the road | Animal on the road (v010) |
|---|---|---|
| ![Accident](docs/images/accident_tree.jpg) | ![Fallen tree](docs/images/fallen_tree.jpg) | ![Deer](docs/images/animal_nara_deer.jpg) |

## 3. Repository layout

```
src/
  detect_track.py      YOLO11 + BoT-SORT detection and tracking -> <name>_annotated.tracks.jsonl
  reason.py            track post-processing, the eight hazard rules, alert overlay -> events.json
  realtime.py          real-time mode: camera / RTSP / Taipei CCTV / screen input, live alerts
  web_server.py        web console (/) and driver page (/driver) for real-time mode
  enhance.py           optional image clean-up before detection (rain, noise, night, glare, blur)
scripts/
  run_pipeline.py      one command: detection + reasoning for a video (offline mode)
  ablation.py          switches improvements off one at a time and scores each run
  videos.py            downloads / uploads the dataset videos (GitHub Release)
  annotations_to_gt.py converts eval/annotations/*.csv into eval/gt/*.json
  split_clips.py       splits a compilation video at camera changes
  benchmark_realtime.py, eval_enhance.py, degrade.py, tracks_per_second.py, train_emergency_cls.py
  alert_receiver.py    example webhook receiver
  windows/             one-click .bat files (setup, demo, update, ...)
configs/               BoT-SORT settings (low-confidence, night)
models/emergency_cls.pt  our emergency-vehicle classifier (YOLO11s, fine-tuned)
web/                   console.html and driver.html
eval/
  annotations/         hand labels: videos.csv (video list), events.csv (one row per event)
  gt/                  ground-truth JSON generated from the labels
  eval_gt.py           scorer: recall, false alarms, wrong-type and unlabelled alerts
  results/             event outputs, ablation table, GPU and paper-dataset results
notebooks/             Google Colab notebooks (GPU experiments, reference-paper dataset)
docs/
  report/              final report (PDF, Word) and the scripts that build it
  presentation/        slides
  annotation-format.md labelling guide
  images/              screenshots
data/                  videos (not in Git; see Section 5)
outputs/               generated videos and tracks (not in Git)
```

## 4. Installation

Tested with Python 3.13 on Windows and Linux. A GPU is optional.

```bash
git clone https://github.com/MING10891113/SmartIntelligence-Traffic-.git
cd SmartIntelligence-Traffic-
pip install -r requirements.txt
```

The YOLO11 weights download automatically on the first run. For an NVIDIA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first; the code uses the GPU automatically.

On Windows, `scripts\windows\setup.bat` does all of this in a project-local `.venv` (and downloads the videos), and `scripts\windows\demo.bat` starts the live demo.

## 5. Data

**Our labelled videos.** The four videos are stored as assets of this repository's GitHub Release [`data-videos`](https://github.com/MING10891113/SmartIntelligence-Traffic-/releases/tag/data-videos). Download them into these paths:

| Video | Download | Save as |
|---|---|---|
| Data_2 (2:23) | [data2.mp4](https://github.com/MING10891113/SmartIntelligence-Traffic-/releases/download/data-videos/data2.mp4) | `data/third_person/Data_2.mp4` |
| Data_7 (1:00) | [data7.mp4](https://github.com/MING10891113/SmartIntelligence-Traffic-/releases/download/data-videos/data7.mp4) | `data/third_person/Data_7.mp4` |
| v010 (0:16) | [v010.mp4](https://github.com/MING10891113/SmartIntelligence-Traffic-/releases/download/data-videos/v010.mp4) | `data/v010_nara_deer.mp4` |
| v011 (0:20) | [v011.mp4](https://github.com/MING10891113/SmartIntelligence-Traffic-/releases/download/data-videos/v011.mp4) | `data/v011_dogs_crosswalk.mp4` |

With a GitHub sign-in (`gh auth login`, or a `GITHUB_TOKEN`), `python scripts/videos.py pull` downloads all of them to the right places and checks their SHA-256 hashes against `eval/annotations/videos.csv`. A copy of the team's video folder is also on [Google Drive](https://drive.google.com/drive/folders/1f7UJc97Yp2cnyJ62IwZjB3ccGoP46yFJ?usp=drive_link).

The videos were collected by the team for this course project and are used for research and teaching only.

**Labels.** `eval/annotations/events.csv` has one row per event (start, end, type, objects, position, direction), including `NO_ALERT` windows in which the system must stay quiet; `eval/annotations/videos.csv` lists the videos and who labelled and checked them. The format is described in [`docs/annotation-format.md`](docs/annotation-format.md). `scripts/annotations_to_gt.py` turns them into `eval/gt/<video>_gt.json`.

**Reference paper dataset.** The 29 clips of Ghahremannezhad et al. are linked from the authors' repository [hadi-ghnd/AccidentDetection](https://github.com/hadi-ghnd/AccidentDetection) (Google Drive). We ran them with [`notebooks/paper_comparison.ipynb`](notebooks/paper_comparison.ipynb) on Google Colab.

## 6. Reproducing the results

After downloading the videos (Section 5):

```bash
# 1) detection + reasoning for each labelled video (writes outputs/<name>/)
python scripts/run_pipeline.py data/third_person/Data_2.mp4
python scripts/run_pipeline.py data/third_person/Data_7.mp4
python scripts/run_pipeline.py data/v010_nara_deer.mp4
python scripts/run_pipeline.py data/v011_dogs_crosswalk.mp4 --camera dashcam

# 2) score against the hand labels (Table III of the report)
python eval/eval_gt.py --gt eval/gt/data2_gt.json --events outputs/Data_2/Data_2_alerts.events.json
python eval/eval_gt.py --gt eval/gt/data7_gt.json --events outputs/Data_7/Data_7_alerts.events.json
python eval/eval_gt.py --gt eval/gt/v010_gt.json  --events outputs/v010_nara_deer/v010_nara_deer_alerts.events.json
python eval/eval_gt.py --gt eval/gt/v011_gt.json  --events outputs/v011_dogs_crosswalk/v011_dogs_crosswalk_alerts.events.json

# 3) ablation study (Table V), re-using the tracks from step 1
python scripts/ablation.py --out eval/results/ablation.md
```

Each `eval_gt.py` run ends with a line such as `SUMMARY recall 2/10 false alarms in labelled windows 0 wrong-type alerts 0 unlabelled alerts 0`. Detection with `yolo11m` at 1280 px took about 25 minutes for the 2:23 Data_2 video on a 4-core CPU (a few minutes on a GPU); once the tracks exist, `--skip-detect` re-runs only the rules in seconds. Our own outputs are in `eval/results/` (`data2_events.json`, `data7_events.json`, ...).

- GPU experiments (larger detector, tiling, speed): [`notebooks/colab_gpu_experiments.ipynb`](notebooks/colab_gpu_experiments.ipynb), steps in [`docs/colab.md`](docs/colab.md).
- Reference-paper dataset: [`notebooks/paper_comparison.ipynb`](notebooks/paper_comparison.ipynb).
- Report and its figures: `docs/report/ieee/build.py` (see [`docs/report/ieee/README.md`](docs/report/ieee/README.md)).

## 7. Real-time mode and live demo

```bash
python src/realtime.py data/third_person/Data_2.mp4 --web --web-open --web-hold   # video file at camera speed
python src/realtime.py 0 --web --web-open                                          # webcam
python src/realtime.py taipei:138 --web --web-open                                 # Taipei city traffic camera 138
python src/realtime.py screen:select --web --web-open                              # any video playing on screen
```

The console opens at `http://localhost:8080/`; add `--web-lan` and a phone on the same Wi-Fi can open the driver page at `http://<computer IP>:8080/driver`. Other options: `--lang zh` for Chinese alerts, `--night auto|on|off` for night settings, `--enhance auto` for image clean-up, `--webhook <url>` to POST every alert as JSON.

| Console | Driver page |
|---|---|
| ![Console](docs/images/web_console.jpg) | ![Driver page](docs/images/web_driver.jpg) |

Taipei city camera streams are limited to 150 s per run, as on the city's own web page; long-term use needs the city's permission.

## 8. Limitations

- Four labelled videos with 14 events give wide uncertainty, and the thresholds were tuned on these same videos; the reference dataset (8/29) is our only held-out test.
- The detector is not fine-tuned: distant, occluded or fallen scooter riders are often missed, and deer are labelled "cow".
- A car stopping in the lane cannot be told apart from one waiting at a red light without knowing each camera's stop line.
- Image enhancement and flashing-light detection were verified on synthetic footage only.
- The fallen-object rule assumes a fixed camera; it pauses when the camera moves.

Next steps: fine-tune YOLO on Taiwanese footage (scooters, fallen riders, rain, night), add trajectory-conflict rules for near-misses as in the reference paper, mark stop lines per camera, and label more video.

## 9. Acknowledgements

We thank the course instructor for the guidance and Ghahremannezhad et al. for publishing their dataset. The system builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), BoT-SORT, OpenCV and PyTorch. Parts of the code and documentation were written with the help of an AI coding assistant (Claude); all results were produced by our code and checked by the team.

<details>
<summary>Team upload log (generated automatically on every push)</summary>

<!-- team-activity:start -->
## 自動組員更新紀錄

最近上傳者：xym0116；時間：2026-12-26 16:17:43 +08:00。

[每次上傳的帳號、時間、提交與檔案差異](docs/team-activity/README.md)

| 時間（Asia/Taipei） | 上傳帳號 | 變更摘要 |
|---|---|---|
| 2026-12-26 16:17:43 +08:00 | xym0116 | [期末報告改進：新增圖 2（撞樹車輛速度與軌跡接回，真實軌跡資料）、速度公式與程式一致、摘要 278→249 字、補上樣本內結果的限制、依 Crossref 修正 5 筆參考文獻頁碼、Table I 欄寬；docs: record team upload 51919793523；Merge remote-tracking branch 'origin/main' into claude/youthful-planck-pcxf48；README 改寫成英文正式版（給教授）：專案介紹、結果、程式結構、安裝、資料集下載、重現步驟；中文版移到 docs/README.zh.md；更新 eval/results/data2_events.json 為目前規則的結果（2/10 · 0 · 0 · 0，與報告一致）；Merge branch 'claude/youthful-planck-pcxf48' of https://github.com/MING10891113/SmartIntelligence-Traffic- into claude/youthful-planck-pcxf48](docs/team-activity/pushes/51920709394.md) |
| 2026-12-26 16:09:09 +08:00 | xym0116 | [期末報告改進：新增圖 2（撞樹車輛速度與軌跡接回，真實軌跡資料）、速度公式與程式一致、摘要 278→249 字、補上樣本內結果的限制、依 Crossref 修正 5 筆參考文獻頁碼、Table I 欄寬](docs/team-activity/pushes/51919793523.md) |
| 2026-12-20 00:08:09 +08:00 | ccalice07 | [Report: fill in affiliation (IBPI, Yuan Ze University), leave out city](docs/team-activity/pushes/50509051139.md) |
| 2026-12-19 00:29:38 +08:00 | ccalice07 | [Paper dataset v2 rerun: frame-check alerts, record warm-up effect](docs/team-activity/pushes/50338547693.md) |
| 2026-12-18 23:42:35 +08:00 | ccalice07 | [Recheck after the Data_2 review: fix leftover claims and notes](docs/team-activity/pushes/50329548752.md) |
| 2026-12-17 16:29:03 +08:00 | ccalice07 | [Report: rerun ablation with reviewed labels, replace ghost cargo figure](docs/team-activity/pushes/50010493917.md) |
| 2026-12-17 15:48:35 +08:00 | ccalice07 | [Report: update numbers after the Data_2 label review (2/10, total 6/14)](docs/team-activity/pushes/50004032805.md) |
| 2026-12-17 00:48:09 +08:00 | ccalice07 | [Review Data_2 labels: add 3 missed scooter crashes, fix cargo-fall and no-alert windows；Fallen-object warm-up and same-camera cut detection; paper notebook v2](docs/team-activity/pushes/49850761003.md) |
| 2026-12-16 18:16:53 +08:00 | ccalice07 | [期末報告英文完整版（IEEE A4 Word 範本，6 頁、39 篇參考文獻）與產生程式；4.5 節補上論文數字](docs/team-activity/pushes/49773092961.md) |
| 2026-12-16 11:14:26 +08:00 | xym0116 | [期末簡報第 12 頁：改良後數值為 0 的長條圖改成「前 → 後」數字，拿掉易誤解的連接線](docs/team-activity/pushes/49708305222.md) |
| 2026-12-16 10:51:25 +08:00 | xym0116 | [新增期末簡報初稿（20 頁，附中英文講稿）與說明](docs/team-activity/pushes/49705072874.md) |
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

</details>
