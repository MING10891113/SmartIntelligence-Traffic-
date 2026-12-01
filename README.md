# Intelligent Traffic Video Analytics（智慧交通影像分析）

偵測路口影片中的車輛、行人與動物，用規則式情境推理判斷事故、掉落物、緊急車輛接近等狀況，並在影片上疊加中文警示。

## 系統設計

兩段式流程：先跑一次較慢的 AI 偵測、存下每幀軌跡，之後所有判斷都只讀這份紀錄，改規則重跑只要幾分鐘。

```mermaid
flowchart LR
    V[影片<br/>路口監視器／行車記錄器] --> D["① 偵測與追蹤<br/>src/detect_track.py<br/>YOLO11 + BoT-SORT"]
    D --> T[(tracks.jsonl<br/>每幀軌跡)]
    T --> R["② 推理<br/>src/reason.py<br/>軌跡整理＋事件規則"]
    V --> R
    R --> A[警示影片<br/>中文文字＋方位]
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
| `src/reason.py` | 軌跡整理、場景理解、事件規則與中文警示疊加 |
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

## 即時模式 Real-time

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

其他寫法：`screen`（整個主螢幕）、`screen:2`（第 2 個螢幕）；`--screen-fps` 設定每秒擷取張數，預設 15。

### 夜間模式（`--night auto|on|off`）
夜間監視器會自動拉高增益，畫面並不比較暗，但車輛只剩車頭燈光團，偵測信心多半只有 0.08–0.2，日間設定（信心 0.25 才開始追蹤）會完全追不到。
- `auto`（預設）：直播來源（攝影機、串流、螢幕擷取）依電腦時間在 18:00–06:00 自動啟用；影片檔維持日間設定。時段可用 `--night-hours 18-6` 調整。
- 夜間設定：偵測信心 0.08、解析度至少 960、追蹤門檻 0.10（`configs/botsort_night.yaml`）；同一物體出現 3 次才畫框，避免閃爍的誤框；車頭燈眩光造成的短暫消失不當成撞擊遮蔽。
- 實測（臺北民權東路／敦化北路口夜間錄影，yolo11s）：穩定追蹤物體由 8 個增加到 11 個。解析度與門檻要一起調整才有效，只調其中一項幾乎沒有差別。
- 限制：開大燈的機車、遠景鏡頭仍常漏抓；根本改善需要用夜間路口影像微調模型，或提高來源畫質（放大播放器、選最高畫質、直接接原始串流）。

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
- **駕駛端**（給手機）：平常顯示綠色「前方路況正常」；有警示時換成三角警告標誌、來向羅盤與說明，危險級警示停留 20 秒、注意級 12 秒。按「開啟語音提醒」後用中文念出警示，危險級會震動，並保持螢幕常亮。
- **手機連線**：加上 `--web-lan`，終端機會印出 `http://<筆電 IP>:8080/driver`，手機和筆電連同一個 Wi-Fi 即可開啟。Windows 第一次會跳出防火牆詢問，請允許「私人網路」。
- 不需安裝其他套件（Python 標準函式庫 HTTP 伺服器；畫面用 MJPEG、事件用 Server-Sent Events）。斷線時頁面會自動重連。
- `--web-hold`：影片結束後網頁不關，方便展示；按 Ctrl+C 結束。`--web-port` 可換埠號。
- 螢幕擷取時請讓瀏覽器**不要蓋住被框選的影片**（例如 Win+← / Win+→ 左右分割），否則會分析到監看台自己的畫面。
- 限制：手機瀏覽器在背景或螢幕關閉時收不到警示；語音需手機有中文語音。

### 測試結果（CPU，2 核心）

| 測試 | 結果 |
|---|---|
| 速度：yolo11n／yolo11s，640 | 每秒 10.4／5.9 幀；延遲中位數 97／175 ms |
| 正常車流（自錄路口 48–72 秒） | 0 誤報；閃爍警示燈車輛偵測到，方向正確 |
| 事故合輯 4–18 秒（撞樹） | 撞樹事故偵測到（延遲 1.7 秒） |
| 動物照片 8 張 | 6 張觸發警示，類別全對 |
| 網路串流中斷 7 秒 | 自動重連，同一台救護車不重複警示，webhook 正常收到 |

GPU 速度尚未實測（這次的開發環境沒有 GPU），請在有顯示卡的電腦上執行，結束時印出的 `fps`、`latency_ms` 就是實測值。

## 成果截圖

| 事故（撞樹）＋碎片 | 卡車掉落物 |
|---|---|
| ![事故](docs/images/accident_tree.jpg) | ![掉落物](docs/images/fallen_cargo.jpg) |
| **緊急車輛（警示燈閃爍）＋遮擋補框（虛線）** | **動物闖入** |
| ![緊急車輛](docs/images/emergency_occlusion.jpg) | ![動物](docs/images/animal.jpg) |

> 緊急車輛畫面為自錄路口影片加上合成閃爍燈的測試片段；動物畫面為 COCO 公開照片。

## 目前進度 Current Progress

**中文**
- **已完成**
  - **輸入**：7 支影片（6 支網路事故影片＋1 支自錄路口影片）。
  - **偵測與追蹤**：YOLO11 搭配 BoT-SORT，框選汽車、卡車、公車、機車、行人、動物並持續追蹤同一 ID；車輛被燈柱遮擋時以虛線補框。
  - **推理（第一版）**：依軌跡判斷急煞、事故、機車倒地、路面掉落物。
  - **警示（第一版）**：中文文字疊加在影片上，分「注意」與「危險」兩級，並標示方位。
  - **測試結果**：
    - 事故合輯（人工標註 6 起）：抓到 2 起（撞樹、卡車掉落物），標註區間內的誤報由 2 降到 0。
    - 正常車流影片：誤報由 38 降到 3（影片本身卡頓造成的「急煞」誤報已排除）。
- **進行中**
  - **即時串流／即時運行**：`src/realtime.py` 已可接攝影機與 RTSP 串流，逐幀偵測並即時發出警示（含 webhook 推送）；在 CPU 上每秒 6–10 幀、延遲約 0.1–0.2 秒。GPU 版程式已完成但尚未在顯示卡上實測；掉落物偵測尚未即時化。
  - **救護車／緊急車輛**：偵測車頂紅藍燈閃爍並回報來向；分類器驗證集（329 張）召回 84%、誤判 1.7%。閃爍燈只用合成畫面測過（偵測與方向正確，穩定紅燈對照組無誤判）。
  - **動物**：可辨識狗、貓、牛等；公開照片 8 張中 6 張觸發警示，1 隻貓被判成狗。尚需真實道路影片驗證。
  - **網頁介面**：監看台與駕駛端（手機）已可接即時分析，駕駛端支援中文語音與震動；尚未在實際路口連續運行測試。
- **規劃中**
  - 推播給駕駛：目前駕駛端需開著網頁；背景推播（App 或 Web Push）與實體路側看板尚未串接。

**English**
- **Done**
  - **Input**: 7 videos (6 online crash videos + 1 self-recorded intersection video).
  - **Detection & Tracking**: YOLO11 with BoT-SORT tracks cars, trucks, buses, scooters, pedestrians and animals with persistent IDs; vehicles hidden behind poles keep a dashed, interpolated box.
  - **Reasoning (first version)**: Trajectory rules detect hard braking, collisions, scooter crashes and fallen objects.
  - **Alerts (first version)**: Text overlays in two levels (Caution / Danger) with direction.
  - **Results**:
    - Crash compilation (6 labelled events): 2 detected (tree collision, truck cargo spill); false alarms in labelled windows reduced from 2 to 0.
    - Normal-traffic video: false alarms reduced from 38 to 3 (a "hard braking" alarm caused by the video freezing is now filtered out).
- **In progress**
  - **Live streams / real-time**: `src/realtime.py` reads a camera or RTSP stream, detects frame by frame and raises alerts as they happen (with webhook push); 6–10 frames/s and about 0.1–0.2 s latency on CPU. The GPU path is written but not yet measured on a graphics card; fallen-object detection is not real-time yet.
  - **Ambulance / emergency vehicles**: detects flashing red/blue roof lights and reports the direction; classifier validation (329 images) 84% recall, 1.7% false alarms. Flashing lights tested on synthetic footage only (correct detection and direction; a steady red light was ignored).
  - **Animals**: recognizes dogs, cats, cows and more; 6 of 8 public photos alerted, one cat was labelled as a dog. Real road footage still needed.
  - **Web interface**: a control-room console and a driver screen (phone) connected to the live analysis; the driver screen speaks alerts in Mandarin and vibrates. Not yet run continuously at a real intersection.
- **Planned**
  - Pushing alerts to drivers: the driver screen must be open in the browser; background push (app or Web Push) and a physical roadside sign are not connected yet.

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

最近上傳者：ccalice07；時間：2026-12-01 11:36:35 +08:00。

[每次上傳的帳號、時間、提交與檔案差異](docs/team-activity/README.md)

| 時間（Asia/Taipei） | 上傳帳號 | 變更摘要 |
|---|---|---|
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
