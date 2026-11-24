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

> 影片不納入版控（見 `.gitignore`），請放在 `data/`。YOLO 預訓練權重第一次執行時會自動下載。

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
    - 正常車流影片：誤報由 38 降到 4。
- **進行中**
  - **救護車／緊急車輛**：偵測車頂紅藍燈閃爍並回報來向；分類器驗證集（329 張）召回 84%、誤判 1.7%。閃爍燈只用合成畫面測過（偵測與方向正確，穩定紅燈對照組無誤判）。
  - **動物**：可辨識狗、貓、牛等；公開照片 8 張中 6 張觸發警示，1 隻貓被判成狗。尚需真實道路影片驗證。
- **規劃中**
  - 語音警示。
  - 即時運行（目前 CPU 離線處理，每幀約 1.6–2 秒）。

**English**
- **Done**
  - **Input**: 7 videos (6 online crash videos + 1 self-recorded intersection video).
  - **Detection & Tracking**: YOLO11 with BoT-SORT tracks cars, trucks, buses, scooters, pedestrians and animals with persistent IDs; vehicles hidden behind poles keep a dashed, interpolated box.
  - **Reasoning (first version)**: Trajectory rules detect hard braking, collisions, scooter crashes and fallen objects.
  - **Alerts (first version)**: Text overlays in two levels (Caution / Danger) with direction.
  - **Results**:
    - Crash compilation (6 labelled events): 2 detected (tree collision, truck cargo spill); false alarms in labelled windows reduced from 2 to 0.
    - Normal-traffic video: false alarms reduced from 38 to 4.
- **In progress**
  - **Ambulance / emergency vehicles**: detects flashing red/blue roof lights and reports the direction; classifier validation (329 images) 84% recall, 1.7% false alarms. Flashing lights tested on synthetic footage only (correct detection and direction; a steady red light was ignored).
  - **Animals**: recognizes dogs, cats, cows and more; 6 of 8 public photos alerted, one cat was labelled as a dog. Real road footage still needed.
- **Planned**
  - Voice alerts.
  - Real-time operation (currently offline on CPU, about 1.6–2 s per frame).

## 已知限制
- 偵測器為 COCO 預訓練模型，對倒地騎士、雨天或夜間的遠處機車辨識不佳，需用自有影片微調。
- 緊急車輛分類器的訓練照片多為歐美／印度車輛，在台灣路口會把彩繪廣告的公車、貨車誤判成緊急車輛，因此預設只依「閃爍警示燈」發警示；分類器也分不出救護車、消防車與警車。
- 動物警示目前不分路面與人行道。
- 規則門檻由少數影片調整，有過擬合風險，需要更多標註資料驗證。
- 只處理已錄好的影片，尚未接即時串流。

<!-- team-activity:start -->
## 自動組員更新紀錄

最近上傳者：MING10891113；時間：2026-11-24 12:55:03 +08:00。

[每次上傳的帳號、時間、提交與檔案差異](docs/team-activity/README.md)

| 時間（Asia/Taipei） | 上傳帳號 | 變更摘要 |
|---|---|---|
| 2026-11-24 12:55:03 +08:00 | MING10891113 | [新增一鍵執行腳本、成果截圖與簡報講稿，README 進度依簡報分類](docs/team-activity/pushes/45329662014.md) |
| 2026-11-17 14:40:45 +08:00 | ccalice07 | [ci: add automatic team upload records](docs/team-activity/pushes/44032990447.md) |
<!-- team-activity:end -->
