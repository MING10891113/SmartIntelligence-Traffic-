# Intelligent Traffic Video Analytics（智慧交通影像分析）

即時偵測車輛與行人，結合規則式情境推理，在路口發生事故、掉落物等狀況時產生警示。

## 系統設計

兩段式流程：先跑一次較慢的 AI 偵測並存下每幀軌跡，之後所有判斷都只讀這份紀錄，改規則重跑只要幾分鐘。

```
影片 ─▶ ① detect_track.py（跑一次）─▶ tracks.jsonl ─▶ ② reason.py（可反覆調）─▶ 警示影片 + events.json
                                                              ▲
                                                 ③ eval_gt.py 對照人工標註評分
```

| 模組 | 說明 |
|---|---|
| `detect_track.py` | YOLO11m + BoT-SORT 偵測與追蹤，輸出每幀位置、類別、信心值 |
| `reason.py` | 軌跡整理、場景理解、事件規則（急煞、事故、機車倒地、掉落物、碰撞風險、失控）與中文警示疊加 |
| `eval_gt.py` | 以人工標註（如 `v3_gt.json`）計算召回率與誤報 |

## 目前進度 Current Progress

**中文**
- **偵測與追蹤**：YOLO11 搭配 BoT-SORT，框選汽車、卡車、公車、機車、行人並持續追蹤同一 ID；車輛被燈柱遮擋時以虛線補框。
- **推理**：依軌跡判斷急煞、事故、機車倒地、路面掉落物。
- **警示**：以中文文字疊加在影片上，分「注意」與「危險」兩級，並標示方位。
- **測試**：6 支網路事故影片＋自錄路口影片。事故合輯（人工標註 6 起）抓到 2 起（撞樹、卡車掉落物）；正常車流影片誤報由 38 降到約 4。
- **尚未完成**：救護車偵測、動物偵測、語音警示、即時運行（目前 CPU 離線處理，每幀約 1.6–2 秒）。

**English**
- **Detection & Tracking**: YOLO11 with BoT-SORT tracks cars, trucks, buses, scooters and pedestrians with persistent IDs; vehicles hidden behind poles keep a dashed interpolated box.
- **Reasoning**: Trajectory rules detect hard braking, collisions, scooter crashes and fallen objects on the road.
- **Alerts**: Text overlays in two levels (Caution / Danger) with direction.
- **Testing**: 6 online crash videos + a self-recorded intersection video. Crash compilation (6 labelled events): 2 detected (tree collision, truck cargo spill). Normal-traffic video: false alarms reduced from 38 to about 4.
- **Not yet done**: ambulance detection, animal detection, voice alerts, real-time operation (currently offline on CPU, about 1.6–2 s per frame).

## 已知限制
- 偵測器為 COCO 預訓練模型，對倒地騎士、雨天或夜間的遠處機車辨識不佳，需用自有影片微調。
- 規則門檻由少數影片調整，有過擬合風險，需要更多標註資料驗證。
- 只處理已錄好的影片，尚未接即時串流。

## 使用方式
```bash
pip install -r requirements.txt
python detect_track.py --source <影片路徑>   # 產生 tracks.jsonl
python reason.py ...                          # 讀取軌跡、產生警示影片與 events.json
```
> 影片與模型權重不納入版控（見 `.gitignore`）。
