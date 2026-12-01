# 影片標註格式（Video Annotation Format）

目的：把網路上抓的影片整理成資料集，記下「幾分幾秒發生什麼事」（車禍、救護車經過……），
用來評估系統抓得準不準（`eval/eval_gt.py`），之後也能拿來訓練模型。

## 分工原則：人只標「事件」，車流交給程式

- **不用逐秒寫「有什麼車經過」**。先跑 `src/detect_track.py`，再用
  `scripts/tracks_per_second.py` 自動產生每秒的車輛數量表（汽車、機車、公車、卡車、行人、動物）。
  標註的人只要抽查這張表有沒有明顯錯誤。
- **人要標的是「事件」**：車禍、救護車、掉落物、動物……每一件寫一列，記開始和結束時間。
- 一支影片從頭看到尾，**沒有事件也要在影片清單填「已完成」**，這樣才知道它是「沒事」而不是「還沒看」。

## 檔案

標註用兩張表（Google 試算表或 CSV 都可以，欄位名稱照下面寫）。範本在 `eval/annotations/`。

### 1. 影片清單 `videos.csv`（一支影片一列）

| 欄位 | 說明 | 範例 |
|---|---|---|
| `video_id` | 影片代號，英數字，不重複 | `v003` |
| `file_name` | 放在 `data/` 裡的檔名 | `v003_zhongli_curve.mp4` |
| `source_url` | 影片來源網址 | `https://www.youtube.com/watch?v=...` |
| `camera` | `fixed`（路口監視器）或 `dashcam`（行車記錄器） | `fixed` |
| `duration` | 影片長度 `分:秒` | `2:31` |
| `weather` | `sunny` / `cloudy` / `rain` | `rain` |
| `light` | `day` / `dusk` / `night` | `day` |
| `north` | 畫面中北方的方向，不知道就空白 | `上方` |
| `annotator` | 標註人 | `Alice` |
| `status` | `todo` / `doing` / `done` / `checked`（第二個人複查過） | `done` |
| `cloud` | 雲端位置，`push` 會自動填，不用手動改 | `release:v003.mp4` |
| `size_mb`、`sha256` | 檔案大小與檢查碼，`push` 會自動填 | `59.9` |

影片本身不放進 Git：用 `python scripts/videos.py push <影片> --id <video_id>` 上傳，會自動在這張表新增一列；
其他人用 `python scripts/videos.py pull` 下載到 `data/<file_name>`。在 Google 試算表編輯時，請保留 `cloud`、`size_mb`、`sha256` 三欄。

### 2. 事件表 `events.csv`（一個事件一列）

| 欄位 | 說明 | 範例 |
|---|---|---|
| `video_id` | 對應影片清單 | `v003` |
| `start` | 開始時間 `分:秒`，可到小數 | `1:02.5` |
| `end` | 結束時間 `分:秒` | `1:04.5` |
| `kind` | 事件類型，見下表 | `MOTO_CRASH` |
| `objects` | 涉及的車輛／物體，用 `+` 連接 | `motorcycle+car` |
| `position` | 在畫面哪裡 | `右上` |
| `direction` | 移動方向（救護車特別需要） | `從左往右` |
| `desc` | 一句話描述 | `右上角騎士翻車、人飛出` |
| `annotator` | 標註人 | `Morris` |
| `note` | 不確定的地方 | `畫面太遠，看不清楚是否倒地` |

### 事件類型 `kind`

| kind | 中文 | 什麼時候標 | 開始／結束時間 |
|---|---|---|---|
| `ACCIDENT` | 車禍（汽車） | 車和車、車和物體碰撞 | 撞擊前約 1 秒 → 車停下 |
| `MOTO_CRASH` | 機車事故 | 機車倒地、騎士摔出 | 開始失控 → 人車倒地 |
| `HARD_DECEL` | 急煞／急停 | 車輛突然在路中停下 | 開始減速 → 停住 |
| `FOREIGN_OBJECT` | 路面掉落物 | 貨物掉落、路上有異物 | 物體出現 → 被移走或影片結束 |
| `ANIMAL_ON_ROAD` | 動物上路 | 狗、貓等進入車道（人行道上不算） | 進入車道 → 離開 |
| `EMERGENCY_VEHICLE` | 救護車／消防車／警車 | 開警示燈經過 | 進入畫面 → 離開畫面 |
| `COLLISION_RISK` | 險些碰撞 | 差一點撞到但沒撞 | 接近 → 分開 |
| `LOSS_OF_CONTROL` | 失控 | 打滑、車身打橫（多為行車記錄器） | 開始失控 → 恢復或停下 |
| `NO_ALERT` | 不該警示的區段 | 系統容易誤報、但其實沒事：路邊裝置、樹枝、一直停著的機車、沒開燈的救護車 | 該區段的頭尾 |
| `OTHER` | 其他 | 不屬於以上但值得記的狀況，`desc` 寫清楚 | — |

`NO_ALERT` 很重要：它讓我們能算「誤報」，不只算「抓到幾個」。

## 標註規則

1. 時間以**影片原始時間軸**為準（播放器上看到的時間），不要用剪輯後的時間。
2. 同一個事件只標一列；兩台車連環撞算一個 `ACCIDENT`，`objects` 寫 `car+car+truck`。
3. 時間抓不準時寧可**範圍寬一點**（前後各多 0.5 秒），並在 `note` 寫「時間不確定」。
4. 救護車沒開警示燈時，標成 `NO_ALERT`，`desc` 寫「救護車未開燈」。
5. 看不清楚的不要猜，寫在 `note`，複查的人再決定。
6. 每支影片標完，換另一位組員複查一次，再把 `status` 改成 `checked`。

## 轉成評估用的檔案

標好後把兩張表下載成 CSV，放進 `eval/annotations/`，執行：

```bash
python scripts/annotations_to_gt.py --events eval/annotations/events.csv --videos eval/annotations/videos.csv --out eval/gt/
```

每支影片會產生一個 `eval/gt/<video_id>_gt.json`，格式和 `eval/v3_gt.json` 相同，可以直接評分：

```bash
python eval/eval_gt.py --gt eval/gt/v003_gt.json --events outputs/v003_alerts.events.json
```

## 每秒車輛數量表（自動產生）

```bash
python scripts/tracks_per_second.py --tracks outputs/v003_annotated.tracks.jsonl --out eval/annotations/v003_per_second.csv
```

輸出每秒一列：`second, time, car, motorcycle, bus, truck, bicycle, person, animal, new_ids`，
數字是那一秒畫面中出現的不同追蹤 ID 數量；`new_ids` 是那一秒新出現的物體（例如 `car#85, motorcycle#237`）。
