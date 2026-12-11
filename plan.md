# 專案計畫與分工（Plan）

> 狀態：**草案，待組員確認**（2026-11-30 撰寫，依 GitHub 上 2026-11-25 為止的內容整理）。
> 分工與時程在組內會議確認後，直接修改本檔並把「狀態」改成「已確認」。

## 1. 目標

在期末前完成一個能展示的系統：**路口監視器影片（或即時串流）→ 偵測與追蹤 → 危險事件判斷 → 文字／語音警示**，並用人工標註的資料算出召回率與誤報，作為報告的實驗結果。

## 2. 目前狀態（2026-11-30）

| 模組 | 狀態 | 說明 |
|---|---|---|
| 輸入資料 | ✅ 完成 | 7 支影片（6 支網路事故＋1 支自錄路口）＋2 支第三人稱監視器影片（`Data_2` 雨天街道、`Data_7` 路口），後 2 支尚未跑過系統 |
| 偵測與追蹤 | ✅ 完成 | YOLO11 + BoT-SORT，`src/detect_track.py` |
| 推理規則 | 🟡 第一版 | 8 種事件規則，`src/reason.py`；事故召回僅 2/6 |
| 文字警示 | 🟡 第一版 | 中文疊加、注意／危險兩級、方位 |
| 緊急車輛 | 🟡 測試中 | 閃爍燈＋分類器（召回 84%），只用合成畫面測過 |
| 動物 | 🟡 測試中 | 8 張公開照片 6 張觸發，尚無真實道路影片 |
| 即時模式 | 🟡 測試中 | `src/realtime.py`，CPU 每秒 6–10 幀；GPU 未實測；掉落物未即時化 |
| 標註格式 | ✅ 已合併 | `docs/annotation-format.md`，範本在 `eval/annotations/` |
| 語音警示 | ⬜ 未開始 | |
| 雨天／夜間影像增強 | ⬜ 未開始 | 上次報告提出 |

## 3. 專案結構：目前的問題與整理方式

組員反映結構混亂，主要是以下幾點：

1. **文件分散在兩個分支**：標註格式（`docs/annotation-format.md`）、專題文件（`docs/project-doc.md`）、標註範本與兩支輔助腳本只在 `docs/add-project-doc` 分支，main 上看不到。
   → ✅ 已合併到 main（12/1）；分支可刪除。
2. **資料夾名稱有錯字和空白**：`data/Thrid-Person View/`（Third 拼錯，空白在指令列要加引號）。
   → 改名為 `data/third_person/`，同步修改 `.gitignore` 與 README。
3. **大型影片直接放進 Git**：兩支影片共約 78 MB，之後每加一支都會讓 clone 變慢。
   → ✅ 已改放雲端（GitHub Release `data-videos`），用 `scripts/videos.py` 上傳下載，清單在 `eval/annotations/videos.csv`；原本的兩支已移出 Git（歷史紀錄仍保留）。
4. **不知道東西該放哪裡**：結果、標註、簡報、報告沒有固定位置。
   → 依下面的目標結構放置，新增檔案前先看這張表。

### 目標結構

```
SmartIntelligence-Traffic-/
├── README.md              專案介紹、使用方式、目前進度（給外人看）
├── plan.md                本檔：分工、時程、協作規則（給組員看）
├── requirements.txt
├── src/                   系統主程式（偵測追蹤、推理、即時模式）
├── scripts/               一鍵執行、訓練、標註轉換等輔助腳本
├── configs/               追蹤器設定
├── models/                自行訓練的權重（只放小檔案）
├── data/                  影片（預設不進 Git）
│   └── third_person/      第三人稱監視器影片（原 Thrid-Person View）
├── eval/
│   ├── annotations/       人工標註 videos.csv、events.csv
│   ├── gt/                由標註轉出的標準答案 JSON
│   ├── results/           各影片的 events.json 輸出
│   └── eval_gt.py
├── outputs/               執行產生的影片與軌跡（不進 Git）
└── docs/
    ├── annotation-format.md
    ├── project-doc.md
    ├── images/            成果截圖
    ├── presentation/      每次會報的簡報 PDF 與講稿
    ├── report/            期末報告草稿
    └── team-activity/     自動上傳紀錄（機器人維護，不要手動改）
```

## 4. 分工

依系統的四個階段分配，每人負責一個階段，**主責人負責進度與品質，不代表只有他能動那部分的程式**。每支影片的標註大家平均分攤。

| 成員 | 負責範圍 | 主要檔案 | 具體工作 | 備援 |
|---|---|---|---|---|
| Alice | 資料與評估 | `eval/`、`docs/` | 標註格式與排程、彙整評分結果（召回率／誤報）、GitHub 與文件整理、期末報告統整 | Morris |
| John | 偵測與追蹤 | `src/detect_track.py`、`configs/`、`models/` | 新影片跑偵測、用台灣影片微調 YOLO（機車、雨天、夜間）、影像增強實驗 | Akmal |
| Morris | 推理規則 | `src/reason.py` | 依標註調整規則門檻、提升事故召回、驗證緊急車輛與動物規則、動物區分路面／人行道 | John |
| Akmal | 即時系統與警示 | `src/realtime.py`、`scripts/alert_receiver.py` | GPU 實測速度、語音警示、掉落物即時化、即時展示（攝影機→警示） | Alice |
| 全員 | 標註與報告 | `eval/annotations/` | 每人分配影片標註並互相複查；各自撰寫負責部分的報告章節與簡報頁 | — |

報告章節對應（依 `docs/project-doc.md` 的目錄）：

| 章節 | 主筆 |
|---|---|
| 1 Introduction、6 Conclusion | Alice |
| 2 Literature Review | 全員（各寫自己負責模組的相關研究） |
| 3.2 資料集、4.1–4.2 實驗與評估 | Alice |
| 3.3 模型架構與訓練、4.3 環境變因 | John |
| 3.4 異常判斷邏輯、4.4 對比討論 | Morris |
| 3.1 系統架構、5 系統雛形與應用 | Akmal |

## 5. 時程

期末報告日期：**2026-12-22（週二）**；每週會報：12/1、12/8、12/15。每週待辦清單（可直接打勾）：[docs/checklist.md](docs/checklist.md)。以下以週為單位，每週會報前把進度更新到 README 的「目前進度」。

| 週次 | 工作 | 負責 | 完成標準 |
|---|---|---|---|
| 12/1–12/7 | 合併 `docs/add-project-doc`、資料夾改名（第 3 節 1、2 點） | Alice | main 上看得到標註格式，路徑無空白 |
| 12/1–12/7 | 9 支影片全部標註（每人 2–3 支）並互相複查 | 全員 | `videos.csv` 狀態全部為 `checked` |
| 12/1–12/7 | 對 `Data_2`、`Data_7` 跑完整流程 | John | `eval/results/` 有兩支的 events.json |
| 12/8–12/14 | 用台灣影片微調 YOLO（Google Colab T4，見 docs/colab.md） | John | 遠處機車、雨天的偵測率有前後對照數字 |
| 12/8–12/14 | 依標註調整規則，提升事故召回 | Morris | 事故召回高於 2/6，誤報不增加 |
| 12/8–12/14 | GPU 實測（Google Colab T4，見 docs/colab.md）、語音警示第一版 | Akmal | README 有 GPU 的 fps／延遲；警示能念出來 |
| 12/8–12/14 | 所有影片的評分總表 | Alice | 一張表列出每支影片的召回與誤報 |
| 12/15–12/21 | 雨天／夜間影像增強實驗 | John、Morris | 增強前後的偵測數字對照 |
| 12/15–12/21 | 即時展示：攝影機串流 → 語音警示 | Akmal | 能現場示範的影片或流程 |
| 12/15–12/21 | 報告初稿（各自章節） | 全員 | `docs/report/` 有各章初稿 |
| 期末前一週 | 報告定稿、展示影片、期末簡報 | 全員 | 完成並預演一次 |

**12/11 更新**：上表 12/1–12/14 的項目大多延後；剩餘工作與新的優先順序（標註、論文對照、YOLO 微調、消融實驗）見 [docs/progress-2026-12-15.md](docs/progress-2026-12-15.md) 第 6 節，以該表為準。

## 6. 協作規則

1. **先 pull 再 push。** 每次 push 後 GitHub 機器人會自動加一筆上傳紀錄的 commit，沒 pull 就會被拒絕。不要用 `--force`。
2. **改程式開分支，改文件可直接推 main。** 分支命名 `名字/主題`（例：`john/finetune-yolo`），完成後開 Pull Request，請一位組員看過再合併。
3. **commit 訊息寫清楚做了什麼、結果如何**，例如「調整急煞門檻 0.3→0.25，事故召回 2/6→3/6」。自動上傳紀錄會直接顯示這句話。
4. **不要把大檔案推上 Git**：影片、`outputs/`、YOLO 預訓練權重。影片用 `python scripts/videos.py push` 上傳到雲端，會自動登記在 `videos.csv`。
5. **改了數字就更新 README**：測試結果有變動時，同一個 commit 一起更新 README 的「目前進度」，避免簡報與 README 數字不一致。
6. **每週會報前一天**，各主責人在群組回報：本週完成、卡住的地方、下週要做的事。

## 7. 待組員討論決定

- [ ] 分工是否照第 4 節（可互換）。
- [ ] 期末報告日期與報告格式（日期：12/22；格式待定）。
- [x] 共用影片放哪個雲端資料夾：本倉庫的 GitHub Release `data-videos`（私人倉庫，只有組員能下載）。
- [x] 已在 Git 的兩支影片：移到雲端。
- [ ] 語音警示用哪種方式（例如 Windows 內建語音、gTTS 或其他 TTS）。
