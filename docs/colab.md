# 在 Google Colab 上用 GPU 跑（微調 YOLO、GPU 實測）

組員的電腦都沒有 NVIDIA 顯示卡，yolo11m 在 1280 解析度跑一支影片要 30 分鐘以上。
需要 GPU 的工作改在 Google Colab 免費的 T4 GPU 上做。

> 免費版每次連線有使用時數上限，閒置太久會被中斷。**最簡單：直接用 `notebooks/colab_gpu_experiments.ipynb`**（結果存到雲端硬碟「學科/人工智慧概論/colab_results」，中斷後重新「全部執行」會從斷掉的那組接著跑）。

## 0. 開一個 GPU 筆記本（每次都要）

1. 打開 <https://colab.research.google.com>，新增筆記本。
2. 上方選單「執行階段 → 變更執行階段類型」，硬體加速器選 **T4 GPU**，儲存。
3. 這個 repo 是私人的，需要 GitHub token：
   - 打開 <https://github.com/settings/tokens> → **Generate new token → Generate new token (classic)**。
     專案屬於 MING，組員是協作者；Fine-grained token 讀不到別人帳號底下的專案，所以要用 **classic**。
   - Note 隨便填（例如 colab）、Expiration 選 **7 days**、Scopes 只勾 **repo** → Generate token，
     複製 `ghp_` 開頭的字串（只會顯示一次）。
   - Colab 左側欄的**鑰匙圖示（Secrets）** → 新增，名稱 `GITHUB_TOKEN`，值貼上 token，打開「筆記本存取權」。
   - **不要把 token 直接寫進程式碼格**，筆記本分享出去 token 就外流了。
4. 第一格（下載專案、安裝、抓影片）：

```python
import os
from google.colab import userdata
os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")
!git clone -q https://$GITHUB_TOKEN@github.com/MING10891113/SmartIntelligence-Traffic-.git repo
%cd repo
!pip install -q -r requirements.txt
!python scripts/videos.py pull
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

最後一行要看到 `Tesla T4`，才代表有用到 GPU。

## 1. GPU 實測速度（Akmal）

```python
!python scripts/benchmark_realtime.py data/third_person/Data_7.mp4 --seconds 20 --device 0
```

把印出的表格（各模型／解析度的 fps、延遲）貼進 README「即時模式」的「測試結果」表，註明「Colab T4」。
這是**雲端 GPU** 的數字，不等於現場筆電；報告要寫清楚。

## 2. 用 GPU 試更大的偵測器（John）——先做這個

微調需要先標框（見第 3 節），比較花時間。先用現成的大模型和切塊放大，看 Data_2 漏抓的三起機車能不能被抓到：

```python
# A. 更大的模型
!python scripts/run_pipeline.py data/third_person/Data_2.mp4 --model yolo11x.pt --out-dir outputs/data2_x
!python eval/eval_gt.py --gt eval/gt/data2_gt.json --events outputs/data2_x/Data_2_alerts.events.json

# B. 原本的模型 + 上半部切塊放大（實驗性，CPU 上太慢，GPU 上可以試）
!python src/detect_track.py --source data/third_person/Data_2.mp4 --model yolo11m.pt --stride 2 --imgsz 1280 --conf 0.12 \
    --tracker configs/botsort_lowconf.yaml --tile-top 0.5 --out outputs/data2_tile/Data_2_annotated.mp4
!python src/reason.py --video data/third_person/Data_2.mp4 --tracks outputs/data2_tile/Data_2_annotated.tracks.jsonl \
    --stride 2 --no-render --out outputs/data2_tile/Data_2_alerts.mp4
!python eval/eval_gt.py --gt eval/gt/data2_gt.json --events outputs/data2_tile/Data_2_alerts.events.json
```

目前基準（yolo11m、1280、CPU）：data2 召回 **3/7**，漏抓 62.5、81.5、140.5 秒三起機車翻車與 112.5 秒急停。
記下 A、B 的召回、誤報與每支影片花的時間。也要對 Data_7 跑一次，確認沒有新增誤報（應為 0）。

## 3. 微調 YOLO（John，有時間才做）

1. **取影格**：從自己的影片每秒取 1 張，重點挑遠處有機車、雨天、倒地騎士的畫面，約 200–300 張：
   `!mkdir -p frames && ffmpeg -i data/third_person/Data_2.mp4 -vf fps=1 frames/d2_%04d.jpg`
2. **標框**：用免費的 Roboflow 或 CVAT，類別只標 `person`、`motorcycle`、`bicycle`、`car`、`bus`、`truck`（名稱與 COCO 相同），匯出 **YOLOv8 格式**，把資料夾（含 `data.yaml`）上傳到 Colab 或 Google Drive。
3. **訓練**（T4 上數十分鐘到一小時左右，依張數而定）：
   `!yolo detect train model=yolo11m.pt data=/content/my_dataset/data.yaml epochs=30 imgsz=1280 batch=8`
4. 訓練好的權重在 `runs/detect/train/weights/best.pt`，用它重跑第 2 節 A：`--model runs/detect/train/weights/best.pt`。
5. **注意**：用來訓練的影片不能再拿來評分（會高估）。評分要用沒參與訓練的影片，或至少不同時段的片段。

## 4. 把結果帶回 repo

最簡單：在 Colab 左側「檔案」下載 `outputs/.../*_alerts.events.json`（和 `best.pt`，若有微調），
回到自己電腦放進 `eval/results/`，照平常方式 commit、push，commit 訊息寫數字（例如「yolo11x：data2 召回 3/7 → 4/7，Data_7 誤報 0」）。
權重檔（`.pt`）很大，不要放進 git；放 Google Drive，在 README 附連結。
