# Colab T4 GPU 實驗（2026-12-13）

用 `notebooks/colab_gpu_experiments.ipynb` 在 Google Colab 免費 T4 GPU 上跑。同一套推理規則（main 12/13 版），
偵測設定：stride 2、1280、conf 0.12、`configs/botsort_lowconf.yaml`。評分：`eval/eval_gt.py` 對 `eval/gt/`。

| 設定 | data2 召回 | data2 類型錯誤 | data2 未標註 | data7 誤報 | 偵測時間 data2／data7（T4） |
|---|---|---|---|---|---|
| yolo11m（目前設定） | 3/7 | 0 | 0 | 0 | 177 s／83 s |
| yolo11x（大模型） | 3/7 | 1 | 2 | **2** | 408 s／179 s |
| yolo11m＋上半部切塊放大（`--tile-top 0.5`） | 3/7 | 0 | 1 | 0 | 711 s／305 s |

- yolo11m 在 GPU 上的成績與 CPU 完全相同（3/7、0、0、0）。
- yolo11x：漏抓的四起仍漏抓；撞樹降為「急煞」而非「事故」，倒樹區間多一則急煞（類型錯誤），
  另有 59.5 s 掉落物、131.2 s 急煞兩則未標註警示；Data_7 多出 5.8 s 掉落物與 42.3 s 急煞兩則誤報。
- 切塊放大：成績不變，多一則 99.1 s 動物誤判；偵測時間是基準的 4 倍。
- 結論：換更大的現成模型或切塊放大都救不回遠處機車翻車，要靠用台灣影片微調。

## 即時速度（`benchmark_realtime.py`，Data_7 20 秒，T4）

| 模型 | 解析度 | 每秒幀數 |
|---|---|---|
| yolo11n | 640 | 21.7 |
| yolo11s | 640 | 19.7 |
| yolo11s | 960 | 18.6 |
| yolo11m | 960 | 18.1 |
| yolo11m | 1280 | 16.1 |

各模型差距小，速度主要受讀取影片與 CPU 限制，不是 GPU。
