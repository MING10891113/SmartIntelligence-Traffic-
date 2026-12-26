# IN312 期末報告（IEEE A4 Word 版）產生程式

- 成品：`docs/report/IN312_final_report.docx`（可直接用 Word 修改）與 `.pdf`（檢查版面用，由 LibreOffice 轉出）。
- 內文、表格、圖說、參考文獻都在 `content.py`；`build.py` 把它套進 IEEE 範本（`ieee_template_a4.docx`，課程提供的範本轉成一般 Word 格式）。
  章節、圖表、參考文獻編號由範本樣式自動產生；引用寫成 `[@key]`，依第一次出現的順序編號。
- 圖 1（方法流程圖）由 `fig1.py` 產生；圖 2（撞樹車輛的速度與軌跡接回）由 `fig_speed.py` 產生，資料存在 `fig_speed.csv`；圖 3 由 `build.py` 從 `docs/images/` 拼成。

重新產生：

```bash
python docs/report/ieee/fig1.py docs/report/ieee/fig1.png
python docs/report/ieee/fig_speed.py   # 從 fig_speed.csv 重畫；要從軌跡重算加 --tracks <tracks.jsonl>
python docs/report/ieee/build.py docs/report/ieee/ieee_template_a4.docx docs/report/IN312_final_report.docx
```

直接在 Word 改也可以；但之後若再跑 `build.py` 會覆蓋 Word 裡的修改，二擇一。

