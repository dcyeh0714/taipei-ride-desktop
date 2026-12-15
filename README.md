# 台北騎行小幫手（最終整合版）
三個部分共用同一套引擎（moto_engine / bike_engine / planner）：
1. **Streamlit 網站**：`streamlit run app.py`
2. **API**：`uvicorn api:app --port 8000`（文件 http://localhost:8000/docs）
3. **手機頁（完整版）**：`mobile/index.html`（行程、路線、探索＝景點／風險地圖／事故熱力圖、說明；有停車、YouBike、順路餐廳、周邊事故說明，地圖用 Leaflet），要連 API。本機測試：`python -m http.server 8700 -d mobile`，開 `http://localhost:8700/?api=http://localhost:8000`。給別人用必須把 API 部署到有 https 的主機，再用 `?api=https://你的API網址`，並把 `ALLOW_ORIGINS` 設成手機頁的網址。

## 安裝
`pip install -r requirements.txt`

## 金鑰（不要放進程式或 GitHub）
- Streamlit：`.streamlit/secrets.toml` 寫 `GOOGLE_API_KEY="..."`
- API：環境變數 `GOOGLE_API_KEY`
沒有金鑰也能跑路線與排行程，只有自訂景點、指定餐廳、午餐推薦不能用。團隊筆記本裡的金鑰已經外洩，請到 Google Cloud 限制並更換。

## 注意
- `data/hours.csv` 目前是**預設營業時間**（非官方），排行程結果僅供示範；請換成團隊真正的 hours.csv。
- 記憶體：機車＋腳踏車＋排行程全載入約 1.7 GB。小主機請設 `LOAD_BIKE=0`（API）。
- 檔案很大（bike_graph.graphml 約 42 MB），GitHub 單檔上限 100 MB；可用 tools/shrink_data.py 壓縮。
- 事故查詢、風險地圖、停車、餐廳、新聞等頁沿用舊版資料與演算法（114 年資料）；行程與路線頁為新引擎。
