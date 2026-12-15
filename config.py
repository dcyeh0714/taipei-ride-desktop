"""共用設定：資料夾位置、Google 金鑰。

資料檔都放在 DATA_DIR（預設是這個檔案旁邊的 data/ 資料夾）。
要改位置：設環境變數 RIDE_DATA_DIR，例如 RIDE_DATA_DIR=D:/專題/data
"""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("RIDE_DATA_DIR", Path(__file__).resolve().parent / "data"))


def data_path(name):
    """資料檔的完整路徑（字串）。xxx.csv 不存在、但有壓縮過的 xxx.csv.gz 時，自動改用壓縮檔
    （GitHub 單檔上限 100 MB，大的風險表請用 tools/shrink_data.py 壓縮；pandas 讀 .gz 不用改程式）。"""
    p = DATA_DIR / name
    gz = DATA_DIR / (name + ".gz")
    if name.endswith(".csv") and not p.exists() and gz.exists():
        return str(gz)
    return str(p)


def load_google_key():
    """Google 金鑰（地址搜尋、Places、Routes API 共用）。不要把金鑰寫在程式裡，以免傳到 GitHub 外流。
    依序找：① Streamlit 的 Secrets（部署到 Streamlit Community Cloud 時用）
            ② 環境變數 GOOGLE_API_KEY
            ③ .env 檔（一行 GOOGLE_API_KEY=你的金鑰；也接受舊的 GOOGLE_PLACES_API_KEY）
            ④ google_api_key.txt（只放金鑰一行）
    ③④ 會在「目前的工作資料夾」和這個檔案的資料夾找。回傳（金鑰, 來源）；找不到回傳（"", ""）。"""
    try:
        import streamlit as st
        k = str(st.secrets.get("GOOGLE_API_KEY", "")).strip()
        if k:
            return k, "Streamlit Secrets"
    except Exception:
        pass                                          # 沒裝 streamlit、或沒有 secrets.toml 都沒關係
    k = os.environ.get("GOOGLE_API_KEY", "").strip()
    if k:
        return k, "環境變數"
    here = Path(__file__).resolve().parent
    for folder in (Path.cwd(), here):
        env = folder / ".env"
        if env.exists():
            for line in env.read_text(encoding="utf-8-sig").splitlines():
                name = line.split("=", 1)[0].strip()
                if name in ("GOOGLE_API_KEY", "GOOGLE_PLACES_API_KEY") and "=" in line:
                    return line.split("=", 1)[1].strip().strip('"').strip("'"), ".env"
        txt = folder / "google_api_key.txt"
        if txt.exists():
            return txt.read_text(encoding="utf-8-sig").strip(), "google_api_key.txt"
    return "", ""


GOOGLE_API_KEY, GOOGLE_KEY_SOURCE = load_google_key()
