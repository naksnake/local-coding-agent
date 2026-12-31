# NOTES(進度)
## 已完成
- S1 核心:REPL、`-p`、SSE 串流/重試、agent loop、8 工具、權限、路徑沙盒、容錯、session、設定分層。
- S2:Docker/host 沙盒、deploy/(Dockerfile、compose、gpu override、searxng)、init/up/down/doctor。
- S3:catalog、硬體偵測、model 指令、安全下載、use 失敗回滾、/model。
- S4:web_search/web_fetch、SSRF(IP 綁定)、外送密鑰攔截、untrusted 包裝、taint、/net、net.log。
  另修 S1 漏洞:grep 的 glob 參數可讀 .env、且預設會搜到 id_rsa(現依結果路徑過濾,有回歸測試)。
## 未完成
- S5 RAG;最後附人工驗證清單。
## 如何執行
- `uv sync && uv run localcode`;測試 `uv run pytest -q`;lint `uv run ruff check .`
## 預設決策
- `always`:bash 以指令第一詞為單位,寫入以工具為單位;`-p` 預設拒絕寫入/bash/ask 聯網。
- 專案設定不可改 allowed_hosts/sandbox/deploy_dir/models/network(network 只能收緊為 off)。
- finish_reason=length 只警告;Ctrl+C 回滾未完成訊息;/compact 寫 `_compact` 標記。
- deploy 目錄:deploy_dir > <repo>/deploy > ~/.localcode/deploy;容器逾時即重建。
- catalog 檔名/大小為近似值;search 只搜 catalog;每個 id 只留一個量化;embedding 走 llama.cpp。
- ask 模式:新網域 y 即本 session 放行;SearXNG 首次搜尋也詢問一次。
- tainted 時所有非使用者親打的 URL 都確認(含模型自組 URL,防外洩);搜尋只做密鑰攔截不逐次確認。
- web_fetch 不使用 proxy;內容上限 16k 字元;回應最大 2MB。
- 未實測:真實 build/compose、HF 下載、SearXNG、模型(僅 mock;TLS IP 綁定有本機實測)。
## 下一步
- S5。
