# NOTES(進度)
## 已完成(S1–S5 全部)
- S1 核心、S2 沙盒與一鍵啟動、S3 模型管理、S4 聯網、S5 索引/codebase_search;功能清單見 README。
- 完善與審查:錯誤回報、輸出上限、沙盒遮蔽敏感檔、context 警告與 token 校正、純 JSON 工具呼叫(Qwen)。
- WebUI:`localcode web`(webui.py + static/,無新依賴);CLI 與 WebUI 共用 runtime.py 組裝。
- 硬體自動設定:hw.py(nvidia-smi + sysfs 偵測 AMD)、autoconf.py(建議計畫)、`localcode hw`、init 自動套用。
- Git:gitrepo.py(主機端固定指令、hooks 關閉、提交前密鑰警告)、變更面板提交/推送;安裝指南 SETUP.md。
## 未完成
- 無規格內項目。刻意不做:tree-sitter、reranker、eval、bench、keyring、CI、Windows 等。
## 如何執行
- `uv sync && uv run localcode`;`uv run pytest -q`;`uv run ruff check .`
## 預設決策
- `always`:bash 限同一簡單指令(複合指令/直譯器只記整行)、寫入以工具為單位;`-p` 預設拒絕寫入/bash/ask 聯網。
- 專案設定不可改 allowed_hosts/sandbox/deploy_dir/models/network(network 只能設 off、mode 只能收緊)。
- context 超過 75% 時省略送出的舊工具輸出;session 檔於第一則訊息才建立。
- catalog 檔名未能核實(開發環境連不到 HF);pull 會先查 HF 清單並自動對應實際檔名與 SHA256;每個 id 只留一個量化;embedding 一律走 llama.cpp。
- tainted 時非使用者親打的 URL 都要確認;web_fetch 不用 proxy。
- 索引需 rg 或 git;embedding 端點非本機且不在 allowed_hosts 直接拒絕;模型變更以探針向量偵測。
- 實測過:compose config(含 vulkan)、真實 Docker 沙盒與映像 build、TLS IP 綁定;llama.cpp 參數與映像內容依官方原始碼核對。

## 人工驗證清單(尚未用真實服務驗證)
1. 沙盒映像(已改 Ubuntu 24.04 基底並實際 build 驗證;你的機器上再跑一次):`docker build -t localcode-sandbox deploy/sandbox`
2. 下載與 hash:`uv run localcode model recommend`;`model pull qwen2.5-coder-7b`;`model pull nomic-embed-text-v1.5`
3. llama.cpp:`uv run localcode init` → `model use <id>`(兩個模型)→ `up` → `doctor`(tool calling 應為 ✓);再 `model use` 不支援 tools 的模型加 `--force`,應自動回滾
4. vLLM:backend 設 vllm,`model pull/use` → `doctor`;確認 --tool-call-parser 正確、embedding 仍可起
5. SearXNG:`uv run localcode up --search`;REPL 請它搜尋並抓網頁;確認 healthcheck 為 healthy
6. taint:抓網頁後要求改檔,應出現「需人工確認」;`/clear` 後解除;另跑 `cat .env`(應被擋)、`curl example.com`(應無網路)
7. RAG:`uv run localcode index`;問「哪裡處理 X」;換 embedding 模型後應提示 `--rebuild`
8. GPU:在 NVIDIA 與 AMD 機器各跑 `localcode hw`、`init`、`up`、`doctor`(偵測只有模擬測試,未在真實顯示卡上跑過)
9. WebUI:`uv run localcode web`,用真實模型跑一輪,測停止鍵、確認框、還原
