# NOTES(進度)
## 已完成
- S1 核心:REPL、`-p`、LLMClient(SSE 串流/重試)、agent loop(max_steps、迴圈偵測、平行讀取)、
  8 個工具、權限模式、路徑沙盒、壞 JSON 重試、`<tool_call>` fallback、JSONL session/--resume、設定分層。
- S2:DockerSandbox(容器 session 內重用、鎖定參數、.git/.localcode 唯讀)、HostSandbox(確認+黑名單)、
  deploy/(Dockerfile、compose 三 profiles、gpu override、searxng 設定)、init/up/down/doctor。
- S3:catalog.toml(3 chat + 2 embedding)、hw 偵測、recommend/search/pull/list/use/rm/import、
  download.py(白名單+逐跳驗證、Range 續傳、SHA256、格式政策)、use 回滾、/model、init 精靈模型步驟。
## 未完成
- S4 聯網;S5 RAG。
## 如何執行
- `uv sync && uv run localcode`;測試 `uv run pytest -q`;lint `uv run ruff check .`
## 預設決策
- bash 的 `always` 以「指令第一個詞」為單位(如 `bash:pytest`),寫入類以工具為單位。
- 專案 `.localcode/config.toml` 不可設定 `allowed_hosts`(防惡意 repo 自行放行遠端端點)。
- `-p` 模式無法互動:寫入/bash 預設拒絕;`--mode auto-edit`、`--allow-bash` 明確放行。
- 輸出被截斷(finish_reason=length)只警告,不重試;被截斷的 tool call 丟棄。
- Ctrl+C 中斷:該回合未完成的訊息回滾,history 記一則 `[interrupted by user]`。
- /compact 後 session 檔寫入 `_compact` 標記,resume 只載入摘要之後的訊息。
- 專案設定不可設定 sandbox / deploy_dir / allowed_hosts。
- deploy 目錄:設定 deploy_dir > <repo>/deploy(editable 安裝)> ~/.localcode/deploy;init 寫入該處 .env(0600)。
- 容器逾時會整個重建(docker rm -f),同 session 的容器內狀態會遺失。
- 啟動時 Docker 不可用只警告(不影響非 bash 工具)。doctor 用真實 chat 請求測 tool calling。
- 未實際 build 映像/啟動 compose(依指示僅 mock 測試);請自行驗證 `docker compose config`。
- catalog 的檔名/大小為近似值,未對真實 HF 驗證(請用 `model pull` 實測;hash 取自 x-linked-etag)。
- `model search` 只搜 catalog,不查 HF API。每個 id 只保留一個已安裝量化(拉新量化會刪舊目錄)。
- use 的「放不下」判斷會拒絕(--force 可略過);`.env.models` 為 compose 第二個 --env-file。
- vLLM 本機模型以 /models/<id> 掛載;embedding 一律走 llama.cpp 服務。
## 下一步
- S4。
