# NOTES(進度)
## 已完成
- S1 核心:REPL、`-p`、LLMClient(SSE 串流/重試)、agent loop(max_steps、迴圈偵測、平行讀取)、
  8 個工具、權限模式、路徑沙盒、壞 JSON 重試、`<tool_call>` fallback、JSONL session/--resume、設定分層。
## 未完成
- S2 Docker 沙盒/compose/init/up/down/doctor;S3 模型管理;S4 聯網;S5 RAG。
## 如何執行
- `uv sync && uv run localcode`;測試 `uv run pytest -q`;lint `uv run ruff check .`
## 預設決策
- bash 的 `always` 以「指令第一個詞」為單位(如 `bash:pytest`),寫入類以工具為單位。
- 專案 `.localcode/config.toml` 不可設定 `allowed_hosts`(防惡意 repo 自行放行遠端端點)。
- `-p` 模式無法互動:寫入/bash 預設拒絕;`--mode auto-edit`、`--allow-bash` 明確放行。
- 輸出被截斷(finish_reason=length)只警告,不重試;被截斷的 tool call 丟棄。
- Ctrl+C 中斷:該回合未完成的訊息回滾,history 記一則 `[interrupted by user]`。
- /compact 後 session 檔寫入 `_compact` 標記,resume 只載入摘要之後的訊息。
- 子指令(init/up/down/doctor/model)後續用 typer callback + commands 加入。
## 下一步
- S2。
