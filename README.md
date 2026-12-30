# localcode

本地版簡易 Claude Code:終端機 agentic coding assistant。推論只使用本地 **llama.cpp (llama-server)** 或 **vLLM**
(OpenAI 相容 API),不支援 Ollama,無遙測、無自動更新檢查。

## 安裝
```bash
uv sync            # 需要 Python 3.11+
uv run localcode --help
```

## 快速開始
```bash
# 1) 啟動模型服務(llama.cpp 需加 --jinja 才有 tool calling)
llama-server -m model.gguf --jinja -c 16384 --host 127.0.0.1 --port 8080
# 2) 在專案目錄執行
uv run localcode                       # 互動 REPL
uv run localcode -p "解釋 src/main.py"  # 非互動
uv run localcode --resume              # 接續此專案最近 session
```
Exit code:0 成功、1 執行/連線錯誤、2 設定或用法錯誤、3 代理中止(步數/迴圈/無效呼叫)、130 中斷。

REPL 指令:`/help /clear /mode /tokens /compact /exit`。行尾 `\` 或 Alt+Enter 換行。

## 權限
- 唯讀工具自動允許;`write_file` / `edit_file` / `bash` 詢問 `[y/n/always]`(寫入前顯示 diff)。
- 模式:`ask`(預設)、`auto-edit`(自動允許檔案寫入,bash 仍詢問)、`plan`(禁止寫入與 bash)。
- `-p` 非互動模式無法詢問:預設拒絕寫入/bash;用 `--mode auto-edit` 允許寫檔、`--allow-bash` 允許 bash。
- 所有路徑限制在專案根目錄(擋 `..`、絕對路徑、symlink 逃逸);`.env`、私鑰、`~/.ssh` 預設禁止。

## 設定
優先序:`~/.localcode/config.toml` < 專案 `.localcode/config.toml` < 環境變數。範例:
```toml
backend = "llama.cpp"        # 或 "vllm"
mode = "ask"
max_steps = 25
tool_call_mode = "auto"      # native | auto(失敗時解析 <tool_call> 文字) | text
allowed_hosts = []           # 只能寫在使用者層級設定;允許的非 localhost 推論主機
[chat]
base_url = "http://127.0.0.1:8080/v1"
model = "local"
[embedding]
base_url = "http://127.0.0.1:8081/v1"
model = "embed"
```
環境變數:`LOCALCODE_BACKEND/MODE/MAX_STEPS/TOOL_CALL_MODE/CHAT_BASE_URL/CHAT_MODEL/CHAT_API_KEY/EMBED_BASE_URL/EMBED_MODEL`、`LOCALCODE_HOME`。
專案根目錄的 `LOCALCODE.md` 會加入 system prompt。

## 已知限制(S1)
- bash 目前直接在本機執行(僅環境變數過濾 + 敏感檔字串檢查,**非沙盒**);Docker 沙盒在 S2。
- 敏感檔檢查對 bash 只是盡力而為,可被 shell 技巧繞過;請勿在不信任的專案用 `--allow-bash`。
- 不支援 Windows;`/compact` 品質取決於模型。
