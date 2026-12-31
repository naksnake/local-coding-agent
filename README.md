# localcode

本地版簡易 Claude Code:終端機 agentic coding assistant。推論只使用本地 **llama.cpp (llama-server)** 或 **vLLM**
(OpenAI 相容 API),不支援 Ollama,無遙測、無自動更新檢查。

**第一次使用請看 [安裝指南 SETUP.md](SETUP.md)。**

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

REPL 指令:`/help /clear /mode /net /model /index /tokens /compact /exit`。行尾 `\` 或 Alt+Enter 換行。

## 瀏覽器介面
```bash
uv run localcode web                # 在專案目錄執行,開啟印出的網址(--open 自動開瀏覽器)
```
- 對話紀錄側欄、串流回覆、可展開的工具卡片、確認前先看 diff、變更面板(可逐檔還原)、停止鍵(Esc)、
  權限 / 聯網 / 模型切換、索引、context 用量、`@` 引用檔案、`/` 指令、深淺色、手機版面。
- 與終端機共用同一套權限、沙盒與 session;一次進行一件工作,多個分頁會同步。
- 只綁 127.0.0.1,每次啟動產生新權杖;檢查 Host / Origin;嚴格 CSP,不載入任何外部資源。
  遠端使用請走 SSH tunnel:`ssh -L 8765:127.0.0.1:8765 <host>`。
- 還原只涵蓋寫檔工具在這次啟動後改過的檔案;非 Git 專案的變更面板同此限制。

## Git
模型工具:`git_status`、`git_diff`、`git_commit`、`git_branch`(後兩者每次都需確認)。推送只有你能做:
網頁「變更」面板或 `/push`。終端機指令:`/git /diff /branch /commit /push`。`-p` 模式用 `--allow-commit` 放行提交。
hooks 預設不執行;敏感檔不顯示、不提交。細節見 [SETUP.md](SETUP.md#git-的安全規則)。

## Docker 沙盒與服務(S2)
```bash
docker build -t localcode-sandbox deploy/sandbox   # 沙盒映像(Ubuntu 24.04:python/pytest/node/git/ripgrep)
uv run localcode init       # 互動精靈:產生 ~/.localcode/config.toml 與 deploy/.env
uv run localcode up         # 啟動推論服務(--search 另啟 SearXNG);down 停止
uv run localcode doctor     # 檢查 Docker、服務、tool calling、ripgrep、git 並給修復建議
```
- `bash` 預設在拋棄式容器內執行:專案掛到 /workspace、非 root、`--cap-drop=ALL`、`no-new-privileges`、
  `--network none`、唯讀根檔案系統、CPU/記憶體/PID 限制、timeout、輸出截斷;容器於 session 內重用。
- `.git` 與 `.localcode` 以唯讀掛載(防容器內程式改寫 git hook),因此容器內無法 `git commit`(請用 Git 功能提交)。
- 專案內的敏感檔(`.env`、私鑰、`.aws/` 等)在容器內以空檔遮蔽;主機使用者是 root 時容器改用 uid 1000。
- `up` 找不到 chat 模型檔會直接報錯;沒有 embedding 模型檔則略過該服務。
- Docker 不可用時 bash 會明確報錯,**不會**降級為 host。`sandbox.mode = "host"` 只能寫在使用者層級設定,
  啟動時需額外確認(`-p` 需 `--allow-host`),並套用危險指令黑名單。
- `deploy/compose.yaml` 的 profiles:`llamacpp`(chat 含 `--jinja`、embedding 含 `--embeddings`)、`vllm`、`search`;
  所有埠只綁 127.0.0.1。NVIDIA 由 `compose.gpu.yaml`、AMD 由 `compose.vulkan.yaml` 覆蓋(依 `init` 的偵測結果自動加上)。

## 硬體偵測與自動設定
`localcode hw` 偵測 NVIDIA / AMD / Apple 硬體並顯示建議(加速方式、模型、量化、context、GPU offload);
`localcode init` 套用,`localcode init --yes --models` 全自動。NVIDIA 用 CUDA 映像,AMD(獨顯與內顯)用 Vulkan 映像
(`deploy/compose.vulkan.yaml`),Apple 則在主機執行 llama-server。規則見 [SETUP.md](SETUP.md)。

## 模型管理(S3)
```bash
localcode model recommend        # 依硬體(nvidia-smi / Apple 統一記憶體 / RAM / 磁碟)標示 放得下 / 勉強 / 放不下
localcode model search coder     # 搜尋 catalog(內建 src/localcode/catalog.toml,可被 ~/.localcode/catalog.toml 覆蓋)
localcode model pull qwen2.5-coder-7b [--quant Q8_0]
localcode model use qwen2.5-coder-7b   # 相容性檢查 → 重啟對應服務 → healthcheck + tool calling 測試 → 失敗自動回滾
localcode model list | rm <id> | import <path> --id <id>
```
REPL 內 `/model [id]` 與 `init` 精靈使用同一流程。偵測失敗可手動輸入或設 `LOCALCODE_VRAM_GB / RAM_GB / DISK_GB`。
- 下載只允許 huggingface.co 與其 CDN(`*.huggingface.co`、`*.hf.co`)及你設定的鏡像
  (`[models] hf_endpoint`、`extra_hosts`,僅限使用者層級設定);**每一跳重導向都重新驗證**,僅 https。
  HF token 只讀環境變數 `HF_TOKEN`,且不會送往 CDN。
- 斷點續傳(Range)、先寫 `.partial`、SHA256 驗證通過才改名(hash 來自 catalog 或 HF 的 `x-linked-etag`;
  取不到 hash 的權重檔拒絕安裝);下載前檢查磁碟空間;支援分片 GGUF。
- llama.cpp 只收 `.gguf`;vLLM 預設只收 `.safetensors`(+ config/tokenizer),拒絕 `.bin/.pt/.pkl` 與 `.py`
  (除非 `--allow-unsafe-format`,會警告);vLLM 永遠不開 `trust_remote_code`。
- `model use` 把參數寫入 `deploy/.env.models`(不修改 compose.yaml),失敗時還原該檔並重啟前一個模型。
- LLM 的工具清單沒有任何下載/模型管理工具。

## 聯網(S4)
工具 `web_search`(SearXNG JSON API,`localcode up --search`)與 `web_fetch`(網頁轉 Markdown)。
`network.mode`:`off`(不註冊工具)、`ask`(預設,新網域首次存取詢問)、`allowlist`;REPL 用 `/net` 切換。
```toml
[network]                      # 僅限使用者層級設定;專案設定只能設 mode = "off"
mode = "ask"
allowed_domains = ["docs.python.org", "*.readthedocs.io"]
searxng_url = "http://127.0.0.1:8888"
```
- **SSRF 防護:** 只允許 http/https、80/443、不含帳密的 URL;DNS 解析出任何內網/loopback/link-local/保留位址即拒絕;
  以驗證過的 IP 連線(憑證仍比對網域)防 DNS rebinding;每次重導向重新驗證(最多 5 次)。
  只收文字型 content-type,上限 2MB。
- **外送攔截:** 查詢或 URL 疑似含密鑰、token、私鑰(或查詢像大段程式碼)時拒絕。
- **Prompt injection:** 網頁內容包在 `<untrusted_web_content>` 並移除偽造標籤。一旦進入 context(tainted),
  `write_file` / `edit_file` / `bash` 一律人工確認(不受 `always`、`auto-edit`、`--allow-bash` 影響),
  抓取非你親自輸入的 URL 也要再確認,直到 `/clear`(`--resume`、`/compact` 後仍保持)。
- `~/.localcode/net.log` 只記時間、網域、狀態碼。
- `-p` 模式無法詢問:`ask` 模式的聯網一律拒絕;用 `LOCALCODE_NET_MODE=allowlist` 搭配 `allowed_domains`。

## 程式碼索引 / RAG(S5)
```bash
localcode index              # 建立 / 增量更新 .localcode/index.db(可 Ctrl+C 中斷後續傳)
localcode index --rebuild    # 換 embedding 模型後重建;--status 看狀態
```
REPL:`/index`(背景執行)、`/index status`、`/index rebuild`。模型透過 `codebase_search` 工具查詢
(向量 + SQLite FTS5 BM25,RRF 融合);精確字串仍用 `grep`。
- 遵守 `.gitignore`(需 ripgrep 或 git);跳過敏感檔、symlink、二進位、>1MB、lockfile、`node_modules`。
- 建立過索引後,`write_file` / `edit_file` 會自動更新該檔;啟動時背景補抓外部修改。
- 只送往本機或 `allowed_hosts` 內的 embedding 端點。結果內容一律從磁碟重讀。
- nomic 等需要前綴的模型,經 `model use` 啟用時自動套用;否則可設 `[rag] query_prefix / document_prefix`。

## 權限
- 唯讀工具自動允許;`write_file` / `edit_file` / `bash` 詢問 `[y/n/always]`(寫入前顯示 diff)。
- `always` 只涵蓋同一個簡單指令(如 `pytest`、`git status`);含 `;`、`&&`、`|`、重導向的指令,以及
  `python`、`rm`、`find` 等可執行任意動作的程式,只記住完全相同的那一行。
- `.git` 與 `.localcode` 不可由工具寫入(避免植入 git hook);非 UTF-8 檔案拒絕編輯以免損毀。
- 專案設定只能收緊權限模式(例如改成 `plan`),不能自行開啟 `auto-edit`。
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
環境變數:`LOCALCODE_BACKEND/MODE/MAX_STEPS/TOOL_CALL_MODE/CHAT_BASE_URL/CHAT_MODEL/CHAT_API_KEY/EMBED_BASE_URL/EMBED_MODEL/SANDBOX_MODE/NET_MODE/SEARXNG_URL`、`LOCALCODE_HOME`。
專案根目錄的 `LOCALCODE.md` 會加入 system prompt。

## 已知限制
- macOS 的 Docker 無法使用 Metal:compose 內的 llama.cpp 只跑 CPU。建議在主機直接執行 `llama-server`。
- context 快滿時,送出的舊工具輸出會自動省略(session 檔仍保留完整內容);模型需要時會重新讀取。
- `web_fetch` 不走 HTTP(S) proxy(需直連才能驗證目標 IP);只能在需 proxy 的網路關閉聯網。
- prompt injection 無法完全防止:模型仍可能被網頁誤導,請細看確認提示;搜尋查詢會送到外部搜尋引擎。
- `network.mode` 只管 web 工具;host 模式的 bash 仍可自行連網(docker 沙盒無網路)。
- 國際化網域在提示與 allowlist 中以 punycode(`xn--`)表示。
- 容器掛載專案目錄為可寫:容器內程式能改寫專案檔案(`.git`/`.localcode` 除外)。
- 沙盒遮蔽只涵蓋容器啟動時已存在、依檔名判定的敏感檔;其他檔案裡寫死的密鑰遮不到。
- 程式碼索引以固定行數切塊(無 tree-sitter);BM25 對中文查詢效果差,主要靠向量。
- host 模式沒有容器隔離:敏感檔字串檢查與危險指令黑名單都可被 shell 技巧繞過。
- 不支援 Windows;`/compact` 品質取決於模型。
