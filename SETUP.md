# localcode 安裝指南

從零到「用本地模型改程式、測試、提交、推送」。支援 Linux、macOS、Windows 的 WSL2。
請用**一般使用者**執行,不要用 root。

## 1. 安裝必要工具

| 工具 | 用途 | Ubuntu / WSL2 | macOS |
|---|---|---|---|
| uv | 執行 localcode(會自動準備 Python) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `brew install uv` |
| Docker | 隔離執行模型下的指令 | [Docker Engine](https://docs.docker.com/engine/install/)(含 compose v2.24+) | Docker Desktop |
| Git、ripgrep | 版本控制、搜尋 | `sudo apt install git ripgrep` | `brew install git ripgrep` |

Linux 需讓目前使用者能用 Docker(執行後重新登入;此群組等同 root 權限):

```bash
sudo usermod -aG docker $USER
```

## 2. 安裝 localcode

```bash
git clone https://github.com/naksnake/local-coding-agent.git
```
> 程式尚未合併到 `main` 之前,請加上 `-b claude/serene-lamport-no2nal`。

```bash
cd local-coding-agent
```
```bash
uv tool install --editable .
```

`--editable` 不可省略:`localcode up` 會用到這個資料夾裡的 `deploy/`,所以也不要刪除它。
若找不到 `localcode` 指令,執行 `uv tool update-shell` 後重開終端機。

## 3. 建立沙盒映像

```bash
docker build -t localcode-sandbox deploy/sandbox
```

公司網路需要 proxy 時:

```bash
docker build --build-arg http_proxy=http://proxy:3128 --build-arg https_proxy=http://proxy:3128 -t localcode-sandbox deploy/sandbox
```

映像以 Ubuntu 24.04 為基底,內含 Python 3.12、pytest、Node.js 18、npm、git、ripgrep(約 670 MB)。
專案需要其他工具或套件(Go、Java、`pip install …`)時,加進 `deploy/sandbox/Dockerfile` 再重新 build;
沙盒沒有網路,執行期間無法安裝套件。

## 4. 啟動模型(二選一)

### A. 直接執行 llama-server(最簡單;Mac 請用這個)

先安裝 [llama.cpp](https://github.com/ggml-org/llama.cpp)(macOS:`brew install llama.cpp`)。首次執行會自動下載模型:

```bash
llama-server -hf Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M --jinja -c 16384 --host 127.0.0.1 --port 8080
```

`--jinja` 必須加,否則模型無法呼叫工具。這個方式不需要設定檔。

### B. 由 localcode 自動設定(Linux:NVIDIA 或 AMD 顯示卡)

先確認驅動:

| 顯示卡 | 需要 |
|---|---|
| NVIDIA | 驅動(`nvidia-smi` 能執行)與 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| AMD Radeon(獨顯或內顯) | Linux 內建的 amdgpu 驅動即可;以 Vulkan 加速,不需安裝 ROCm |

看偵測結果與建議(不會修改任何東西):

```bash
localcode hw
```

套用。會顯示建議的加速方式、模型、量化、context 與 GPU offload,確認後寫入設定,並詢問是否下載、啟用模型:

```bash
localcode init
```

完全不詢問、連模型一起下載並啟用:

```bash
localcode init --yes --models
```

之後開機用 `localcode up`,停止用 `localcode down`。換模型用 `localcode model use <id>`(失敗會自動還原)。

建議的規則:

- 同時有 AMD 內顯與 NVIDIA 獨顯(常見於筆電)時使用 NVIDIA;AMD 獨顯與內顯並存時使用獨顯。
- 選「放得進顯示記憶體的最大模型」;同一個模型優先加大 context(到 32768),其次才是較高的量化。
- AMD 內顯與純 CPU 只建議 7B 模型:更大的放得下,但會慢到難以使用。
- 記憶體不夠時改為部分 offload(`-ngl` 設為放得下的層數),並提示速度較慢。
- WSL2 內只能使用 NVIDIA。AMD 顯示卡請在 Windows 原生執行 Vulkan 版 llama-server。
- 偵測有誤時可覆寫後重跑:`LOCALCODE_GPU_VENDOR=nvidia|amd|none`、`LOCALCODE_VRAM_GB`、`LOCALCODE_RAM_GB`。

## 5. 設定 Git

身分(沒設定過才需要):

```bash
git config --global user.name "你的名字"
```
```bash
git config --global user.email "you@example.com"
```

推送用你平常的 Git 認證,localcode 不會詢問或保存密碼。先確認在專案目錄能成功執行:

```bash
git push --dry-run
```

失敗的話,GitHub 最簡單的方式是安裝 [GitHub CLI](https://cli.github.com) 後執行 `gh auth login`(選 HTTPS 並同意設定 Git)。
使用 SSH 且金鑰有密碼時,先執行 `ssh-add`。

## 6. 檢查

在**你的專案目錄**執行:

```bash
localcode doctor
```

「Docker」「沙盒映像」「GPU」「Chat 服務」「Tool calling」「git」「Git repository」應為 ✓
(沒有顯示卡時「GPU」會是 `!`)。
「Embedding」「索引」「SearXNG」是選用功能,出現 `!` 可以忽略。每個 ✗ 下面都有修復方式。

## 7. 開始使用

```bash
localcode web --open
```

或用終端機介面:`localcode`。

### 一次完整的 Git 開發流程

1. 開「變更」面板,按**新分支**(或直接請模型開)。
2. 描述工作,例如「修好折扣計算並跑測試」。每次改檔先看 diff 再按允許;不想逐次確認可切到**自動編輯**。
3. 在「變更」面板檢查每個檔案。不要的取消勾選,或按**還原**。
4. 按**產生訊息**,修改後按**提交**。也可以直接請模型「提交這次修改」,它會先讓你確認內容。
5. 按**推送**。遠端是 GitHub / GitLab 時會出現**建立 Pull Request** 連結。

| 終端機指令 | 作用 |
|---|---|
| `/git`、`/git init` | 狀態;把目前專案變成 repository |
| `/diff [檔案]` | 未提交的變更 |
| `/branch [名稱]` | 列出、切換或建立分支 |
| `/commit [訊息]` | 提交所有變更(敏感檔除外);省略訊息由模型產生 |
| `/push` | 推送目前分支 |

### Git 的安全規則

- 模型每次提交、開分支都要你同意,沒有「不再詢問」;模型**不能推送**。推送永遠不會 force。
- `.env`、私鑰等敏感檔不顯示內容、不可提交;內容疑似含密鑰時,提交前一定會警告並再次確認。
- **Git hooks 預設不執行**,因為 hook 會在你的主機上跑,而 `.husky/` 之類的檔案模型改得到。
  信任後可開啟(Git LFS 使用者需要開,否則大檔不會上傳):
  ```toml
  # ~/.localcode/config.toml
  [git]
  run_hooks = true
  ```
- repo 的 `.git/config` 若含會執行程式的設定,會拒絕操作並告訴你如何信任它。
- 合併衝突、rebase、pull 請在一般終端機處理。

## 8. 選用功能

**語意搜尋**:另開終端機啟動 embedding 模型,再到專案目錄建立索引。

```bash
llama-server -hf nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0 --embeddings --pooling mean -c 2048 -b 2048 -ub 2048 --host 127.0.0.1 --port 8081
```
```bash
localcode index
```

這個模型需要前綴,請在建立索引**之前**加入 `~/.localcode/config.toml`:

```toml
[rag]
query_prefix = "search_query: "
document_prefix = "search_document: "
```

**網路搜尋**(需先完成 `localcode init`):`localcode up --search`。

**專案說明**:在專案根目錄建立 `LOCALCODE.md`,寫下架構、測試指令、程式風格,模型每次都會讀。

**從其他電腦使用網頁介面**:

```bash
ssh -L 8765:127.0.0.1:8765 user@host
```

## 9. 疑難排解

| 症狀 | 處理 |
|---|---|
| `Docker is not available` | 啟動 Docker;Linux 確認已加入 `docker` 群組並重新登入 |
| `failed to start sandbox container` | 沙盒映像還沒 build,回到第 3 步 |
| `NVIDIA Container Toolkit` ✗ | 安裝後執行 `sudo nvidia-ctk runtime configure --runtime=docker`,再 `sudo systemctl restart docker` |
| `GPU 設定` 顯示與硬體不符 | 重新執行 `localcode init` |
| `Tool calling` ✗ | llama-server 加 `--jinja`;仍失敗就換模型,或設 `tool_call_mode = "text"` |
| 回覆中斷、提示 context 超限 | 按 context 用量壓縮對話,或加大 `-c` 並同步設定 `context_tokens` |
| 網頁顯示「權杖無效」 | 重新啟動後網址會變,請用終端機最新印出的網址 |
| 推送「認證失敗」 | 回到第 5 步,先讓 `git push --dry-run` 成功 |
| 推送「遠端有較新的提交」 | 在終端機 `git pull --rebase` 後再推送 |
| 變更面板出現一堆套件檔案 | 把 `node_modules/`、`.venv/` 等加進 `.gitignore` |
| 指令找不到套件 | 加進沙盒 Dockerfile 重新 build(沙盒沒有網路) |

## 更新與移除

更新:在 localcode 資料夾執行 `git pull`,再執行 `uv tool install --editable . --force`。
移除:`uv tool uninstall localcode`;設定、對話與模型都在 `~/.localcode`,確定不需要再刪除。
