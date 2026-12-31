"use strict";
// All model / tool / file text is inserted with textContent; innerHTML is never used.
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const hash = new URLSearchParams(location.hash.slice(1)).get("token");
if (hash) {
  sessionStorage.setItem("token", hash);
  history.replaceState(null, "", "/");
}
const token = sessionStorage.getItem("token") || "";
const fatal = msg => { $("fatal").textContent = msg; $("fatal").hidden = false; };

async function api(path, body) {
  const res = await fetch("/api/" + path, {
    method: body ? "POST" : "GET",
    headers: { "X-Localcode-Token": token, "Content-Type": "application/json" },
    body: body && JSON.stringify(body),
  });
  if (res.status === 401) fatal("權杖無效或已過期。\n請用終端機印出的完整網址重新開啟。");
  const data = await res.json();
  if (!res.ok) throw Object.assign(new Error(data.error || res.statusText), { data });
  return data;
}
const act = async (path, body) => {
  try { return await api(path, body || {}); } catch (e) { note(e.message, "error"); return null; }
};

// ---- markdown (small, safe subset built from DOM nodes) ----
function inline(parent, text) {
  const re = /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g;
  let at = 0;
  for (const m of text.matchAll(re)) {
    parent.append(text.slice(at, m.index));
    if (m[1]) parent.append(el("code", "", m[1]));
    else if (m[2]) parent.append(el("strong", "", m[2]));
    else {
      const a = el("a", "", m[3]);
      a.href = m[4]; a.title = m[4]; a.target = "_blank"; a.rel = "noopener noreferrer";
      parent.append(a);
    }
    at = m.index + m[0].length;
  }
  parent.append(text.slice(at));
}
function codeBlock(text) {
  const box = el("div", "code"), pre = el("pre", "", text), btn = el("button", "", "複製");
  btn.type = "button";
  btn.onclick = async () => {
    await navigator.clipboard.writeText(text);
    btn.textContent = "已複製";
    setTimeout(() => { btn.textContent = "複製"; }, 1200);
  };
  box.append(pre, btn);
  return box;
}
function markdown(target, src) {
  const out = [], lines = src.split("\n");
  let para = [], list = null;
  const flush = () => {
    if (para.length) { const p = el("p"); inline(p, para.join("\n")); out.push(p); }
    para = []; list = null;
  };
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    let m;
    if (/^\s*```/.test(ln)) {
      flush();
      const body = [];
      while (++i < lines.length && !/^\s*```\s*$/.test(lines[i])) body.push(lines[i]);
      out.push(codeBlock(body.join("\n")));
    } else if ((m = ln.match(/^#{1,6}\s+(.*)/))) {
      flush(); const h = el("h3"); inline(h, m[1]); out.push(h);
    } else if ((m = ln.match(/^\s*(?:([-*])|\d+[.)])\s+(.*)/))) {
      const tag = m[1] ? "ul" : "ol";
      if (!list || list.tagName.toLowerCase() !== tag) { flush(); list = el(tag); out.push(list); }
      const li = el("li"); inline(li, m[2]); list.append(li);
    } else if (/^\s*\|.*\|\s*$/.test(ln)) {
      flush();
      const table = el("table");
      for (let head = true; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i++, head = false) {
        if (/^[\s|:-]+$/.test(lines[i])) continue;
        const tr = el("tr");
        for (const c of lines[i].trim().slice(1, -1).split("|")) {
          const td = el(head ? "th" : "td"); inline(td, c.trim()); tr.append(td);
        }
        table.append(tr);
      }
      i--; out.push(table);
    } else if (!ln.trim()) flush();
    else { if (list) flush(); para.push(ln); }
  }
  flush();
  target.replaceChildren(...out);
}
function diffView(text) {
  const pre = el("pre", "diff");
  for (const ln of text.split("\n")) {
    const c = /^(---|\+\+\+|@@|\()/.test(ln) ? "h" : ln[0] === "+" ? "a" : ln[0] === "-" ? "d" : "";
    pre.append(el("span", c, ln));
  }
  return pre;
}
const isDiff = t => /^(\(new file[^\n]*\n)?--- /.test(t) || t.startsWith("(new file");

// ---- conversation log ----
const log = $("log");
let cards = {}, live = null, liveText = "", frame = 0, stick = true;
log.addEventListener("scroll", () => {
  stick = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  $("bottom").hidden = stick;
});
const follow = () => { if (stick) log.scrollTop = log.scrollHeight; };
new ResizeObserver(follow).observe(log); // a prompt opening below must not hide the last lines
$("bottom").onclick = () => { stick = true; follow(); };
function add(node) {
  log.querySelector(".empty")?.remove();
  log.append(node); follow();
  return node;
}
const note = (text, kind = "") => add(el("div", "note " + kind, text));
function endText() {
  if (frame) { cancelAnimationFrame(frame); frame = 0; }
  if (live) markdown(live, liveText);
  live = null; liveText = "";
}
function onToken(t) {
  if (!live) { if (!t.trim()) return; live = add(el("div", "assistant")); }
  liveText += t;
  if (!frame) frame = requestAnimationFrame(() => { frame = 0; markdown(live, liveText); follow(); });
}
const NAMES = { read_file: "讀取", write_file: "寫入", edit_file: "編輯", list_dir: "列出目錄", glob: "找檔案",
  grep: "搜尋文字", bash: "執行指令", codebase_search: "語意搜尋", todo_write: "待辦", web_search: "搜尋網路", web_fetch: "讀取網頁",
  git_status: "Git 狀態", git_diff: "Git 差異", git_commit: "Git 提交", git_branch: "建立分支" };
function toolCard(name, args) {
  const box = el("details", "tool running"), head = el("summary");
  const main = args.command ?? args.path ?? args.pattern ?? args.query ?? args.url ?? args.message ?? args.name ?? args.commit ?? "";
  const extra = args.pattern && args.path ? ` (${args.path})` : "";
  head.append(el("b", "", NAMES[name] || name || "無效呼叫"), el("code", "", String(main) + extra), el("span", "", "執行中"));
  const body = el("div", "body");
  box.append(head, body);
  return box;
}
const lines = (mark, s) => s.replace(/\n$/, "").split("\n").map(l => mark + l).join("\n");
function argsDiff(name, a) { // for history, where only the arguments are stored
  if (name === "edit_file" && a.old_string) return lines("-", a.old_string) + "\n" + lines("+", a.new_string || "");
  if (name === "write_file" && a.content) return lines("+", a.content);
  return "";
}
function stopCard(box) {
  box.classList.remove("running");
  box.querySelector("summary span").textContent = "已停止";
}
function finishCard(box, name, text) {
  const state = box.querySelector("summary span"), body = box.querySelector(".body");
  const code = text.match(/\[exit code (-?\d+)\]\s*$/);
  const denied = /^denied/.test(text);
  const failed = /^error:/.test(text) || denied || /\[timed out after/.test(text) || (code && code[1] !== "0");
  box.classList.remove("running");
  box.classList.toggle("failed", !!failed);
  state.textContent = denied ? "已拒絕" : code ? `exit ${code[1]}` : failed ? "失敗" : "完成";
  if (!body.querySelector(".diff") || failed) body.append(el("pre", "", text));
  if (failed && !denied) box.open = true;
}

// ---- status, panels ----
let st = {}, busy = "";
function setBusy(kind) {
  busy = kind;
  $("send").hidden = !!kind; $("stop").hidden = !kind || kind === "model";
  $("status").textContent = { turn: "思考中…", compact: "壓縮對話中…", model: "切換模型中…", message: "產生提交訊息中…" }[kind] || "";
  for (const id of ["new", "model", "net"]) $(id).disabled = !!kind;
  commitState();
}
function applyStatus(s) {
  st = { ...st, ...s };
  $("project").textContent = st.project; $("project").title = st.root;
  for (const b of $("modes").children) { b.setAttribute("role", "radio"); b.setAttribute("aria-checked", b.dataset.mode === st.mode); }
  $("net").value = st.net;
  $("taint").hidden = !st.tainted;
  const pct = Math.min(100, Math.round(100 * st.tokens / st.context_tokens));
  $("meter").style.setProperty("--p", pct + "%");
  $("meter").classList.toggle("high", pct >= 80);
  $("meter").lastElementChild.textContent = `context ${pct}%`;
  $("index").textContent = st.index_busy ? "索引更新中…" : st.index_built ? st.index.replace(/\(.*\)$/, "") : "尚未建立索引";
  $("index").title = st.index_message || st.index;
  $("index").classList.toggle("bad", /失敗/.test(st.index_message || ""));
  $("reindex").textContent = st.index_built ? "更新" : "建立"; $("reindex").disabled = st.index_busy;
  $("sandbox").textContent = st.sandbox === "host" ? "⚠ 指令直接在本機執行" : st.docker_ok ? "指令在 Docker 沙盒執行" : "⚠ Docker 未啟動,無法執行指令";
  $("sandbox").classList.toggle("bad", st.sandbox === "host" || !st.docker_ok);
  const todos = $("todos");
  todos.hidden = !st.todos.length || st.todos.every(t => t.status === "done");
  todos.replaceChildren(...st.todos.map(t => el("div", t.status, ({ done: "✓ ", in_progress: "▸ " }[t.status] || "○ ") + t.content)));
  if (s.changes) showChanges(s.changes);
}
const STATUS = { new: "新增", modified: "修改", deleted: "刪除", conflict: "衝突" };
let git = { repo: false, files: [] };
const skipped = new Set(); // files the user unticked
const picked = () => git.files.filter(f => !f.sensitive && f.status !== "conflict" && !skipped.has(f.path)).map(f => f.path);
function gitNote(text, bad = false) { $("git-note").textContent = text; $("git-note").classList.toggle("error", bad); }
function changeRow(c, body, checkbox) {
  const d = el("details"), s = el("summary");
  d.dataset.path = c.path;
  if (checkbox) {
    const box = el("input"); box.type = "checkbox"; box.setAttribute("aria-label", "提交 " + c.path);
    box.disabled = c.sensitive || c.status === "conflict"; box.checked = !box.disabled && !skipped.has(c.path);
    box.onclick = e => e.stopPropagation();
    box.onchange = () => { box.checked ? skipped.delete(c.path) : skipped.add(c.path); commitState(); };
    s.append(box);
  }
  const name = el("b", "", "\u200e" + c.path); name.title = c.path;
  s.append(name, el("small", "", c.sensitive ? "敏感檔,不提交" : STATUS[c.status]), el("ins", "", "+" + c.added), el("del", "", "−" + c.removed));
  if (c.undo) {
    const undo = el("button", "danger", "還原");
    undo.onclick = async e => {
      e.preventDefault();
      if (confirm(`還原 ${c.path} 到這次啟動前的內容?這會丟棄目前內容${c.status === "new" ? "並刪除這個新檔案" : ""}。`)) await act("revert", { path: c.path });
    };
    s.append(undo);
  }
  d.append(s);
  d.addEventListener("toggle", () => { if (d.open && d.children.length === 1) body(d); });
  return d;
}
function commitState() {
  const n = picked().length;
  $("do-commit").textContent = n ? `提交 ${n} 個檔案` : "提交";
  $("do-commit").disabled = !n || !$("commit-msg").value.trim() || !!busy;
  $("suggest").disabled = !n || !!busy;
  for (const id of ["branch", "new-branch"]) $(id).disabled = !!busy;
  $("push").disabled = !!busy || !git.remote || !git.log?.length || (!!git.upstream && !git.ahead);
}
let gitLoad = 0;
async function showChanges(session) {
  let g;
  const turn = ++gitLoad;
  try { g = await api("git"); } catch { return; }
  if (turn !== gitLoad) return; // a newer refresh is on its way
  git = g;
  const list = $("change-list"), open = new Set([...list.querySelectorAll("details[open]")].map(d => d.dataset.path));
  $("git-bar").hidden = $("commit").hidden = !g.repo || !!g.error;
  $("history").hidden = !g.log?.length;
  let rows;
  if (g.repo && !g.error) {
    rows = g.files.map(f => changeRow({ ...f }, async d => {
      try {
        const r = await api("git/diff?path=" + encodeURIComponent(f.path));
        if (d.children.length > 1) return;
        for (const w of r.warnings) d.append(el("p", "hint bad", "⚠ " + w));
        d.append(diffView(r.diff));
      } catch (e) { d.append(el("p", "hint", e.message)); }
    }, true));
    $("branch").replaceChildren(...[...new Set([g.branch, ...g.branches])].map(b => { const o = el("option", "", b); o.value = b; return o; }));
    $("branch").value = g.branch;
    $("push").textContent = g.ahead ? `推送 ↑${g.ahead}` : "推送";
    $("push").title = g.remote || "尚未設定遠端";
    if (g.behind) gitNote(`遠端有 ${g.behind} 個較新的提交,請先在終端機執行 git pull --rebase。`);
    $("history").lastElementChild.replaceChildren(...g.log.map(c => { const r = el("div"); r.append(el("code", "", c.hash), c.subject); r.title = `${c.author} ${c.date}`; return r; }));
  } else {
    rows = session.map(c => changeRow({ ...c, undo: true }, d => d.append(diffView(c.diff)), false));
    gitNote(g.error || "這個專案還沒有使用 Git;以下只列出寫檔工具這次的改動。", !!g.error);
    if (!g.repo) {
      const b = el("button", "", "建立 Git repository");
      b.onclick = () => gitAct("init", {}, "建立 Git repository?缺少 .gitignore 時會一併建立。");
      rows.push(b);
    }
  }
  $("count").textContent = g.repo && !g.error ? g.files.length : session.length;
  $("branch-name").textContent = g.repo && !g.error ? g.branch : "";
  list.replaceChildren(...rows);
  if (g.repo && !g.error && !g.files.length) list.append(el("p", "hint", "沒有未提交的變更。"));
  for (const d of list.querySelectorAll("details")) if (open.has(d.dataset.path)) d.open = true;
  commitState();
}
async function gitAct(what, body, ask) {
  if (ask && !confirm(ask)) return null;
  gitNote("處理中…");
  try { const r = await api("git/" + what, body); gitNote(r.text || ""); return r; }
  catch (e) {
    const w = e.data?.warnings;
    if (w && confirm(`${w.join("\n")}\n\n確定仍要提交?`)) return gitAct(what, { ...body, force: true });
    gitNote(w ? "已取消提交。" : e.message, true); return null;
  }
}
$("commit-msg").oninput = commitState;
$("commit").onsubmit = async e => {
  e.preventDefault();
  if (await gitAct("commit", { paths: picked(), message: $("commit-msg").value })) { $("commit-msg").value = ""; skipped.clear(); }
};
$("suggest").onclick = async () => { if (await gitAct("message", { paths: picked() })) { gitNote("產生訊息中…"); setBusy("message"); } };
$("branch").onchange = () => gitAct("branch", { name: $("branch").value }).then(r => { if (!r) refresh(); });
$("new-branch").onclick = () => { const name = prompt("新分支名稱(從目前提交建立)", "feature/"); if (name) gitAct("branch", { name: name.trim() }); };
$("push").onclick = async () => {
  const r = await gitAct("push", {}, `推送分支 ${git.branch} 到\n${git.remote}?`);
  if (!r) return;
  const link = (await api("git")).compare;
  if (/^https:\/\//.test(link)) { const a = el("a", "", "建立 Pull Request"); a.href = link; a.target = "_blank"; a.rel = "noopener noreferrer"; $("git-note").append("\n", a); }
};
let refreshTimer = 0;
async function refresh() {
  clearTimeout(refreshTimer);
  try { applyStatus(await api("status")); } catch { return; }
  if (st.index_busy) refreshTimer = setTimeout(refresh, 1500);
}
function showPrompt(p) {
  const box = $("prompt");
  box.hidden = !p;
  if (!p) return;
  const name = p.title.split("(")[0];
  const h = el("h2", "", "需要你確認:" + (NAMES[name] || name) + p.title.slice(name.length));
  const acts = el("div", "actions");
  const btn = (label, answer, cls) => {
    const b = el("button", cls, label);
    b.onclick = () => { for (const x of acts.children) x.disabled = true; act("permission", { id: p.id, answer }); };
    acts.append(b);
  };
  btn("允許", "y", "primary"); btn("拒絕", "n", "danger");
  if (["bash", "write_file", "edit_file"].includes(p.title)) btn(name === "bash" ? "允許,同類指令不再詢問" : "允許,此工具不再詢問", "always", "");
  box.replaceChildren(h, isDiff(p.detail) || name === "git_commit" ? diffView(p.detail) : el("pre", "", p.detail), acts);
  $("status").textContent = "等待你的確認";
  follow();
}

// ---- events ----
let lastCard = null, lastSent = "";
function onEvent(e) {
  switch (e.type) {
    case "user": endText(); add(el("div", "user", e.text)); setBusy("turn"); if (!$("title").dataset.set) setTitle(e.text); break;
    case "token": onToken(e.text); break;
    case "retract": if (frame) { cancelAnimationFrame(frame); frame = 0; } live?.remove(); live = null; liveText = ""; break;
    case "info": note(e.text); break;
    case "warn": note(e.text, "warn"); break;
    case "tool_start": endText(); lastCard = cards[e.id] = add(toolCard(e.name, e.args)); break;
    case "diff": if (lastCard) { lastCard.querySelector(".body").append(diffView(e.text)); lastCard.open = true; follow(); } break;
    case "tool_result": {
      endText();
      const c = cards[e.id] || add(toolCard(e.name, {}));
      finishCard(c, e.name, e.text); follow();
      if (["write_file", "edit_file", "todo_write"].includes(e.name)) refresh();
      break;
    }
    case "permission":
      if (lastCard && isDiff(e.detail)) { lastCard.querySelector(".body").append(diffView(e.detail)); }
      showPrompt(e); break;
    case "permission_done": showPrompt(null); if (busy) setBusy(busy); break;
    case "status": refresh(); break;
    case "commit_message": $("commit-msg").value = e.text; gitNote("請檢查訊息後再提交。"); break;
    case "done":
      endText(); showPrompt(null); setBusy("");
      for (const c of log.querySelectorAll(".tool.running")) stopCard(c);
      if (e.status === "interrupted") note("已停止", "warn");
      else if (e.text && e.kind !== "message") note(e.text, ["ok", "length"].includes(e.status) ? "" : "error");
      if (e.status === "error" && e.kind === "turn" && !$("input").value) { $("input").value = lastSent; grow(); }
      if (e.kind === "turn") loadSide(); else if (e.kind === "message") { if (e.status !== "ok") gitNote(e.text || "已停止", true); refresh(); } else load();
      break;
    case "reload": return true;
  }
}
const setTitle = t => { $("title").textContent = t.slice(0, 80) || "新對話"; $("title").dataset.set = t ? "1" : ""; document.title = (t ? t.slice(0, 40) + " · " : "") + "localcode"; };
function sideList(s) {
  $("sessions").replaceChildren(...s.sessions.map(x => {
    const b = el("button", "", x.title);
    b.append(el("small", "", new Date(x.mtime * 1000).toLocaleString("zh-TW", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })));
    if (x.id === s.session) b.setAttribute("aria-current", "true");
    b.onclick = () => { $("side").classList.remove("open"); if (x.id !== st.session) act("session", { id: x.id }); };
    return b;
  }));
  const opts = s.models.includes(s.model) ? s.models : [s.model, ...s.models];
  $("model").replaceChildren(...opts.map(m => { const o = el("option", "", m); o.value = m; return o; }));
  $("model").value = s.model;
}
async function loadSide() { try { const s = await api("state"); sideList(s); applyStatus(s); } catch { /* shown elsewhere */ } }
let after = 0;
async function load() {
  const s = await api("state");
  after = s.seq; cards = {}; lastCard = null; live = null; liveText = ""; stick = true;
  log.replaceChildren();
  sideList(s); applyStatus(s); setBusy(s.busy); showPrompt(null);
  setTitle(s.messages.find(m => m.type === "user")?.text || "");
  for (const m of s.messages) {
    if (m.type === "tool") { const c = add(toolCard(m.name, m.args)), d = argsDiff(m.name, m.args);
      if (d) c.querySelector(".body").append(diffView(d));
      finishCard(c, m.name, m.text); c.open = false; }
    else if (m.type === "user") add(el("div", "user", m.text));
    else markdown(add(el("div", "assistant")), m.text);
  }
  if (!s.messages.length && !s.busy) {
    const box = el("div", "empty"), row = el("div");
    box.append(el("h2", "", s.project), el("p", "", "想在這個專案做什麼?"));
    for (const t of ["介紹這個專案的架構", "找出可能的 bug 並說明", "跑測試並修正失敗的項目"]) {
      const b = el("button", "", t); b.onclick = () => { $("input").value = t; $("input").focus(); grow(); }; row.append(b);
    }
    box.append(row); log.append(box);
  }
  if (s.index_busy) refresh();
}
async function stream() {
  let wait = 500;
  for (;;) {
    try {
      const res = await fetch("/api/events?after=" + after, { headers: { "X-Localcode-Token": token } });
      if (res.status === 401) return fatal("權杖無效或已過期。\n請用終端機印出的完整網址重新開啟。");
      $("fatal").hidden = true; wait = 500;
      const rd = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let buf = "", again = false;
      while (!again) {
        const { value, done } = await rd.read();
        if (done) break;
        buf += value;
        const lines = buf.split("\n"); buf = lines.pop();
        for (const ln of lines) {
          if (!ln) continue;
          const e = JSON.parse(ln);
          after = e.seq;
          if (onEvent(e)) { again = true; break; }
        }
      }
      if (again) { rd.cancel(); await load(); continue; }
    } catch { /* server stopped or network hiccup */ }
    await new Promise(r => setTimeout(r, wait));
    wait = Math.min(wait * 2, 5000);
    if (wait > 2000) fatal("與 localcode 的連線中斷,正在重試…\n如果你已關閉程式,請重新執行 localcode web。");
  }
}

// ---- composer ----
const input = $("input"), list = $("menu-list");
const grow = () => { input.style.height = "auto"; input.style.height = input.scrollHeight + "px"; };
const COMMANDS = {
  "/new": ["開新對話", () => act("session", {})],
  "/compact": ["壓縮對話以節省 context", async () => { if (await act("compact")) setBusy("compact"); }],
  "/index": ["建立或更新程式碼索引", () => act("index")],
  "/reindex": ["重建程式碼索引", () => act("index", { rebuild: true })],
  "/changes": ["顯示變更", () => { $("changes").hidden = false; }],
};
let items = [], sel = 0, lookup = 0;
function showList(next) {
  items = next; sel = 0; list.hidden = !items.length;
  list.replaceChildren(...items.map((it, i) => {
    const li = el("li", "", it.label);
    if (it.hint) li.append(el("small", "", it.hint));
    li.setAttribute("aria-selected", i === 0);
    li.onmousedown = e => { e.preventDefault(); it.pick(); };
    return li;
  }));
}
function move(d) {
  sel = (sel + d + items.length) % items.length;
  [...list.children].forEach((li, i) => { li.setAttribute("aria-selected", i === sel); if (i === sel) li.scrollIntoView({ block: "nearest" }); });
}
const clear = () => { input.value = ""; grow(); showList([]); };
input.addEventListener("input", async () => {
  grow();
  const id = ++lookup, head = input.value.slice(0, input.selectionStart);
  if (/^\/\w*$/.test(input.value)) {
    return showList(Object.entries(COMMANDS).filter(([k]) => k.startsWith(input.value))
      .map(([k, [hint, run]]) => ({ label: k, hint, pick: () => { clear(); run(); } })));
  }
  const m = head.match(/(?:^|\s)@([^\s@]*)$/);
  if (!m) return showList([]);
  let found = [];
  try { found = await api("files?q=" + encodeURIComponent(m[1])); } catch { /* ignore */ }
  if (id !== lookup) return;
  showList(found.map(f => ({ label: f, pick: () => {
    const start = head.length - m[1].length - 1;
    input.setRangeText("`" + f + "` ", start, head.length, "end"); showList([]); input.focus(); grow();
  } })));
});
input.addEventListener("keydown", e => {
  if (e.isComposing || e.keyCode === 229) return; // Enter confirms IME text, it must not send
  if (!list.hidden) {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); return move(e.key === "ArrowDown" ? 1 : -1); }
    if (e.key === "Enter" || e.key === "Tab") { e.preventDefault(); return items[sel].pick(); }
    if (e.key === "Escape") { e.stopPropagation(); return showList([]); }
  }
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("form").requestSubmit(); }
});
input.addEventListener("blur", () => showList([]));
$("form").onsubmit = async e => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text || busy) return;
  if (COMMANDS[text]) { clear(); return COMMANDS[text][1](); }
  lastSent = text; stick = true;
  if (await act("message", { text })) clear();
};
$("stop").onclick = () => { $("status").textContent = "停止中…"; act("stop"); };
document.addEventListener("keydown", e => { if (e.key === "Escape" && busy === "turn") $("stop").click(); });
$("new").onclick = () => { $("side").classList.remove("open"); act("session", {}); };
$("modes").onclick = e => { if (e.target.dataset.mode) act("mode", { mode: e.target.dataset.mode }); };
$("net").onchange = () => act("net", { mode: $("net").value }).then(r => r || refresh());
$("model").onchange = async () => {
  const id = $("model").value;
  if (confirm(`切換到 ${id}?會重新啟動推論服務並測試,失敗會自動還原。`) && await act("model", { id })) setBusy("model");
  else $("model").value = st.model;
};
$("reindex").onclick = () => act("index");
$("meter").onclick = () => { if (!busy && confirm("壓縮對話?較早的內容會以摘要取代。")) COMMANDS["/compact"][1](); };
$("toggle-changes").onclick = () => { $("changes").hidden = !$("changes").hidden; };
$("close-changes").onclick = () => { $("changes").hidden = true; };
$("menu").onclick = e => { e.stopPropagation(); $("side").classList.toggle("open"); };
document.querySelector("main").addEventListener("click", () => $("side").classList.remove("open"));

if (!token) fatal("缺少權杖。\n請用終端機印出的完整網址開啟。");
else load().then(() => { input.focus(); stream(); }).catch(e => fatal("無法載入:" + e.message));
