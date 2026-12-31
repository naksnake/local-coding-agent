"""Turn detected hardware into a concrete setup: acceleration, model, quantization, context
size and GPU offload. Used by `localcode hw` (show) and `localcode init` (apply)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .catalog import Entry
from .config import home_dir
from .hw import HW
from .models import RANK, Rec, estimate, judge, offload_layers, recommend

ACCEL = {"nvidia": "cuda", "amd": "vulkan", "apple": "host", "cpu": "cpu"}
ACCEL_LABEL = {"cuda": "NVIDIA CUDA(llama.cpp server-cuda 映像)",
               "vulkan": "Vulkan(llama.cpp server-vulkan 映像,Mesa 驅動)",
               "host": "Metal(在主機直接執行 llama-server;Docker 無法使用 Metal)",
               "cpu": "僅 CPU"}
SLOW_MAX_PARAMS_B = 8.0  # shared-memory graphics and CPUs: bigger models fit but crawl
PREREQ = {
    "cuda": ["需要 NVIDIA 驅動與 NVIDIA Container Toolkit(`localcode doctor` 會檢查)。"],
    "vulkan": ["主機只需 amdgpu 核心驅動(Linux 內建);容器會掛載 /dev/dri。",
               "想改用 ROCm:在 deploy/.env 設 LLAMACPP_IMAGE=ghcr.io/ggml-org/llama.cpp:server-rocm,"
               "並自行加掛 /dev/kfd。"],
    "host": [], "cpu": ["沒有 GPU 加速,回應會很慢;建議只做小範圍修改。"],
}


@dataclass
class Plan:
    hw: HW
    backend: str = "llama.cpp"
    accel: str = "cpu"
    chat: Rec | None = None
    ctx: int = 16384
    chat_ngl: int = 0
    embed: Rec | None = None
    embed_ngl: int = 0
    notes: list[str] = field(default_factory=list)

    def answers(self, sandbox: str = "docker", models_dir: str | None = None) -> dict:
        """Values for ops.render_env / ops.render_config."""
        compose = "cpu" if self.accel == "host" else self.accel
        return {"backend": self.backend, "accel": compose, "ctx": str(self.ctx),
                "chat_ngl": self.chat_ngl, "embed_ngl": self.embed_ngl,
                "models_dir": models_dir or str(home_dir() / "models"),
                "chat_file": "chat.gguf", "embed_file": "embed.gguf", "sandbox": sandbox,
                "vllm_model": "Qwen/Qwen2.5-Coder-7B-Instruct", "vllm_parser": "hermes"}

    def host_command(self) -> str:
        if not self.chat:
            return ""
        e = self.chat.entry
        return (f"llama-server -hf {e.hf_repo}:{self.chat.quant} --jinja -c {self.ctx} "
                f"-ngl {self.chat_ngl} --host 127.0.0.1 --port 8080")


def _fit(hw: HW, e: Entry, quant: str, ctx: int) -> Rec:
    w, kv, ov = estimate(e, quant, ctx, "llama.cpp")
    verdict, why = judge(hw, w + kv + ov, "llama.cpp")
    return Rec(e, quant, w, kv, ov, verdict, why)


def _pick_chat(hw: HW, catalog: dict[str, Entry]) -> tuple[Rec | None, int, list[str]]:
    slow = hw.shared or hw.kind == "cpu"
    chats = [e for e in catalog.values() if e.role == "chat" and e.quants
             and (not slow or e.params_b <= SLOW_MAX_PARAMS_B)]
    by_quality = sorted(chats, key=lambda e: -e.params_b)

    def best(ctx: int, verdict: str) -> Rec | None:
        for e in by_quality if verdict == "ok" else reversed(by_quality):
            quants = sorted(e.quants, key=lambda q: -e.quants[q].size_gb)
            for q in quants if verdict == "ok" else reversed(quants):
                r = _fit(hw, e, q, ctx)
                if r.verdict == verdict:
                    return r
        return None

    if r := best(16384, "ok"):
        # same model: a larger context is worth more than a larger quantization
        for q in sorted(r.entry.quants, key=lambda q: -r.entry.quants[q].size_gb):
            big = _fit(hw, r.entry, q, 32768)
            if big.verdict == "ok" and not slow:
                return big, 32768, []
        return r, 16384, []
    if r := best(8192, "ok"):
        return r, 8192, ["記憶體只夠 8192 context:長對話容易超限,請常用壓縮或開新對話。"]
    if r := best(16384, "tight") or best(8192, "tight"):
        ctx = 16384 if _fit(hw, r.entry, r.quant, 16384).verdict == "tight" else 8192
        return r, ctx, [] if hw.kind == "cpu" else ["模型無法完全放進 GPU 記憶體,部分由 CPU 執行,速度慢。"]
    return None, 16384, ["記憶體不足以執行 catalog 內的任何 chat 模型。"]


def make_plan(hw: HW, catalog: dict[str, Entry]) -> Plan:
    plan = Plan(hw, accel=ACCEL[hw.kind], notes=[*hw.notes, *PREREQ[ACCEL[hw.kind]]])
    plan.chat, plan.ctx, notes = _pick_chat(hw, catalog)
    plan.notes += notes
    if hw.shared:
        plan.notes.append("內顯與系統共用記憶體,速度接近 CPU;因此只建議小模型。")
    if plan.chat:
        plan.chat_ngl = offload_layers(hw, plan.chat.entry, plan.chat.quant, plan.ctx)
    embeds = [r for r in recommend(replace(hw, kind="cpu", vram_gb=0, shared=False), catalog,
                                   "llama.cpp") if r.entry.role == "embedding" and r.verdict != "no"]
    plan.embed = min(embeds, key=lambda r: (RANK[r.verdict], r.need_gb), default=None)
    # The embedding model joins the GPU only if the chat model still fits next to it.
    dedicated = hw.kind in ("nvidia", "amd") and not hw.shared
    if plan.embed and plan.chat and dedicated and plan.chat.verdict == "ok" and \
            judge(hw, plan.chat.need_gb + plan.embed.need_gb, "llama.cpp")[0] == "ok":
        plan.embed_ngl = 99
    return plan


def format_plan(plan: Plan) -> str:
    out = [f"推論後端:{plan.backend}", f"加速方式:{ACCEL_LABEL[plan.accel]}"]
    if plan.chat:
        r = plan.chat
        layers = "全部" if plan.chat_ngl >= r.entry.layers else f"{plan.chat_ngl}/{r.entry.layers} 層"
        out += [f"Chat 模型:{r.entry.id}({r.quant},約 {r.weights_gb:.1f} GB)",
                f"  context {plan.ctx};GPU offload {layers if plan.chat_ngl else '無'};{r.reason}"]
    else:
        out.append("Chat 模型:無合適選項")
    if plan.embed:
        out.append(f"Embedding 模型:{plan.embed.entry.id}(" + ("GPU" if plan.embed_ngl else "CPU") + ")")
    out += [f"注意:{n}" for n in plan.notes]
    return "\n".join(out)
