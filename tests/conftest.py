import pytest

from localcode.agent import Agent
from localcode.config import Config
from localcode.llm import ChatResponse, LLMClient
from localcode.parsing import ToolCall
from localcode.permissions import Permissions
from localcode.tools import Ctx, default_tools


class FakeClient(LLMClient):
    """Replays scripted ChatResponse objects."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None, on_token=None):
        self.calls.append((messages, tools))
        r = self.script.pop(0) if self.script else ChatResponse(content="done")
        if on_token and r.content:
            on_token(r.content)
        return r

    def embed(self, texts):
        return [[0.0] for _ in texts]


def call(name, args="{}", id=""):
    import json
    return ToolCall(name, args if isinstance(args, str) else json.dumps(args), id)


def reply(*calls, content="", finish="stop"):
    return ChatResponse(content=content, tool_calls=list(calls),
                        finish_reason="tool_calls" if calls else finish)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "home"))


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


@pytest.fixture
def make_agent(proj):
    def _make(script, mode="ask", confirm=None, **cfg):
        c = Config(mode=mode, **cfg)
        ctx = Ctx(proj, c)
        return Agent(c, FakeClient(script), ctx, default_tools(), Permissions(mode, confirm))
    return _make
