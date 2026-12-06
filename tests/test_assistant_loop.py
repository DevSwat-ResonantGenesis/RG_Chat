import importlib.util, pathlib, sys, types

# Load collapse_repeat without importing the app's runtime deps (rg_llm, db).
src = pathlib.Path(__file__).resolve().parents[1] / "app" / "assistant" / "loop.py"
code = src.read_text().split("async def run(")[0]
mod = types.ModuleType("loop_part")
exec(compile(code.replace("from rg_llm.models import LLMRequest, StreamEventType\n", "")
             .replace("from ..domain.provider.facade import _ALIASES, _llm_client\n", "")
             .replace("from . import prompt, tools\n", ""), str(src), "exec"), mod.__dict__)


def test_collapses_exact_double():
    block = "I can set that up, but I need your explicit confirmation first.\n\nPlan:\n- Name: Weekly digest\n- Schedule: Mondays"
    assert mod.collapse_repeat(block + "\n" + block) == block
    assert mod.collapse_repeat(block + block) == block


def test_keeps_normal_text():
    t = "Alice is second oldest. " * 1 + "Order: Dave > Alice > Bob > Carol. Alice is second oldest because Dave is older."
    assert mod.collapse_repeat(t) == t.strip()
