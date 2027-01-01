"""RL Tutor: a minimal deep agent that teaches reinforcement learning.

Each deep-agent component is marked so you can see where it plugs in:
  1. PLANNING      -> `write_todos` via TodoListMiddleware (added explicitly below)
  2. FILESYSTEM    -> built-in write_file / read_file / ls / edit_file (automatic,
                      virtual by default; we use a real folder backend so you can read outputs)
  3. SUB-AGENTS    -> `subagents=[...]` below, reached through the built-in `task` tool
  4. SYSTEM PROMPT -> `system_prompt=...` below (on top of deepagents' long default prompt)
Custom tool: `run_python` lets the simulator sub-agent verify derivations numerically.
"""
import io
import os
import contextlib
import sys
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.tools import tool


@tool
def run_python(code: str) -> str:
    """Execute Python (numpy available) and return stdout. Use to simulate/verify RL math."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, {})
    except Exception as e:  # return errors so the agent can fix its code
        return f"{buf.getvalue()}\nERROR: {type(e).__name__}: {e}"
    return buf.getvalue() or "(no output)"


derivation_agent = {
    "name": "derivation-agent",
    "description": "Derives RL equations step by step (Bellman, policy gradient, etc.) in clear math.",
    "system_prompt": (
        "You are a careful mathematician. Derive the requested RL result from first "
        "principles, one numbered step at a time, stating each assumption. Use plain-text "
        "math. Finish with a 2-line intuition in physics terms (e.g. energy/path analogies)."
    ),
}

simulation_agent = {
    "name": "simulation-agent",
    "description": "Writes and runs tiny numpy experiments that numerically check an RL result.",
    "system_prompt": (
        "You write short, self-contained numpy simulations (tiny gridworld, bandit, or "
        "2-3 state MDP) with run_python to verify a given RL equation. Report the numbers "
        "and whether they match theory."
    ),
    "tools": [run_python],
}

SYSTEM_PROMPT = """You are an RL tutor for a learner with a physics background.
Workflow for every topic:
1. Use write_todos to plan the lesson.
2. Delegate the math to `derivation-agent` and the numerical check to `simulation-agent`.
3. Save outputs as files: /lesson/derivation.md, /lesson/simulation.md.
4. Assemble /lesson/lesson.md: intuition, derivation, simulation results, key equations, 3 exercises.
Keep your final chat reply to a short summary pointing to the files."""

WORKSPACE = Path(__file__).resolve().parent / "workspace"
(WORKSPACE / "lesson").mkdir(parents=True, exist_ok=True)  # pre-create: avoids a Windows path race

agent = create_deep_agent(
    model=os.environ.get("TUTOR_MODEL", "anthropic:claude-sonnet-4-5"),
    tools=[run_python],
    system_prompt=SYSTEM_PROMPT,
    subagents=[derivation_agent, simulation_agent],
    middleware=[TodoListMiddleware()],  # planning tool (write_todos) is no longer a default
    backend=FilesystemBackend(root_dir=str(WORKSPACE), virtual_mode=True),
)

if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or "the Bellman equation and value iteration"
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": f"Teach me: {topic}"}]},
        stream_mode="updates",
    ):
        for node, update in chunk.items():
            msgs = (update or {}).get("messages") or []
            if not isinstance(msgs, list):
                msgs = getattr(msgs, "value", [])
            for m in msgs:
                for tc in getattr(m, "tool_calls", []) or []:
                    print(f"[{node}] tool call -> {tc['name']}")
                if getattr(m, "type", "") == "ai" and isinstance(m.content, str) and m.content:
                    print(f"\n{m.content}\n")
    print("Done. Open ./workspace/lesson/lesson.md")
