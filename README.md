<div align="center">

# 🧠 RL Tutor — a Deep Agent you can watch think

**A hands-on demo of LangChain's [Deep Agents](https://github.com/langchain-ai/deepagents) that teaches reinforcement learning with a physicist's intuition — with a live UI that shows every reasoning step, tool call, sub-agent hand-off and file write.**

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![deepagents](https://img.shields.io/badge/deepagents-0.7.x-1C3C3C)
![LangGraph](https://img.shields.io/badge/built%20on-LangGraph-8A63D2)
![Models](https://img.shields.io/badge/models-Gemini%20%7C%20Claude-4285F4)

<img src="docs/ui-screenshot.jpg" alt="Live trace UI" width="860">

<sub>The live trace UI mid-run on "Exploration vs exploitation": timeline on the left; plan, files and the typeset lesson on the right.</sub>

</div>

---

## ✨ What is this?

You type a topic ("policy gradient theorem"). The agent **plans**, **delegates** the math and the numerical check to two **sub-agents**, **saves** its work as files, and **assembles** a lesson (intuition → derivation → simulation → key equations → exercises). The UI streams each step live so you can learn *how a deep agent works* while it teaches you RL.

## 🧩 The four pillars of a Deep Agent

| # | Pillar | What it does here | Where in the code |
|---|--------|-------------------|-------------------|
| 📋 | **Planning** | Writes & ticks off a to-do list with `write_todos` | `middleware=[TodoListMiddleware()]` in [`rl_tutor.py`](rl_tutor.py) |
| 🗂️ | **File system** | Scratch memory: `write_file`, `read_file`, `ls`, `edit_file` → saved to `workspace/` | `backend=FilesystemBackend(...)` |
| 🤖 | **Sub-agents** | `derivation-agent` (math) and `simulation-agent` (numpy checks) via the `task` tool | `subagents=[...]` |
| 📜 | **System prompt** | Tells the agent the lesson workflow, on top of deepagents' long default prompt | `system_prompt=SYSTEM_PROMPT` |

## 🔄 How a run flows

```mermaid
flowchart TD
    U([🧑 You: "Teach me the Bellman equation"]) --> M
    subgraph M[🧠 Main deep agent]
        P[📋 write_todos<br/>plan the lesson] --> D1
        D1[🤖 task → derivation-agent] --> D2[🤖 task → simulation-agent]
        D2 --> A[📝 assemble lesson.md]
    end
    D1 -. derives equations .-> DA[[derivation-agent<br/>step-by-step math]]
    D2 -. runs numpy .-> SA[[simulation-agent<br/>run_python tool]]
    DA --> F[(🗂️ workspace/lesson/derivation.md)]
    SA --> G[(🗂️ workspace/lesson/simulation.md)]
    A --> H[(🗂️ workspace/lesson/lesson.md)]
    M == SSE stream ==> UI[🖥️ Live trace UI]
```

## 🖥️ The live UI at a glance

A **landing page** introduces the four pillars, then the **trace view** shows the run: a live activity line, counters, a Stop button, a collapsible timeline, and a viewer that typesets the lesson's math with KaTeX (copy / download buttons included).

```mermaid
flowchart LR
    subgraph Browser
      T[Timeline<br/>reasoning · plan · delegate · tool · result]
      S[Plan + progress bar]
      Fi[Files]
      V[Rendered lesson]
    end
    Agent[agent.stream<br/>updates + subgraphs] --> Srv[ui_server.py<br/>events_from_chunk] -- Server-Sent Events --> Browser
```

| Card | Meaning |
|------|---------|
| 🔵 **REASONING** | What the model says between actions |
| 🔵 **PLAN** | To-do list updates (also drives the progress bar) |
| 🟣 **DELEGATE** | Main agent hands a task to a sub-agent |
| 🟠 **CODE / FILE / TOOL** | Tool calls with their arguments |
| 🟢 **RESULT** / 🔴 **ERROR** | Tool output, attached to the call that made it |

---

## 🚀 Setup guide

### 1. Prerequisites
- **Python 3.12+** and [**uv**](https://docs.astral.sh/uv/) (`pip install uv` or see the uv docs)
- An API key for **one** of: Google Gemini ([AI Studio](https://aistudio.google.com/apikey)) or Anthropic ([console](https://console.anthropic.com))

### 2. Clone & install
```powershell
git clone https://github.com/hashamsilliconnexus41225-lab/DeepAgent101.git
cd DeepAgent101
uv sync
```

### 3. Set your key (never commit it)
<details open><summary><b>Google Gemini</b> (PowerShell)</summary>

```powershell
$env:GOOGLE_API_KEY = "your-key"
$env:TUTOR_MODEL    = "google_genai:gemini-3.5-flash-lite"
```
</details>

<details><summary><b>Anthropic Claude</b> (PowerShell)</summary>

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
$env:TUTOR_MODEL       = "anthropic:claude-sonnet-4-5"
```
</details>

<details><summary>macOS / Linux</summary>

```bash
export GOOGLE_API_KEY=your-key
export TUTOR_MODEL=google_genai:gemini-3.5-flash-lite
```
</details>

### 4. Run it

**With the live UI (recommended)**
```powershell
uv run python ui_server.py
```
Open <http://localhost:8000>, pick an example topic or type your own, press **Teach me**.

**No API key? Try the scripted demo**
```powershell
uv run python ui_server.py --demo
```

**Plain terminal, no UI**
```powershell
uv run python rl_tutor.py "policy gradient theorem"
```

Results land in `workspace/lesson/` (`derivation.md`, `simulation.md`, `lesson.md`).

---

## 📁 Project layout

```
.
├── rl_tutor.py      # the deep agent: prompt, sub-agents, tools, planning, files
├── ui_server.py     # tiny stdlib server: streams agent events over SSE (+ --demo mode)
├── index.html       # the trace UI (no build step, no dependencies)
├── docs/            # screenshots
├── workspace/       # agent output (git-ignored)
├── pyproject.toml   # dependencies (managed by uv)
└── .env.example     # which variables to set
```

## 🛠️ Make it yours

- **Change the teacher's style** → edit `SYSTEM_PROMPT` in `rl_tutor.py`.
- **Add a specialist** → append a dict to `subagents=[...]` (e.g. a `quiz-agent`).
- **Add a tool** → write a `@tool` function and pass it via `tools=[...]`.
- **Switch domains** → swap the prompt and sub-agents for physics (pendulum, heat equation), paper analysis, etc. The UI doesn't care.

## ⚠️ Notes & gotchas

- `write_todos` is **not** a default tool in deepagents 0.7.x — this project adds it explicitly with `TodoListMiddleware`.
- `run_python` executes model-written code with `exec` on your machine. Fine for a local demo; sandbox it before exposing it to anyone else.
- Lighter models (e.g. Flash Lite) sometimes make loose analogies or send malformed tool args — the trace UI makes those recoveries visible. Always sanity-check the math.
- On Windows the lesson folder is pre-created at startup to avoid a path race in the file backend.

## 📚 Learn more

- [Deep Agents repo](https://github.com/langchain-ai/deepagents) · [LangGraph](https://langchain-ai.github.io/langgraph/)

---

<div align="center"><sub>Built as a learning project — watch the agent, then read the code.</sub></div>
