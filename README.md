# Among Us Autonomous Agent Simulation

A multi-agent Among Us simulation where LLM-driven agents play via tool calls against a shared game environment, with a live Tkinter dashboard.

The motivation was to replicate the original paper at https://arxiv.org/html/2603.26635v1#abstract1


## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add API keys if not using local Ollama
```

For Ollama (default provider):

```bash
ollama pull gemma3:4b
```

## Run

```bash
source venv/bin/activate
python play.py
```

### Options

```bash
python play.py --provider ollama --model ollama/gemma3:4b
python play.py --config config.yaml
```

## Configuration

Edit [`config.yaml`](config.yaml) to change players, roles, speeds, meeting timings, kill cooldown, and LLM defaults.

## Architecture

- **`play.py`** — entry point; loads config, starts sim thread + dashboard
- **`among_us_environment.py`** — game state, physics loop, meetings, tasks
- **`agent.py`** — ADK LLM agent wrapper and cognitive loops
- **`tools.py`** — LLM-callable game actions
- **`skill.py`** — system instructions and per-cycle prompts
- **`rooms.py`** / **`tasks.py`** — static map and task definitions
- **`dashboard.py`** — Tkinter live telemetry UI

## Tests

```bash
pytest tests/ -v
```
