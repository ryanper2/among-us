
import argparse
import asyncio
import os
from datetime import datetime
from pathlib import Path
import tkinter as tk
import threading

import yaml

from among_us_environment import env, ui_queue
import dashboard as dsb
import agent as agt

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_llm_settings(config: dict, cli_provider, cli_model):
    llm_cfg = config.get("llm", {})
    provider = cli_provider or os.environ.get("LLM_PROVIDER") or llm_cfg.get("provider")
    model = cli_model or os.environ.get("LLM_MODEL") or llm_cfg.get("model")
    if model in (None, "null", ""):
        model = None
    return provider, model


async def run_game_simulation(config: dict, provider, model):
    """Main game loop: environment physics + ADK LLM agent cognition."""
    game_cfg = config.get("game", {})
    env.apply_config(game_cfg)

    start_room = game_cfg.get("start_room", "Cafeteria")
    players = config.get("players", [])

    if not players:
        raise ValueError("No players defined in config.yaml")

    agents = []
    for player in players:
        env.register_player(
            player["id"],
            player["color"],
            start_room=start_room,
            role=player["role"],
            speed=float(player.get("speed", 10.0)),
        )
        runner = agt.ADKAgentRunner(
            agent_id=player["id"],
            role=player["role"],
            cognition_throttle=float(player.get("cognition_throttle", 3.0)),
            provider=provider,
            model_name=model,
        )
        agents.append(runner.start_cognitive_loop())

    await asyncio.gather(env.run_loop(), *agents)


def launch_simulation_thread(config: dict, provider, model):
    """Launch simulation in a background thread with its own event loop."""
    env.log_event("START", "SYSTEM", {})

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(run_game_simulation(config, provider, model))
    finally:
        env.log_file_close()


if __name__ == "__main__":
    config = load_config()

    parser = argparse.ArgumentParser(description="Among Us LLM simulation")
    parser.add_argument(
        "--config",
        default=str(CONFIG_PATH),
        help="Path to YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--provider",
        choices=[
            "gemini", "ollama_2", "ollama", "openrouter", "openrouter_0",
            "openrouter_1", "openrouter_2", "openrouter_3", "litellm",
        ],
        default=None,
        help="LLM backend (overrides config and LLM_PROVIDER env var).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model id for the chosen provider (overrides config and LLM_MODEL env var).",
    )
    cli_args = parser.parse_args()

    if cli_args.config != str(CONFIG_PATH):
        config = load_config(Path(cli_args.config))

    provider, model = resolve_llm_settings(config, cli_args.provider, cli_args.model)
    if provider:
        os.environ["LLM_PROVIDER"] = provider
    if model:
        os.environ["LLM_MODEL"] = model

    # Start a fresh log file per run, named with the launch date-time
    # (e.g. "logs/260613_1430.log") so runs don't overwrite each other.
    log_dir = Path(config.get("logging", {}).get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = str(log_dir / f"{datetime.now().strftime('%y%m%d_%H%M')}.log")
    env.log_file(log_file)
    env.log_event("SYSTEM START", "SYSTEM", {"provider": provider, "model": model})

    t = threading.Thread(
        target=launch_simulation_thread,
        args=(config, provider, model),
        daemon=True,
    )
    t.start()

    root = tk.Tk()
    app = dsb.Dashboard(root, ui_queue, env)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
