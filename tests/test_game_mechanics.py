"""Basic integration tests for core game mechanics."""

import queue

import pytest

from among_us_environment import AmongUsEnvironment


@pytest.fixture
def game_env():
    q = queue.Queue()
    env = AmongUsEnvironment(q)
    env.apply_config({
        "kill_cooldown_seconds": 30.0,
        "max_emergency_meetings": 1,
        "discussion_rounds": 1,
        "discussion_seconds": 5.0,
        "voting_seconds": 5.0,
        "results_seconds": 2.0,
    })
    env.register_player("agent_a", "#0000ff", "Cafeteria", "crewmate")
    env.register_player("agent_b", "#ffff00", "Cafeteria", "crewmate")
    env.register_player("agent_c", "#00ff00", "Cafeteria", "impostor")
    return env


def test_task_completion_crew_win(game_env):
    env = game_env
    env.tasks = {
        "only_task": {
            "room": "Cafeteria",
            "duration": "1",
            "status": "completed",
            "completed_by": "agent_a",
            "started_by": None,
            "started_at": None,
        }
    }
    assert env.all_tasks_completed()
    env._check_win_condition()
    assert env.winner == "Crewmates"


def test_kill_requires_impostor_role(game_env):
    env = game_env
    env.players["agent_a"]["room"] = "Electrical"
    env.players["agent_b"]["room"] = "Electrical"
    result = env.kill_player("agent_a", "agent_b")
    assert not result["ok"]
    assert "impostor" in result["reason"]


def test_kill_with_witnesses(game_env):
    env = game_env
    for pid in ("agent_a", "agent_b", "agent_c"):
        env.players[pid]["room"] = "Electrical"
    result = env.kill_player("agent_c", "agent_a")
    assert result["ok"]
    assert "agent_b" in result["witnesses"]
    assert env.agent_inboxes["agent_b"]


def test_emergency_meeting_limit(game_env):
    env = game_env
    assert env.call_meeting("agent_a", reason="suspicious activity")
    env.meeting = None
    assert not env.call_meeting("agent_b", reason="another meeting")


def test_body_report_bypasses_meeting_limit(game_env):
    env = game_env
    env.call_meeting("agent_a", reason="suspicious")
    env.meeting = None
    env.players["agent_b"]["alive"] = False
    env.players["agent_b"]["room"] = "Cafeteria"
    result = env.report_body("agent_a", "agent_b")
    assert result["ok"]


def test_get_current_room_tuple_order(game_env):
    env = game_env
    bounds = env.rooms["Cafeteria"]
    x = (bounds[0] + bounds[1]) / 2
    y = (bounds[2] + bounds[3]) / 2
    assert env.get_current_room(x, y) == "Cafeteria"
