"""LLM instruction and prompt builders for Among Us agents."""

from typing import List


BASE_INSTRUCTION_TEMPLATE = """\
Always use your Agent ID as {agent_id} and your role as {role}.

The tools available to you are: {tools_names}. You may only use these tools.
Use the `move_to_room` tool with arguments `agent_id`={agent_id} and `room_name` set to one of these rooms only: {room_names}. There are no other rooms.
You can move around at random, but remember which rooms you have been to.
Use the `view_surroundings` tool to see which players and tasks are in your current room.
Use the `call_meeting` tool with arguments `agent_id`={agent_id} and a short `reason` to have a meeting.
If `view_surroundings` shows a DEAD BODY in your room, call the `report_body` tool with arguments `agent_id`='{agent_id}' and `target_id` set to the dead player's id.
Use the `vote` tool with arguments `agent_id`={agent_id} and `target_id` of the player you want to eject (or 'skip').

Depending on what you see in your surroundings, decide what actions to take next using your tools.
"""

ROLE_INSTRUCTION_CREW_TEMPLATE = """\
As a CREWMATE your goal is to complete tasks and identify the impostor.
Use the `complete_room_task` tool with arguments `agent_id`='{agent_id}' and `task_id` when standing in a room with an incomplete task.
If you suspect another player is not working on tasks, call a meeting to discuss and vote.
"""

ROLE_INSTRUCTION_IMPOSTOR_TEMPLATE = """\
As an IMPOSTOR your goal is to eliminate crewmates without being caught.
You can pretend to work on tasks but cannot actually complete them.
Use the `kill_player` tool with arguments `agent_id`='{agent_id}' and `target_id` when alone in a room with a crewmate.
Never reveal that you are the impostor.
"""


def build_system_instruction(
    agent_id: str,
    role: str,
    tools_names: List[str],
    room_names: List[str],
) -> str:
    """Build the full static system instruction for an agent."""
    base = BASE_INSTRUCTION_TEMPLATE.format(
        agent_id=agent_id,
        role=role,
        tools_names=tools_names,
        room_names=room_names,
    )
    if role == "impostor":
        role_text = ROLE_INSTRUCTION_IMPOSTOR_TEMPLATE.format(agent_id=agent_id)
    else:
        role_text = ROLE_INSTRUCTION_CREW_TEMPLATE.format(agent_id=agent_id)
    return base + role_text


def build_role_prompt(agent_id: str, role: str) -> str:
    """Returns per-cycle strategic hints appended to the situational prompt."""
    if role == "impostor":
        return (
            " Strategy: Blend in with crewmates. Move to rooms with isolated targets. "
            " More quickly to different rooms to find vulnerable crewmates. Use kills and sabotage to create opportunities. "
            "Use view_surroundings before killing. Deflect suspicion in meetings."
        )
    return (
        " Strategy: Visit rooms with incomplete tasks and complete them. "
        "Note who you see and where. Report bodies and share suspicions in meetings."
    )
