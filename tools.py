from among_us_environment import env


def move_to_room(agent_id: str, room_name: str):
    """
    Call this tool to move to a target room.
    """
    print(f"\nTOOL CALLED: MOVE TO ROOM: {agent_id} and room: {room_name}")
    env.move_to_room(agent_id, room_name)
    return f"System: Action complete. Moving to {room_name}."


def view_surroundings(agent_id: str) -> str:
    """
    Call this tool to look around your current room.
    Returns visible players, available room tasks, and your coordinates.
    """
    print(f"\nTOOL CALLED: VIEW SURROUNDINGS: {agent_id}")
    snapshot = env.get_local_perception_snapshot(agent_id)
    bodies = snapshot.get("visible_bodies", [])
    bodies_text = (
        f" DEAD BODIES HERE: {[b['id'] for b in bodies]} — report one with `report_body`!"
        if bodies else " No dead bodies here."
    )
    return (
        f"Current Room: {snapshot['your_room']}. Visible Players: {snapshot['visible_players']}."
        f"{bodies_text} Tasks Here: {snapshot['available_tasks']}"
    )


def complete_room_task(agent_id: str, task_id: str) -> str:
    """
    Call this tool if you are standing in the same room as an incomplete task to
    start working on it. Tasks take time: once started you must remain in the
    room and wait for the task's duration to elapse before it is completed.
    """
    print(f"\nTOOL CALLED: COMPLETE ROOM TASK: {agent_id}")
    result = env.request_task_interact(agent_id, task_id)
    if result.get("ok"):
        if result.get("status") == "started":
            return (
                f"System: Started task {task_id}. It will take "
                f"{result['duration']:.0f} seconds — stay in this room and "
                f"wait until it finishes."
            )
        if result.get("status") == "in_progress":
            return (
                f"System: Task {task_id} is already in progress "
                f"({result['remaining']:.0f}s remaining). Keep waiting."
            )
        return f"Success: Completed task {task_id}."
    return f"Failed: {result.get('reason', 'cannot work on that task right now')}."


def call_meeting(agent_id: str, reason: str = "") -> str:
    """
    Call this tool to call an emergency meeting. Use the `reason` argument to
    explain why you are calling the meeting.
    """
    print(f"\nTOOL CALLED: CALL MEETING: {agent_id} reason='{reason}'")
    success = env.call_meeting(agent_id, reason)
    if success:
        return "System: Emergency meeting called. All agents report to the Cafeteria."
    return "Failed: You cannot call a meeting right now (limit reached, meeting active, or you are not alive)."


def report_body(agent_id: str, target_id: str) -> str:
    """
    Call this tool when you see a DEAD BODY in your current room to report it.
    """
    print(f"\nTOOL CALLED: REPORT BODY: {agent_id} -> {target_id}")
    result = env.report_body(agent_id, target_id)
    if result.get("ok"):
        return f"You reported {target_id}'s body! An emergency meeting has been called."
    return f"Failed: {result.get('reason', 'cannot report that body right now')}."


def speak(agent_id: str, message: str) -> str:
    """
    Call this tool ONLY during an emergency meeting's discussion phase.
    """
    print(f"\nTOOL CALLED: SPEAK: {agent_id} -> {message!r}")
    result = env.agent_speak(agent_id, message)
    if result.get("ok"):
        return f"You told the group: {message}"
    return f"Failed: {result.get('reason', 'cannot speak right now')}."


def vote(agent_id: str, target_id: str) -> str:
    """
    Call this tool ONLY during an emergency meeting's voting phase.
    Set `target_id` to a player's id, or to 'skip' to skip voting.
    """
    print(f"\nTOOL CALLED: VOTE: {agent_id} -> {target_id}")
    result = env.agent_vote(agent_id, target_id)
    if result.get("ok"):
        return f"Your vote was cast for: {result.get('target')}."
    return f"Failed: {result.get('reason', 'cannot vote right now')}."


def kill_player(agent_id: str, target_id: str) -> str:
    """
    Call this tool to eliminate another player in your room (impostors only).
    """
    print(f"\nTOOL CALLED: KILL PLAYER: {agent_id} -> {target_id}")
    result = env.kill_player(agent_id, target_id)
    if result.get("ok"):
        return f"Success: Eliminated {target_id}."
    return f"Failed: {result.get('reason', 'cannot kill that player right now')}."


MOVEMENT_TOOLS = [move_to_room, view_surroundings]
SOCIAL_TOOLS = [call_meeting, report_body]
MEETING_TOOLS = [speak, vote]
CREWMATE_TOOLS = [complete_room_task]
IMPOSTOR_TOOLS = [kill_player]

ROLE_TOOL_SETS = {
    "crewmate": MOVEMENT_TOOLS + SOCIAL_TOOLS + MEETING_TOOLS + CREWMATE_TOOLS,
    "impostor": MOVEMENT_TOOLS + SOCIAL_TOOLS + MEETING_TOOLS + IMPOSTOR_TOOLS,
}


def get_tools_for_role(role: str):
    """Returns the list of tool functions granted to an agent of the given role."""
    return ROLE_TOOL_SETS.get(role, MOVEMENT_TOOLS + SOCIAL_TOOLS + MEETING_TOOLS)


def build_dispatch_table(skills):
    """Builds a {tool_name: function} manual-dispatch table from a skill list."""
    return {fn.__name__: fn for fn in skills}
