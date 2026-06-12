from typing import Any, Dict

# Tasks have a `duration` (seconds the agent must spend working) and move
# through the state machine: incomplete -> in_progress -> completed.

def _task(room: str, duration: str) -> Dict[str, Any]:
    return {
        "room": room,
        "duration": duration,
        "status": "incomplete",
        "completed_by": None,
        "started_by": None,
        "started_at": None,
    }


ROOM_TASKS: Dict[str, Dict[str, Any]] = {
    "Cafeteria_Coffee": _task("Cafeteria", "4"),
    "Cafeteria_Clean": _task("Cafeteria", "15"),
    "Electrical_Wires": _task("Electrical", "10"),
    "Electrical_Switches": _task("Electrical", "5"),
    "MedBay_Scan": _task("MedBay", "8"),
    "MedBay_Sample": _task("MedBay", "4"),
    "Navigation_Chart": _task("Navigation", "6"),
    "Navigation_Course": _task("Navigation", "4"),
    "Reactor_Unlock": _task("Reactor", "10"),
    "Reactor_Start": _task("Reactor", "6"),
    "Security_Scan": _task("Security", "5"),
    "Weapons_Clear": _task("Weapons", "4"),
    "O2_Filter": _task("O2", "6"),
    "Shields_Prime": _task("Shields", "5"),
    "Communications_Download": _task("Communications", "8"),
}
