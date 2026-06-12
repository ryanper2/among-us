# environment.py
import asyncio
from io import TextIOWrapper
import math
import string
import time
import json
from typing import Dict, Any, List, Tuple, Optional

import tkinter as tk
from tkinter import ttk

import threading
import queue
import random

from rooms import ROOMS
from tasks import ROOM_TASKS


class AmongUsEnvironment:
    def __init__(self, ui_queue):
        self.ui_queue = ui_queue

        # Logging handle is created lazily by log_file(). It must stay open for
        # the lifetime of the simulation because log_event() is called from both
        # the tkinter UI thread and the asyncio sim thread (and its coroutines).
        self.log_handle: Optional[TextIOWrapper] = None
        # Serializes writes across threads so concurrent log_event() calls from
        # different agents / the UI don't interleave or race on the file handle.
        self._log_lock = threading.Lock()
        # Protects shared game state from concurrent agent tool calls.
        self._state_lock = threading.Lock()

        # Set rooms
        self.rooms = ROOMS
        
        # Central registers
        self.players: Dict[str, Dict[str, Any]] = {}

        # Per-agent broadcast inboxes. The environment pushes messages here and
        # each agent drains its own inbox at the start of its cognitive cycle.
        self.agent_inboxes: Dict[str, List[Dict[str, Any]]] = {}        

        # Set room tasks
        self.tasks = ROOM_TASKS
        
        self.game_active = True
        # Global pause switch. While paused, agent cognition idles, physics
        # movement halts, and task timers freeze (see toggle_pause / run_loop).
        self.paused = False
        self._pause_started_at = 0.0

        # Emergency-meeting state machine. `self.meeting` is None during normal
        # play, and a dict while a meeting runs through its phases:
        #   discussion -> voting -> results -> (cleared back to None)
        self.meeting: Optional[Dict[str, Any]] = None
        self.winner: Optional[str] = None   # "Crewmates" / "Impostors" once decided
        self.DISCUSSION_ROUNDS = 2          # rounds of discussion before voting opens
        self.DISCUSSION_SECONDS = 15.0      # time limit per discussion round
        self.VOTING_SECONDS = 15.0
        self.RESULTS_SECONDS = 6.0
        self.KILL_COOLDOWN_SECONDS = 30.0
        self.MAX_EMERGENCY_MEETINGS = 1
        self._kill_cooldown_until: Dict[str, float] = {}
        self._emergency_meetings_called = 0

        self.tick_rate = 0.1  # 100ms environment frame update duration
        self.logs: List[Dict[str, Any]] = []
    
    def log_file(self, name):
        # Line-buffered (buffering=1) so each event is flushed to disk as soon as
        # a newline is written — without this, buffered writes from the sim thread
        # are lost if the process is killed before the buffer fills.
        with self._log_lock:
            if self.log_handle is not None and not self.log_handle.closed:
                self.log_handle.close()
            self.log_handle = open(file=name, mode="w", buffering=1)

    def log_file_close(self):
        with self._log_lock:
            if self.log_handle is not None and not self.log_handle.closed:
                self.log_handle.close()

    def get_rooms(self) -> Dict[str, Tuple[int, int, int, int]]:
        return self.rooms

    def log_event(self, event_type: str, agent_id: str, payload: dict, log: bool = True):
        """Standardized operational telemetry logger."""
        entry = {
            "timestamp": time.time(),
            "surface": "environment_state",
            "event": event_type,
            "agent_id": agent_id,
            "data": payload
        }
        # Stream output directly to terminal or file. The lock guards both the
        # in-memory log list and the file write so calls from the UI thread and
        # the asyncio sim thread don't interleave.
        with self._log_lock:
            self.logs.append(entry)

            if log and self.log_handle is not None and not self.log_handle.closed:
                self.log_handle.write(
                    f"\n{entry['timestamp']}, {agent_id}, {event_type}, payload:{payload}"
                )
                # Line-buffered handle flushes on the newline above, but force it
                # so a crash mid-run still leaves a complete log on disk.
                self.log_handle.flush()
            elif not log:
                print(f"\nENV LOG: {event_type} by {agent_id}")
                print(json.dumps(entry))
                print("\r\n")

    def apply_config(self, game_cfg: Dict[str, Any]) -> None:
        """Apply timing and limit settings from config.yaml."""
        self.KILL_COOLDOWN_SECONDS = float(game_cfg.get("kill_cooldown_seconds", self.KILL_COOLDOWN_SECONDS))
        self.MAX_EMERGENCY_MEETINGS = int(game_cfg.get("max_emergency_meetings", self.MAX_EMERGENCY_MEETINGS))
        self.DISCUSSION_ROUNDS = int(game_cfg.get("discussion_rounds", self.DISCUSSION_ROUNDS))
        self.DISCUSSION_SECONDS = float(game_cfg.get("discussion_seconds", self.DISCUSSION_SECONDS))
        self.VOTING_SECONDS = float(game_cfg.get("voting_seconds", self.VOTING_SECONDS))
        self.RESULTS_SECONDS = float(game_cfg.get("results_seconds", self.RESULTS_SECONDS))

    def register_player(self, player_id, color, start_room, role, speed=4.0) -> str:
        bounds = self.rooms[start_room]
        x = (bounds[0] + bounds[1]) / 2
        y = (bounds[2] + bounds[3]) / 2
        with self._state_lock:
            self.players[player_id] = {
                "x": x, "y": y, "color": color,
                "room": start_room,
                "previous_room": start_room,
                "target_room": None,
                "role": role, "alive": True,
                "speed": speed,
                "busy_until": 0.0,
            }
            self.agent_inboxes.setdefault(player_id, [])
        self.ui_queue.put({"type": "register", "id": player_id, "color": color, "room": start_room, "role": role, "alive": True})
        self.log_event("register player", player_id, {"start_room": start_room, "role": role, "speed": speed})
        return player_id
    
    def toggle_pause(self) -> bool:
        """Flips the global pause state and returns the new value (True=paused).

        On resume, any wall-clock deadlines (task `started_at`, player
        `busy_until`) are shifted forward by the paused duration so that time
        spent paused does not count toward task completion.
        """
        if not self.paused:
            self.paused = True
            self._pause_started_at = time.time()
            self.log_event("paused", "dashboard", {})
        else:
            paused_for = self.pause_offset()
            self.paused = False
            self._pause_started_at = 0.0
            for t in self.tasks.values():
                if t["status"] == "in_progress" and t.get("started_at") is not None:
                    t["started_at"] += paused_for
            for p in self.players.values():
                if p.get("busy_until", 0.0) > 0.0:
                    p["busy_until"] += paused_for
            # Push the meeting phase deadline forward too, so a pause mid-meeting
            # does not eat into discussion/voting time.
            if self.meeting is not None:
                self.meeting["deadline"] += paused_for
            self.log_event("resumed", "dashboard", {"paused_for": round(paused_for, 2)})
        return self.paused

    def pause_offset(self) -> float:
        """Seconds elapsed in the current pause (0.0 when not paused)."""
        if self.paused:
            return max(0.0, time.time() - self._pause_started_at)
        return 0.0

    def record_agent_thought(self, agent_id: str, text: str, kind: str = "thought"):
        """Streams a line of an agent's reasoning to the dashboard.

        `kind` categorizes the line (cycle | prompt | thought | tool | final |
        error) so the UI can colour it. This is purely observational telemetry
        for the per-agent thinking tabs; it does not affect game state.
        """
        if not text:
            return
        self.ui_queue.put({"type": "thinking", "id": agent_id, "kind": kind, "text": str(text)})

    def broadcast_message(self, message: str, sender: str = "Environment", recipients: Optional[List[str]] = None):
        """Pushes a message from the environment into agent inboxes.

        By default the message is delivered to every registered agent. Pass an
        explicit `recipients` list to target a subset of agents.
        """
        entry = {"timestamp": time.time(), "sender": sender, "message": message}
        targets = recipients if recipients is not None else list(self.agent_inboxes.keys())
        delivered = []
        for pid in targets:
            if pid in self.agent_inboxes:
                self.agent_inboxes[pid].append(entry)
                delivered.append(pid)
        self.log_event("broadcast", sender, {"message": message, "recipients": delivered})
        return delivered

    def consume_inbox(self, agent_id: str) -> List[Dict[str, Any]]:
        """Drains and returns all pending broadcast messages for an agent."""
        inbox = self.agent_inboxes.get(agent_id, [])
        self.agent_inboxes[agent_id] = []
        return inbox

    def get_current_room(self, x: float, y: float) -> str:
        """Resolves raw spatial coordinates to a room name."""
        for room, (x_min, x_max, y_min, y_max) in self.rooms.items():
            if x_min <= x <= x_max and y_min <= y <= y_max:
                return room
        return "Unknown Space"

    def call_meeting(self, agent_id: str, reason: str = "") -> bool:
        """An agent calls an emergency meeting, broadcasting to all agents."""
        with self._state_lock:
            caller = self.players.get(agent_id)
            if not caller or not caller["alive"]:
                self.log_event("meeting_rejected", agent_id, {"reason": "caller not alive or unknown"})
                return False
            if self.meeting is not None:
                self.log_event("meeting_rejected", agent_id, {"reason": "a meeting is already in session"})
                return False
            is_body_report = reason and "reported" in reason and "body" in reason
            if not is_body_report and self._emergency_meetings_called >= self.MAX_EMERGENCY_MEETINGS:
                self.log_event("meeting_rejected", agent_id, {"reason": "emergency meeting limit reached"})
                return False
            if not is_body_report:
                self._emergency_meetings_called += 1

            meeting_room = "Cafeteria"
            announcement = f"EMERGENCY MEETING called by {agent_id}"
            if reason:
                announcement += f" — reason: {reason}"
            announcement += f". All agents have been gathered in the {meeting_room}. Discussion has begun."

            self.log_event("meeting_called", agent_id, {"reason": reason})
            self.broadcast_message(announcement, sender=f"Meeting ({agent_id})")
            self.gather_players_to(meeting_room)
            self.meeting = {
                "phase": "discussion",
                "called_by": agent_id,
                "reason": reason,
                "round": 1,
                "total_rounds": self.DISCUSSION_ROUNDS,
                "transcript": [],
                "spoken": [],
                "votes": {},
                "tally": {},
                "deadline": time.time() + self.DISCUSSION_SECONDS,
                "ejected": None,
                "result": None,
            }
        return True

    # --- Meeting helpers ---

    def _living_player_ids_unlocked(self) -> List[str]:
        return [pid for pid, p in self.players.items() if p["alive"]]

    def living_player_ids(self) -> List[str]:
        """Ids of all currently-alive players."""
        with self._state_lock:
            return self._living_player_ids_unlocked()

    def _clear_all_bodies_unlocked(self) -> None:
        """Remove every dead body from the world so it is no longer visible.

        Standard Among Us behaviour: once a meeting concludes, all bodies on the
        ship are cleared. Marking each dead player `reported_dead` drops them from
        both `visible_bodies` and `visible_players`, so living agents (impostors
        included) stop seeing — and trying to act on — already-dead players.
        """
        for pid, p in self.players.items():
            if not p["alive"] and not p.get("reported_dead", False):
                p["reported_dead"] = True
                self.ui_queue.put({"type": "body_removed", "id": pid})

    def _alive_by_role(self) -> Tuple[List[str], List[str]]:
        """Returns (living impostor ids, living crewmate ids)."""
        impostors = [pid for pid, p in self.players.items() if p["alive"] and p["role"] == "impostor"]
        crew = [pid for pid, p in self.players.items() if p["alive"] and p["role"] != "impostor"]
        return impostors, crew

    def format_transcript(self) -> str:
        """Human-readable discussion transcript for prompts/UI, grouped by round."""
        if not self.meeting or not self.meeting["transcript"]:
            return "(no statements yet)"
        lines = []
        last_round = None
        for s in self.meeting["transcript"]:
            r = s.get("round", 1)
            if r != last_round:
                lines.append(f"[Round {r}]")
                last_round = r
            lines.append(f"- {s['speaker']}: {s['message']}")
        return "\n".join(lines)

    def agent_speak(self, agent_id: str, message: str) -> Dict[str, Any]:
        """Records an agent's discussion statement during a meeting."""
        with self._state_lock:
            m = self.meeting
            if not m or m["phase"] != "discussion":
                return {"ok": False, "reason": "no discussion in progress"}
            p = self.players.get(agent_id)
            if not p or not p["alive"]:
                return {"ok": False, "reason": "you are not alive"}
            if agent_id in m["spoken"]:
                return {"ok": False, "reason": "you already spoke this round"}

            message = (message or "").strip() or "(stays silent)"
            m["transcript"].append({"round": m["round"], "speaker": agent_id, "message": message})
            m["spoken"].append(agent_id)
            self.log_event("meeting_statement", agent_id, {"message": message})
            others = [pid for pid, pl in self.players.items() if pl["alive"] and pid != agent_id]
            self.broadcast_message(f"{agent_id} says: {message}", sender="Meeting", recipients=others)
            self._maybe_advance_meeting()
        return {"ok": True}

    def agent_vote(self, agent_id: str, target_id: str) -> Dict[str, Any]:
        """Records an agent's vote during a meeting's voting phase."""
        with self._state_lock:
            m = self.meeting
            if not m or m["phase"] != "voting":
                return {"ok": False, "reason": "no vote in progress"}
            p = self.players.get(agent_id)
            if not p or not p["alive"]:
                return {"ok": False, "reason": "you are not alive"}
            if agent_id in m["votes"]:
                return {"ok": False, "reason": "you already voted"}

            target = (target_id or "").strip()
            valid = {pid for pid, pl in self.players.items() if pl["alive"]} | {"skip"}
            if target not in valid:
                target = "skip"
            m["votes"][agent_id] = target
            self.log_event("meeting_vote", agent_id, {"target": target})
            self._maybe_advance_meeting()
        return {"ok": True, "target": target}

    def _maybe_advance_meeting(self):
        """Advances the meeting phase as soon as all living players have acted."""
        m = self.meeting
        if not m:
            return
        living = set(self._living_player_ids_unlocked())
        if m["phase"] == "discussion" and living.issubset(set(m["spoken"])):
            # Everyone has spoken this round — start the next round or open voting.
            self._advance_discussion_round()
        elif m["phase"] == "voting" and living.issubset(set(m["votes"].keys())):
            self._resolve_meeting()

    def _advance_discussion_round(self):
        """Begins the next discussion round, or opens voting after the last one."""
        m = self.meeting
        if not m:
            return
        if m["round"] < m["total_rounds"]:
            m["round"] += 1
            m["spoken"] = []  # reset per-round speaker tracking
            m["deadline"] = time.time() + self.DISCUSSION_SECONDS
            self.log_event("meeting_discussion_round", m["called_by"], {"round": m["round"]})
            self.broadcast_message(
                f"Discussion round {m['round']} of {m['total_rounds']}. Share any further thoughts.",
                sender="Meeting")
        else:
            self._start_voting()

    def _start_voting(self):
        m = self.meeting
        m["phase"] = "voting"
        m["deadline"] = time.time() + self.VOTING_SECONDS
        self.log_event("meeting_voting", m["called_by"], {})
        self.broadcast_message("Discussion over. Cast your vote now — a player id, or 'skip'.", sender="Meeting")

    def _resolve_meeting(self):
        """Tallies votes, ejects the plurality target (if any), checks for a win."""
        m = self.meeting
        tally: Dict[str, int] = {}
        for target in m["votes"].values():
            tally[target] = tally.get(target, 0) + 1
        m["tally"] = tally

        # Plurality among players (skip excluded); ties or a skip-plurality eject no one.
        ejected = None
        player_counts = {t: c for t, c in tally.items() if t != "skip"}
        if player_counts:
            top = max(player_counts.values())
            leaders = [t for t, c in player_counts.items() if c == top]
            skip_votes = tally.get("skip", 0)
            if len(leaders) == 1 and top > skip_votes:
                ejected = leaders[0]

        if ejected:
            # An ejected player is thrown off the ship — they leave no body, so
            # mark them reported_dead immediately to keep them out of perception.
            self.players[ejected]["alive"] = False
            self.players[ejected]["reported_dead"] = True
            self.ui_queue.put({"type": "death", "id": ejected, "room": self.players[ejected]["room"]})
            result = f"{ejected} was ejected. They were a {self.players[ejected]['role']}."
        else:
            result = "No one was ejected (tie or majority skipped)."

        m["ejected"] = ejected
        m["result"] = result
        m["phase"] = "results"
        m["deadline"] = time.time() + self.RESULTS_SECONDS
        self.log_event("meeting_result", m["called_by"], {"ejected": ejected, "tally": tally})
        self.broadcast_message(result, sender="Meeting")
        self._check_win_condition()

    def _check_meeting_timeouts(self):
        """Drives meeting phase transitions on timeout (called from run_loop)."""
        m = self.meeting
        if not m or time.time() < m["deadline"]:
            return
        if m["phase"] == "discussion":
            # This round timed out — move to the next round, or open voting.
            self._advance_discussion_round()
        elif m["phase"] == "voting":
            self._resolve_meeting()
        elif m["phase"] == "results":
            # All bodies are cleared from the ship once the meeting wraps up, so
            # they stop appearing in any agent's surroundings afterward.
            self._clear_all_bodies_unlocked()
            self.meeting = None  # meeting concluded; resume normal play

    def all_tasks_completed(self) -> bool:
        """True once every task on the ship has been completed."""
        return bool(self.tasks) and all(t["status"] == "completed" for t in self.tasks.values())

    def _check_win_condition(self):
        """Ends the game if one side has won."""
        if self.winner:
            return
        impostors, crew = self._alive_by_role()

        if self.all_tasks_completed():
            # Crewmates win by finishing every task.
            self._end_game("Crewmates")
        elif len(impostors) == 0:
            self._end_game("Crewmates")
        elif len(impostors) >= len(crew):
            self._end_game("Impostors")

    def _end_game(self, winner: str):
        if self.winner:
            return
        self.winner = winner
        self.log_event("game_over", "environment", {"winner": winner})
        self.broadcast_message(f"GAME OVER — {winner} win!", sender="Environment")
        self.game_active = False

    def gather_players_to(self, room_name: str):
        """Teleports all living players into `room_name` (used by meetings).

        Living players are snapped to the room (clearing any movement target and
        in-progress task work). Dead bodies are left where they fell. Players are
        spread in a small grid so their map markers don't fully overlap.
        """
        bounds = self.rooms.get(room_name)
        if not bounds:
            self.log_event("gather_failed", "environment", {"reason": f"unknown room {room_name}"})
            return

        cx = (bounds[0] + bounds[1]) / 2
        cy = (bounds[2] + bounds[3]) / 2

        living = [pid for pid, p in self.players.items() if p["alive"]]
        for i, pid in enumerate(living):
            p = self.players[pid]
            # Small grid offset so co-located markers stay distinguishable.
            ox = (i % 3 - 1) * 12
            oy = (i // 3 - 1) * 12
            p["x"], p["y"] = cx + ox, cy + oy
            p["room"] = room_name
            p["target_room"] = None
            p["busy_until"] = 0.0

            self.ui_queue.put({"type": "update_coords", "id": pid, "x": p["x"], "y": p["y"], "room": room_name})
            self.ui_queue.put({"type": "status", "id": pid, "room": room_name})
            self.ui_queue.put({"type": "update_target_room", "id": pid, "target_room": "-"})

        # Any task that was in progress is interrupted by the meeting.
        for tid, t in self.tasks.items():
            if t["status"] == "in_progress":
                t["status"] = "incomplete"
                t["started_by"] = None
                t["started_at"] = None

        self.log_event("players_gathered", "environment",
                                   {"room": room_name, "players": living})


        
    # --- Agent Interaction Entrypoints ---

    def move_to_room(self, player_id, target_room):
        with self._state_lock:
            if player_id not in self.players:
                return
            if target_room not in self.rooms:
                return
            print(f'\nENV: Move to room {player_id} moving from {self.players[player_id]["room"]} to {target_room}\n')
            self.players[player_id]["target_room"] = target_room
        self.ui_queue.put({
            "type": "update_target_room",
            "id": player_id, "target_room": target_room,
        })

    """ Not being used
    def request_movement(self, agent_id: str, target_room: str):
        # Non-blocking action tool called by independent agent routines.
        print(f'\nENV: Request movement {agent_id} moving to {target_room}\n')
        if agent_id in self.players and self.players[agent_id]["alive"]:
            # Pick center coordinate of target room as target vector destination

            self.log_environment_event("request_movement", agent_id, {"target_room": target_room})  

            bounds = self.rooms.get(target_room)

            #self.log_environment_event("target room bounds", agent_id, {"bounds": bounds})            

            if bounds:

                #tx = (bounds[0] + bounds[1]) / 2
                #ty = (bounds[2] + bounds[3]) / 2

                tx = (bounds[0] + bounds[2]) / 2
                ty = (bounds[1] + bounds[3]) / 2

                self.players[agent_id]["target_room"] = (tx, ty)

                #self.log_environment_event("tx & ty", agent_id, {"tx": tx, "ty": ty})     
    """

    def request_task_interact(self, agent_id: str, task_id: str) -> Dict[str, Any]:
        """Begins (or reports on) a timed task."""
        print(f"\nENV: Request task interact {agent_id} task {task_id}")
        with self._state_lock:
            if self.meeting is not None:
                return {"ok": False, "reason": "a meeting is in session"}

            player = self.players.get(agent_id)
            task = self.tasks.get(task_id)

            if not player or not task or not player["alive"]:
                return {"ok": False, "reason": "unknown agent/task or agent not alive"}
            if player["role"] == "impostor":
                return {"ok": False, "reason": "impostors cannot complete tasks"}
            if player["room"] != task["room"]:
                return {"ok": False, "reason": f"you must be in {task['room']} to do this task"}
            if task["status"] == "completed":
                return {"ok": False, "reason": "task already completed"}
            if task["status"] == "in_progress":
                if task["started_by"] == agent_id:
                    return {"ok": True, "status": "in_progress",
                            "remaining": self.get_busy_remaining(agent_id)}
                return {"ok": False, "reason": f"task already being done by {task['started_by']}"}

            duration = self._task_duration(task)
            now = time.time()
            task["status"] = "in_progress"
            task["started_by"] = agent_id
            task["started_at"] = now
            player["busy_until"] = now + duration
            self.log_event("task_started", agent_id, {"task_id": task_id, "duration": duration})
        return {"ok": True, "status": "started", "duration": duration}

    @staticmethod
    def _task_duration(task: Dict[str, Any]) -> float:
        """Parses a task's duration (stored as a string) into seconds."""
        try:
            return float(task.get("duration", 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    def get_busy_remaining(self, agent_id: str) -> float:
        """Seconds until the agent finishes its current task (0.0 if idle)."""
        p = self.players.get(agent_id)
        if not p:
            return 0.0
        return max(0.0, p.get("busy_until", 0.0) - time.time())

    def is_busy(self, agent_id: str) -> bool:
        """True while the agent is occupied completing a task."""
        return self.get_busy_remaining(agent_id) > 0.0


    def get_local_perception_snapshot(self, agent_id: str) -> Dict[str, Any]:
        """Provides a filtered local view restricted by lines of sight/rooms."""
        me = self.players.get(agent_id, {})
        if not me: return {}

        #TODO: Add more complex visibility rules based on room layouts, doors, and potential line-of-sight occlusions. For now, we will implement a simple room-based visibility filter.

        #TODO: Add ghost feature, where once dead, an agent can still move to complete tasks but cannot be seen by living players.

        # Living players in the same room (no x-ray vision across rooms).
        visible_players = [
            {"id": pid, "room": p["room"], "alive": p["alive"]}
            for pid, p in self.players.items()
            if p["room"] == me["room"] and pid != agent_id and p["alive"]
        ]

        # Dead bodies in the same room that have NOT yet been reported. Once a
        # body is reported it disappears, so it stops showing up here.
        visible_bodies = [
            {"id": pid, "room": p["room"]}
            for pid, p in self.players.items()
            if p["room"] == me["room"] and pid != agent_id
            and not p["alive"] and not p.get("reported_dead", False)
        ]

        # Filter tasks present in their active location
        visible_tasks = [
            {"task_id": tid, "status": t["status"],
             "duration_seconds": self._task_duration(t)}
            for tid, t in self.tasks.items()
            if t["room"] == me["room"]
        ]

        return {
            "your_position": (round(me["x"], 2), round(me["y"], 2)),
            "your_room": me["room"],
            "visible_players": visible_players,
            "visible_bodies": visible_bodies,
            "available_tasks": visible_tasks
        }


    def kill_player(self, my_id: str, kill_id: str) -> Dict[str, Any]:
        """Eliminate a player in the same room (impostors only)."""
        with self._state_lock:
            if self.meeting is not None:
                return {"ok": False, "reason": "meeting in session"}

            killer = self.players.get(my_id)
            victim = self.players.get(kill_id)

            if not killer or not killer["alive"]:
                return {"ok": False, "reason": "killer not alive"}
            if killer.get("role") != "impostor":
                self.log_event("kill_rejected", my_id, {"reason": "not impostor", "target": kill_id})
                return {"ok": False, "reason": "only impostors can kill"}
            if not victim or not victim["alive"]:
                return {"ok": False, "reason": "target unknown or already dead"}

            now = time.time()
            cooldown_until = self._kill_cooldown_until.get(my_id, 0.0)
            if now < cooldown_until:
                remaining = cooldown_until - now
                return {"ok": False, "reason": f"kill on cooldown ({remaining:.0f}s remaining)"}

            snapshot = self.get_local_perception_snapshot(agent_id=my_id)
            visible_ids = [p["id"] for p in snapshot.get("visible_players", []) if p["alive"]]
            if kill_id not in visible_ids:
                return {"ok": False, "reason": "target not visible in your room"}

            kill_room = self.players[kill_id]["room"]
            witnesses = [
                pid for pid, p in self.players.items()
                if pid not in (my_id, kill_id) and p["alive"] and p["room"] == kill_room
            ]

            self.players[kill_id]["alive"] = False
            self._kill_cooldown_until[my_id] = now + self.KILL_COOLDOWN_SECONDS
            self.log_event("player_killed", kill_id, {"killer": my_id, "room": kill_room, "witnesses": witnesses})
            self.ui_queue.put({"type": "death", "id": kill_id, "room": kill_room})

            for witness_id in witnesses:
                msg = f"You witnessed {my_id} eliminate {kill_id} in {kill_room}!"
                self.agent_inboxes.setdefault(witness_id, []).append({
                    "timestamp": time.time(),
                    "sender": "Environment",
                    "message": msg,
                })

            self._check_win_condition()
        return {"ok": True, "target": kill_id, "witnesses": witnesses}

    def report_body(self, agent_id: str, target_id: str) -> Dict[str, Any]:
        """Reports a dead body and triggers a meeting."""
        with self._state_lock:
            if self.meeting is not None:
                return {"ok": False, "reason": "a meeting is already in session"}

            reporter = self.players.get(agent_id)
            body = self.players.get(target_id)

            if not reporter or not reporter["alive"]:
                return {"ok": False, "reason": "you are not alive"}
            if not body or body["alive"]:
                return {"ok": False, "reason": f"{target_id} is not a dead body"}
            if body.get("reported_dead", False):
                return {"ok": False, "reason": f"{target_id}'s body has already been reported"}
            if body["room"] != reporter["room"]:
                return {"ok": False, "reason": f"you must be in the same room as {target_id} to report it"}

            body["reported_dead"] = True
            body_room = body["room"]
            self.log_event("body_reported", agent_id, {"body": target_id, "room": body_room})
            self.ui_queue.put({"type": "body_removed", "id": target_id})

        self.call_meeting(agent_id, reason=f"reported {target_id}'s body in the {body_room}")
        return {"ok": True, "body": target_id}


    # --- Physics Server Engine Loop ---

    async def run_loop(self):
        """Asynchronous physics processor that updates positions and streams updates to the GUI queue."""
        while self.game_active:
            # While paused, freeze the world: no movement, no task progression.
            # Deadlines are corrected for paused time on resume (toggle_pause).
            if self.paused:
                await asyncio.sleep(0.05)
                continue

            # During a meeting, the world is frozen except for the meeting's own
            # phase clock (discussion/voting/results timeouts).
            if self.meeting is not None:
                self._check_meeting_timeouts()
                await asyncio.sleep(0.1)
                continue

            now = time.time()

            # --- Advance timed tasks ---
            # Tasks complete only after their full `duration` has elapsed. If the
            # worker leaves the room or dies mid-task, the task is cancelled and
            # reset so someone can restart it.
            with self._state_lock:
                for tid, t in self.tasks.items():
                    if t["status"] != "in_progress":
                        continue
                    worker = t["started_by"]
                    wp = self.players.get(worker)
                    if not wp or not wp["alive"] or wp["room"] != t["room"]:
                        t["status"] = "incomplete"
                        t["started_by"] = None
                        t["started_at"] = None
                        if wp:
                            wp["busy_until"] = 0.0
                        self.log_event("task_cancelled", worker or "unknown", {"task_id": tid})
                        continue
                    duration = self._task_duration(t)
                    if now - t["started_at"] >= duration:
                        t["status"] = "completed"
                        t["completed_by"] = worker
                        t["started_at"] = None
                        wp["busy_until"] = 0.0
                        self.log_event("task_completed", worker, {"task_id": tid, "duration": duration})
                        self._check_win_condition()

            for pid, p in self.players.items():
                #print(f"\nProcessing movement for {pid}... Current position: ({p['x']}, {p['y']}), target: {p['target_room']}\n")
                # Busy agents are pinned in place until their task finishes.
                if p["target_room"] and now < p.get("busy_until", 0.0):
                    pass
                elif p["target_room"]:
                    bounds = self.rooms[p["target_room"]]
                    #bounds = p["target_room"]
                    tx = (bounds[0] + bounds[1]) / 2
                    ty = (bounds[2] + bounds[3]) / 2
                    
                    # Calculate trajectory vectors
                    dx = tx - p["x"]
                    dy = ty - p["y"]
                    dist = math.hypot(dx, dy)
                    
                    if dist < 5:
                        print(f"\nENV: {pid} has arrived at {p['target_room']}!\n")
                        p["x"], p["y"] = tx, ty
                        p["previous_room"] = p["room"]
                        p["room"] = p["target_room"]
                        p["target_room"] = None
                        self.ui_queue.put({
                            "type": "status",
                            "id": pid,
                            "room": p["room"],
                            "previous_room": p["previous_room"],
                        })
                    else:
                        p["x"] += (dx / dist) * p["speed"] 
                        p["y"] += (dy / dist) * p["speed"]
                

                #cr = self.get_current_room(p["x"], p["y"])
                #print(f"Player {pid} is currently in room: {cr}")

                snapshot = env.get_local_perception_snapshot(pid)
                visible_ids = list(map(lambda p: p["id"], snapshot.get("visible_players", [])))   
                #print(f"visible_id's...{visible_ids}") 

                """
                # Continuously feed live coordinates to the UI rendering cycle
                self.ui_queue.put({
                    "type": "update_coords", 
                    "id": pid, "x": p["x"], "y": p["y"], "room": p["current_room"], "alive": p["alive"], "role": p["role"], "visible_players": visible_ids, "current_room": cr
                })
                """

                # Continuously feed live coordinates to the UI rendering cycle
                self.ui_queue.put({
                    "type": "update_coords", 
                    "id": pid, "x": p["x"], "y": p["y"], "room": p["room"]
                })

            
            await asyncio.sleep(0.01) # 20Hz Update Cycle was 0.05


# --- Shared singleton ---
# A single environment instance shared across every module. Created eagerly at
# import time so `from among_us_environment import env` binds the SAME object
# everywhere (agent.py, tools.py, dashboard.py, play.py). This is what makes
# `env.get_rooms()` (and all other instance methods) resolve correctly.
ui_queue = queue.Queue()
env = AmongUsEnvironment(ui_queue)
