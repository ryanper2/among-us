import queue
import time

import tkinter as tk
from tkinter import ttk
from tkinter import scrolledtext

# --- 3. Tkinter Visual Monitor Interface Dashboard ---- This component runs in the main thread and listens to a thread-safe queue for incoming telemetry updates from the environment. It renders a live 2D map of the game space with agent positions, as well as a data grid showing agent statuses and room locations. It also provides an input field to send broadcast messages to all agents and a test button to simulate an emergency meeting call.    

class Dashboard:
    def __init__(self, root, ui_queue, env_reference):
        self.root = root
        self.ui_queue = ui_queue
        self.env = env_reference
        self.root.title("Multi-Agent Real-Time Telemetry Monitor")
        self.root.geometry("780x780")
        self.root.configure(bg="#212529")

        self.agent_map_markers = {}

        # Configure dark-mode styles
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#2c3034", fieldbackground="#2c3034", foreground="white")
        style.configure("Heading", background="#343a40", foreground="white")

        self.build_ui_layout()
        
        # Launch the queue processor polling loop
        self.root.after(50, self.process_ui_queue)

    def build_ui_layout(self):
        # Bottom strip: emergency-meeting status (spans the full window width).
        meeting_frame = tk.Frame(self.root, bg="#1a1d20")
        meeting_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 8))

        self.meeting_status_lbl = tk.Label(meeting_frame, text="No active meeting",
                                            bg="#1a1d20", fg="#6c757d",
                                            font=("Arial", 11, "bold"), anchor="w")
        self.meeting_status_lbl.pack(fill=tk.X)

        self.meeting_text = tk.Text(meeting_frame, bg="#111215", fg="#e9ecef", wrap=tk.WORD,
                                    height=7, font=("Consolas", 9), borderwidth=0,
                                    highlightthickness=0, state=tk.DISABLED)
        self.meeting_text.tag_configure("statement", foreground="#e9ecef")
        self.meeting_text.tag_configure("vote", foreground="#0dcaf0")
        self.meeting_text.tag_configure("result", foreground="#ffc107", font=("Consolas", 9, "bold"))
        self.meeting_text.pack(fill=tk.X)
        self._meeting_text_cache = None  # last rendered body, to avoid flicker

        # Frame container split: Left = Canvas Map, Right = Live Status Table
        left_frame = tk.Frame(self.root, bg="#212529")
        left_frame.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=True)

        right_frame = tk.Frame(self.root, bg="#212529")
        right_frame.pack(side=tk.RIGHT, padx=10, pady=10, fill=tk.BOTH, expand=True)

        # 1. 2D Map Canvas Setup
        self.canvas = tk.Canvas(left_frame, width=400, height=400, bg="#111215", highlightthickness=0)
        self.canvas.pack()

        # Render rooms statically as vector boundaries
        for room_name, (x1, x2, y1, y2) in self.env.rooms.items():
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#495057", fill="#1f2226", width=2)
            self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=room_name, fill="#6c757d", font=("Arial", 10, "bold"))

        # 1b. Agent Thinking — one notebook tab per agent showing live reasoning.
        think_lbl = tk.Label(left_frame, text="AGENT THINKING", bg="#212529", fg="#f8f9fa", font=("Arial", 10, "bold"))
        think_lbl.pack(anchor="w", pady=(10, 5))

        self.think_notebook = ttk.Notebook(left_frame)
        self.think_notebook.pack(fill=tk.BOTH, expand=True)

        # agent_id -> Text widget holding that agent's streamed thoughts.
        self.agent_think_views = {}


        # 2. Task Status Table — live view of every task and its progress.
        task_lbl = tk.Label(right_frame, text="TASK STATUS", bg="#212529", fg="#f8f9fa", font=("Arial", 10, "bold"))
        task_lbl.pack(anchor="w", pady=(10, 5))

        self.task_tree = ttk.Treeview(right_frame, columns=("Task", "Room", "Duration", "Status", "By"), show="headings", height=len(self.env.tasks) or 3)
        self.task_tree.heading("Task", text="Task")
        self.task_tree.heading("Room", text="Room")
        self.task_tree.heading("Duration", text="Duration")
        self.task_tree.heading("Status", text="Status")
        self.task_tree.heading("By", text="By")

        self.task_tree.column("Task", width=130, anchor="w")
        self.task_tree.column("Room", width=90, anchor="center")
        self.task_tree.column("Duration", width=70, anchor="center")
        self.task_tree.column("Status", width=110, anchor="center")
        self.task_tree.column("By", width=90, anchor="center")

        # Status-driven row colors.
        self.task_tree.tag_configure("incomplete", foreground="#adb5bd")
        self.task_tree.tag_configure("in_progress", foreground="#ffc107")
        self.task_tree.tag_configure("completed", foreground="#28a745")

        # Seed a row per task; rows are refreshed live in process_ui_queue.
        for tid, t in self.env.tasks.items():
            self.task_tree.insert("", "end", iid=tid,
                                   values=(tid, t["room"], f"{self.env._task_duration(t):.0f}s", t["status"], "-"),
                                   tags=(t["status"],))

        self.task_tree.pack(fill=tk.X)

        # 2a. Live Data Grid Grid Matrix View
        lbl = tk.Label(right_frame, text="AGENT COMPLIANCE MATRIX", bg="#212529", fg="#f8f9fa", font=("Arial", 10, "bold"))
        lbl.pack(anchor="w", pady=(0, 5))

        self.tree = ttk.Treeview(right_frame, columns=("ID", "Role", "Status", "Room", "Target Room", "Previous Room"), show="headings", height=15)
        self.tree.heading("ID", text="Agent Identity")
        self.tree.heading("Role", text="Agent Role")
        self.tree.heading("Status", text="Status")
        self.tree.heading("Room", text="Room")
        self.tree.heading("Target Room", text="Target Room")
        self.tree.heading("Previous Room", text="Previous Room")        
        
        self.tree.column("ID", width=90, anchor="center")   
        self.tree.column("Role", width=90, anchor="center")
        self.tree.column("Status", width=90, anchor="center")
        self.tree.column("Room", width=90, anchor="center")
        self.tree.column("Target Room", width=90, anchor="center")
        self.tree.column("Previous Room", width=120, anchor="center")

        # Dead agents are rendered in red in the matrix.
        self.tree.tag_configure("dead", foreground="#dc3545")

        self.tree.pack(fill=tk.BOTH, expand=True)



        # 3. Environment Broadcast Control — send a message to every agent
        broadcast_lbl = tk.Label(right_frame, text="ENVIRONMENT BROADCAST", bg="#212529", fg="#f8f9fa", font=("Arial", 10, "bold"))
        broadcast_lbl.pack(anchor="w", pady=(10, 5))

        entry_row = tk.Frame(right_frame, bg="#212529")
        entry_row.pack(fill=tk.X)

        self.broadcast_entry = tk.Entry(entry_row, bg="#2c3034", fg="white", insertbackground="white")
        self.broadcast_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.broadcast_entry.bind("<Return>", lambda _e: self.send_broadcast())

        send_btn = tk.Button(entry_row, text="Send", command=self.send_broadcast, fg="#0d6efd", bg="white", relief=tk.FLAT)
        send_btn.pack(side=tk.RIGHT, padx=(5, 0))

        # 4. Simulation controls — pause/resume all agents and a meeting test.
        controls_row = tk.Frame(right_frame, bg="#212529")
        controls_row.pack(anchor="w", fill=tk.X, pady=(10, 0))

        self.pause_btn = tk.Button(controls_row, text="⏸ Pause Agents", command=self.toggle_pause,
                                   bg="white", fg="#fd7e14", relief=tk.FLAT, width=16)
        self.pause_btn.pack(side=tk.LEFT)

        test_btn = tk.Button(controls_row, text="TEST: Call Meeting", command=self.test_call_meeting,
                             bg="white", fg="#dc3545", relief=tk.FLAT)
        test_btn.pack(side=tk.LEFT, padx=(8, 0))

    def toggle_pause(self):
        """Pauses or resumes all agents and the world via the environment."""
        paused = self.env.toggle_pause()
        if paused:
            self.pause_btn.config(text="▶ Resume Agents", fg="#28a745")
        else:
            self.pause_btn.config(text="⏸ Pause Agents", fg="#fd7e14")
        print(f"[UI] Simulation {'PAUSED' if paused else 'RESUMED'}")

    def test_call_meeting(self):
        """Test hook: triggers an emergency meeting as if an agent called it."""
        # Use the first registered agent as the caller, falling back to a label
        caller = next(iter(self.env.players), "TEST")
        success = self.env.call_meeting(caller, reason="")
        print(f"[UI] Test meeting triggered by {caller}: success={success}")

    def send_broadcast(self):
        """Pushes the entered message from the environment to all agents."""
        message = self.broadcast_entry.get().strip()
        if not message:
            return
        delivered = self.env.broadcast_message(message, sender="Environment")
        print(f"[UI] Broadcast '{message}' delivered to {delivered}")
        self.broadcast_entry.delete(0, tk.END)

    def process_ui_queue(self):
        """Drains data packets out of the thread queue and updates the visual interface components."""
        try:
            while True:
                msg = self.ui_queue.get_nowait()
                msg_type = msg.get("type")
                a_id = msg.get("id")
                role = msg.get("role")
                alive = msg.get("alive")

                if msg_type == "register":
                    # Instantiate a visual node/circle indicator on the canvas map
                    color = msg.get("color")
                    self.agent_map_markers[a_id] = self.canvas.create_oval(0, 0, 14, 14, fill=color, outline="white", width=1)
                    #self.tree.insert("", "end", iid=a_id, values=(a_id, msg.get("room"), "Registered to Lobby", role, alive))
                    self.tree.insert("", "end", iid=a_id, values=(a_id, role, alive, msg.get("room"), "-", "-"))
                    # Open a thinking tab for this agent.
                    self.ensure_think_tab(a_id)

                elif msg_type == "thinking":
                    self.append_thought(a_id, msg.get("text", ""), msg.get("kind", "thought"))

                elif msg_type == "death":
                    # Mark the agent dead in the matrix and dim its map marker.
                    if self.tree.exists(a_id):
                        current_values = self.tree.item(a_id, "values")
                        self.tree.item(a_id, values=(a_id, current_values[1], "DEAD",
                                                     current_values[3], current_values[4], current_values[5]),
                                       tags=("dead",))
                    marker = self.agent_map_markers.get(a_id)
                    if marker is not None:
                        self.canvas.itemconfigure(marker, fill="#495057", outline="#dc3545")

                elif msg_type == "body_removed":
                    # Body was reported: hide its marker and flag it in the matrix.
                    marker = self.agent_map_markers.get(a_id)
                    if marker is not None:
                        self.canvas.itemconfigure(marker, state="hidden")
                    if self.tree.exists(a_id):
                        current_values = self.tree.item(a_id, "values")
                        self.tree.item(a_id, values=(a_id, current_values[1], "REPORTED",
                                                     current_values[3], current_values[4], current_values[5]),
                                       tags=("dead",))

                elif msg_type == "update_coords":
                    x, y = msg.get("x"), msg.get("y")
                    cr = msg.get("current_room")

                    # Dynamically offset vector coords around center point to render indicator
                    marker = self.agent_map_markers.get(a_id)
                    if marker is None:
                        continue
                    self.canvas.coords(marker, x-7, y-7, x+7, y+7)
                    
                    # Update matrix cells while keeping logs intact
                    current_values = self.tree.item(a_id, "values")
                    self.tree.item(a_id, values=(a_id, current_values[1], current_values[2], msg.get("room"), current_values[4], current_values[5]))

                elif msg_type == "update_target_room":                    
                    current_values = self.tree.item(a_id, "values")
                    self.tree.item(a_id, values=(a_id, current_values[1], current_values[2], current_values[3], msg.get("target_room"),current_values[5]))

                elif msg_type == "status":
                    current_values = self.tree.item(a_id, "values")
                    prev_room = msg.get("previous_room", current_values[5])
                    self.tree.item(
                        a_id,
                        values=(a_id, current_values[1], current_values[2], msg.get("room"), current_values[4], prev_room),
                    )


                self.ui_queue.task_done()
        except queue.Empty:
            pass

        # Refresh the task table directly from the environment each tick so that
        # in-progress countdowns and completions show up live.
        self.refresh_task_panel()
        self.refresh_meeting_panel()

        # Schedule the next queue checking tick
        self.root.after(30, self.process_ui_queue)

    def refresh_meeting_panel(self):
        """Renders the live meeting status, transcript, votes, and outcome."""
        winner = getattr(self.env, "winner", None)
        m = self.env.meeting

        if winner:
            self.meeting_status_lbl.config(text=f"🏆  GAME OVER — {winner} win!", fg="#ffd700")
        elif m:
            phase = m["phase"]
            remaining = max(0, int(m["deadline"] - time.time()))
            phase_label = phase.upper()
            if phase == "discussion":
                phase_label += f" (round {m.get('round', 1)}/{m.get('total_rounds', 1)})"
            self.meeting_status_lbl.config(
                text=f"🚨 MEETING · {phase_label} · called by {m['called_by']} · {remaining}s left",
                fg="#0dcaf0")
        else:
            self.meeting_status_lbl.config(text="No active meeting", fg="#6c757d")

        # Build the body text (transcript / votes / result).
        lines = []  # list of (text, tag)
        if m:
            lines.append((f"Reason: {m.get('reason') or '—'}", "statement"))
            lines.append(("Discussion:", "statement"))
            if m["transcript"]:
                for s in m["transcript"]:
                    lines.append((f"  {s['speaker']}: {s['message']}", "statement"))
            else:
                lines.append(("  (waiting for statements…)", "statement"))
            if phase in ("voting", "results"):
                lines.append((f"Votes ({len(m['votes'])}/{len(self.env.living_player_ids())}):", "vote"))
                if m["votes"]:
                    for voter, target in m["votes"].items():
                        lines.append((f"  {voter} → {target}", "vote"))
                else:
                    lines.append(("  (no votes yet)", "vote"))
            if phase == "results" and m.get("result"):
                lines.append((f"RESULT: {m['result']}", "result"))
        elif winner:
            lines.append((f"The {winner} have won the game.", "result"))

        # Only rewrite the widget when content changed (avoids flicker/scroll jitter).
        signature = tuple(lines)
        if signature == self._meeting_text_cache:
            return
        self._meeting_text_cache = signature
        self.meeting_text.config(state=tk.NORMAL)
        self.meeting_text.delete("1.0", tk.END)
        for text, tag in lines:
            self.meeting_text.insert(tk.END, text + "\n", (tag,))
        self.meeting_text.see(tk.END)
        self.meeting_text.config(state=tk.DISABLED)

    def ensure_think_tab(self, agent_id):
        """Creates a notebook tab + scrolling text view for an agent if needed."""
        if agent_id in self.agent_think_views:
            return
        view = scrolledtext.ScrolledText(
            self.think_notebook, bg="#111215", fg="#e9ecef", wrap=tk.WORD,
            height=10, font=("Consolas", 9), insertbackground="white",
            borderwidth=0, highlightthickness=0,
        )
        # Colour each line by the kind of thought it represents.
        view.tag_configure("cycle", foreground="#6ea8fe", font=("Consolas", 9, "bold"))
        view.tag_configure("prompt", foreground="#adb5bd")
        view.tag_configure("thought", foreground="#e9ecef")
        view.tag_configure("tool", foreground="#0dcaf0")
        view.tag_configure("final", foreground="#28a745")
        view.tag_configure("error", foreground="#dc3545")
        view.configure(state=tk.DISABLED)
        self.think_notebook.add(view, text=agent_id)
        self.agent_think_views[agent_id] = view

    def append_thought(self, agent_id, text, kind="thought"):
        """Appends a line of reasoning to the agent's thinking tab."""
        self.ensure_think_tab(agent_id)
        view = self.agent_think_views.get(agent_id)
        if view is None:
            return
        view.configure(state=tk.NORMAL)
        view.insert(tk.END, text + "\n", (kind,))
        view.see(tk.END)  # auto-scroll to the newest line
        view.configure(state=tk.DISABLED)

    def refresh_task_panel(self):
        """Re-renders each task row from the live environment task state."""
        now = time.time()
        # Exclude paused time so countdowns freeze while the sim is paused.
        pause_offset = self.env.pause_offset()
        for tid, t in self.env.tasks.items():
            status = t["status"]
            by = t.get("completed_by") or t.get("started_by") or "-"

            # For in-progress tasks, show a live countdown of remaining seconds.
            if status == "in_progress" and t.get("started_at") is not None:
                remaining = max(0.0, self.env._task_duration(t) - (now - t["started_at"] - pause_offset))
                status_label = f"in_progress ({remaining:.0f}s)"
            else:
                status_label = status

            values = (tid, t["room"], f"{self.env._task_duration(t):.0f}s", status_label, by)
            if self.task_tree.exists(tid):
                self.task_tree.item(tid, values=values, tags=(status,))
            else:
                self.task_tree.insert("", "end", iid=tid, values=values, tags=(status,))

    def on_close(self):
        self.env.game_active = False
        self.root.destroy()