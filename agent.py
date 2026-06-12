
import asyncio
import json
import os

from dotenv import load_dotenv

# Load API keys (OPENROUTER_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY, ...) from a
# .env file so they land in os.environ before any model is built. Checks the
# project dir first, then the parent dir (matching open_router_limit.py).
load_dotenv()
load_dotenv(dotenv_path="../.env")

from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.adk.events.event import Event
from google.genai import types

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.planners import BuiltInPlanner

from typing import Dict, Any, List, Optional

import tools as tls
from among_us_environment import env
import skill

MAX_SESSION_EVENTS = 40
MAX_EVENTS_HISTORY = 8


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
# The agent can be driven by any of these LLM providers. Select one with the
# LLM_PROVIDER environment variable (or by passing `provider=` to the runner).
#
#   gemini      -> native ADK Gemini model (string passed straight to LlmAgent)
#   ollama      -> local models served by Ollama, via LiteLLM
#   openrouter  -> any OpenRouter-hosted model, via LiteLLM
#   litellm     -> any other LiteLLM-supported provider (openai, anthropic, ...)
#
# Per-provider defaults can be overridden with LLM_MODEL. Credentials/endpoints
# come from the usual env vars (OPENROUTER_API_KEY, OPENAI_API_KEY, etc.).

DEFAULT_PROVIDER = "ollama"

_DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "ollama": "ollama/gemma4:e4b",
    "openrouter": "google/gemini-2.5-flash",
    "openrouter_0": "google/gemini-2.5-flash",
    "openrouter_1": "google/gemma-4-26b-a4b-it",
    "openrouter_2": "anthropic/claude-3-haiku",
    "openrouter_3": "openrouter/anthropic/claude-3.5-sonnet",
    "litellm": "openai/gpt-4o-mini",
}


def build_model(provider: Optional[str] = None, model_name: Optional[str] = None):
    """Build the model object/string handed to ``LlmAgent``.

    Returns a plain model string for native Gemini, or a configured ``LiteLlm``
    instance for every other provider (Ollama, OpenRouter, OpenAI, ...).

    Resolution order for both args: explicit argument -> environment variable
    (``LLM_PROVIDER`` / ``LLM_MODEL``) -> built-in default.
    """
    provider = (provider or os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    model_name = model_name or os.environ.get("LLM_MODEL") or _DEFAULT_MODELS.get(provider)

    if model_name is None:
        raise ValueError(
            f"No model configured for provider '{provider}'. "
            f"Set LLM_MODEL or pass model_name=."
        )

    # Native Gemini: ADK accepts the bare model id as a string.
    if provider == "gemini":
        print(f"AGENT: Using native Gemini model '{model_name}'")
        return model_name

    # Everything else routes through LiteLLM. Build provider-specific kwargs
    # (api_key / api_base) so credentials are picked up explicitly.
    lite_kwargs: Dict[str, Any] = {}

    if provider.startswith('openrouter'): # == "openrouter":
        # LiteLLM understands the "openrouter/" prefix; make sure it carries one.
        if not model_name.startswith("openrouter/"):
            model_name = f"openrouter/{model_name}"
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if api_key:
            lite_kwargs["api_key"] = api_key
        # Allow overriding the OpenRouter endpoint if needed.
        api_base = os.environ.get("OPENROUTER_API_BASE")
        if api_base:
            lite_kwargs["api_base"] = api_base

        # OpenRouter unified reasoning control. Pick ONE form:
        #lite_kwargs["reasoning_effort"] = "high"          # low|medium|high  (o-series, etc.)
        # lite_kwargs["reasoning"] = {"max_tokens": 2048}  # token-budget form
        lite_kwargs["reasoning"] = {"max_tokens": 1024}  # token-budget form
        # lite_kwargs["reasoning"] = {"enabled": True}     # just turn it on
        lite_kwargs["drop_params"] = True   # silently drop reasoning params for models that don't support them


    elif provider == "ollama":
        # Local Ollama; honor a custom host if the user set one.
        api_base = os.environ.get("OLLAMA_API_BASE") or os.environ.get("OLLAMA_HOST")
        if api_base:
            lite_kwargs["api_base"] = api_base

    else:
        # Generic LiteLLM passthrough (openai/anthropic/groq/...). Let LiteLLM
        # read its standard env vars, but allow explicit overrides.
        api_key = os.environ.get("LLM_API_KEY")
        if api_key:
            lite_kwargs["api_key"] = api_key
        api_base = os.environ.get("LLM_API_BASE")
        if api_base:
            lite_kwargs["api_base"] = api_base

    
    print(f"AGENT: Using LiteLLM provider '{provider}' model '{model_name}' "
          f"(kwargs: {list(lite_kwargs.keys())})")

    return LiteLlm(model=model_name, **lite_kwargs, )


class ADKAgentRunner:
    def __init__(self, agent_id: str, role: str, cognition_throttle: float = 3.0,
                 provider: Optional[str] = None, model_name: Optional[str] = None):
        self.agent_id = agent_id
        self.role = role
        self.cognition_throttle = cognition_throttle
        # Resolve which LLM backend this agent uses (flag/env/default).
        self.provider = provider
        self.model_name = model_name
        self.is_alive = True
        self.app_name = "AmongUsSim"
        self.user_id = agent_id
        self.session_id = f"session_{agent_id}"
        

        self.rooms = env.get_rooms()
        self.tools = tls.get_tools_for_role(self.role)
        tools_names = [fn.__name__ for fn in self.tools]
        role_instruction = skill.build_system_instruction(
            agent_id=self.agent_id,
            role=self.role,
            tools_names=tools_names,
            room_names=list(self.rooms.keys()),
        )

        # Resolve the LLM backend from the provider flag / env / default.
        resolved_provider = (self.provider or os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
        model = build_model(self.provider, self.model_name)


        # Native Gemini surfaces its chain-of-thought only when asked to include
        # thoughts. Attach a thinking planner for the Gemini backend so the
        # `thought=True` parts (read in _execute_turn) are actually populated.
        # LiteLLM-backed providers ignore the planner and emit reasoning via
        # their own `reasoning_content`, so we don't attach it there.
        planner = None
        if resolved_provider == "gemini":
            thinking_budget = int(os.environ.get("GEMINI_THINKING_BUDGET", "1024"))
            planner = BuiltInPlanner(
                thinking_config=types.ThinkingConfig(
                    include_thoughts=True,
                    thinking_budget=thinking_budget,
                )
            )

        env.log_event('Agent Initialising',self.agent_id,{'model':model,'tools':tools_names,'instruction':role_instruction,'planner':bool(planner)})

        # Initialize the ADK Agent with tools and instruction
        self.agent = LlmAgent(
            name=self.agent_id,
            model=model,
            instruction=role_instruction,
            tools=self.tools,
            planner=planner,
        )

        # Manual tool dispatch table — required because LiteLlm/Ollama does not
        # auto-execute tool calls; ADK detects the intent but we must call the
        # Python function ourselves. Built from the same skill set as `tools`.
        self._tool_dispatch = tls.build_dispatch_table(self.tools)
# (Removed stale docstring fragment)
        
        # Session management for conversation history
        self.session_service = InMemorySessionService()
        
        # Track history of events to be used in later prompts
        self.events_history: List[str] = []

        # Track history of prompts to be used in later prompts
        self.prompt_history: List[str] = []
        
        # Create the Runner that orchestrates agent execution
        self.runner = Runner(
            agent=self.agent,
            app_name=self.app_name,
            session_service=self.session_service,

        )


    async def _init_session(self):
        """Initialize the session asynchronously."""
        await self.session_service.create_session(
            app_name=self.app_name,
            user_id=self.user_id,
            session_id=self.session_id
        )

        print(f"\nAGENT: INIT {self.agent_id} Session initialized")

    async def start_cognitive_loop(self):
        """Runs the independent, continuous LLM decision tree."""
        #print(f"\nAGENT: START COGNITIVE LOOP [{self.agent_id}] ADK LLM Brain Loop Activated.")

        env.log_event('Cognitive Loop Started',self.agent_id,{})
        
        # Initialize session before starting loop
        await self._init_session()
        
        while self.is_alive and env.game_active:
            env.log_event('While alive',self.agent_id,{})
        
            #print(f"\nAGENT: WHILE ALIVE [{self.agent_id}] Active and thinking....")


            # Sync liveness from the environment — if this agent was killed,
            # stop the cognitive loop (a dead agent does not think or act).
            if not env.players.get(self.agent_id, {}).get("alive", False):
                self.is_alive = False
                print(f"AGENT: {self.agent_id} has been killed — shutting down cognitive loop.")
                env.record_agent_thought(self.agent_id, "💀 You are dead. Cognitive loop stopped.", kind="error")
                break

            # While the simulation is paused, idle without calling the LLM.
            if env.paused:
                await asyncio.sleep(0.25)
                continue

            # If an emergency meeting is in session, participate (discuss/vote)
            # instead of taking normal actions.
            if env.meeting is not None:
                env.log_event(event_type='meeting',agent_id=self.agent_id,payload={})
                await self._participate_in_meeting()
                continue


            # If we're mid-task, do nothing else until it finishes. A task takes
            # its full duration and the agent cannot move or act while working.
            busy_remaining = env.get_busy_remaining(self.agent_id)
            if busy_remaining > 0:
                print(f"AGENT: {self.agent_id} busy completing task "
                      f"({busy_remaining:.1f}s remaining)...")
                await asyncio.sleep(min(busy_remaining, 2.0))
                continue

            try:
                # Build history context to append to prompt
                events_history_text = ""
                if self.events_history:
                    # Limit to last 8 events to prevent prompt context bloat
                    recent_events = self.events_history[-8:]
                    events_history_text = "[Action History]\n" + "\n".join(f"- {e}" for e in recent_events) + "\n\n"
                
                # Build the prompt with event history
                current_room = env.players[self.agent_id]["room"]

                # Drain any broadcast messages the environment sent to this agent
                broadcasts = env.consume_inbox(self.agent_id)
                broadcast_text = ""
                if broadcasts:
                    broadcast_text = (
                        "[Broadcast Messages from the Environment]\n"
                        + "\n".join(f"- {b['sender']}: {b['message']}" for b in broadcasts)
                        + "\n\n"
                    )
                    # Persist broadcasts in action history so they survive future cycles
                    for b in broadcasts:
                        self.events_history.append(f"Broadcast from {b['sender']}: {b['message']}")
                    print(f"\nAGENT: {self.agent_id} Received {len(broadcasts)} broadcast(s): "
                          f"{[b['message'] for b in broadcasts]}")

                # Agent prompt. Combine broadcasts, recent action history, live
                # situational context, and any role-specific text.
                situational_text = (
                    f"You are in the {current_room}. "
                    f"Rooms you can move to: {list(self.rooms.keys())}. "
                    "Decide your next action and call exactly one tool: use "
                    "`view_surroundings` to observe, `move_to_room` to relocate, "
                    "and your role tools to act."
                )
                role_prompt = skill.build_role_prompt(self.agent_id, self.role)
                prompt_text = (broadcast_text + events_history_text + situational_text + role_prompt).strip()
                if len(self.events_history) > MAX_EVENTS_HISTORY:
                    self.events_history = self.events_history[-MAX_EVENTS_HISTORY:]

                # Guarantee a non-empty user message. Providers like OpenRouter
                # (Anthropic/Bedrock) reject an empty `messages` array, which a
                # whitespace-only prompt produces once the system instruction is
                # split out — this is what caused the BadRequestError.
                if not prompt_text:
                    prompt_text = "Observe your surroundings and decide your next action."


                #print(f"\n[{self.agent_id}] Prompt to LLM: {prompt_text}\n")


                # Save each cycle prompt in prompt history
                self.prompt_history.append(prompt_text)
                
                """
                # Print the history of all prompts sent in this run so far
                print(f"\n================ [{self.agent_id}] ALL CYCLE PROMPTS HISTORY ================")
                for idx, p in enumerate(self.prompt_history):
                    print(f"Cycle {idx + 1} Prompt:\n{p}\n")
                print(f"========================================================================\n")
                """

                # Stream this cycle's context to the dashboard thinking tab.
                env.record_agent_thought(self.agent_id, f"── New cycle (in {current_room}) ──", kind="cycle")

                if broadcast_text:
                    env.record_agent_thought(self.agent_id, broadcast_text.strip(), kind="prompt")

                # Run one LLM turn (dispatches any tool calls it makes).

                env.log_event(event_type='agents turn',agent_id=self.agent_id,payload={'prompt':prompt_text})

                await self._execute_turn(prompt_text)

            except Exception as e:
                print(f"\nAGENT: [{self.agent_id}] ADK Loop Error: {type(e).__name__}: {e}")
                env.record_agent_thought(self.agent_id, f"Loop error: {type(e).__name__}: {e}", kind="error")

            # Throttle LLM calls
            await asyncio.sleep(self.cognition_throttle) # was 2.0

        # Loop has exited — either this agent died or the game finished.
        if not env.game_active:
            print(f"AGENT: {self.agent_id} — game over ({env.winner} win). Cognitive loop stopped.")
            env.record_agent_thought(
                self.agent_id,
                f"🏁 Game over — {env.winner} win. Cognitive loop stopped.",
                kind="cycle",
            )

    async def _append_tool_response(self, tool_name: str, result: str) -> None:
        """Feed manual tool dispatch results back into the ADK session."""
        session = await self.session_service.get_session(
            app_name=self.app_name,
            user_id=self.user_id,
            session_id=self.session_id,
        )
        if not session:
            return
        event = Event(
            author="user",
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=tool_name,
                            response={"result": str(result)},
                        )
                    )
                ],
            ),
        )
        await self.session_service.append_event(session, event)
        if len(session.events) > MAX_SESSION_EVENTS:
            session.events = session.events[-MAX_SESSION_EVENTS:]

    def _dispatch_tool(self, tool_name: str, tool_args: dict) -> str:
        """Execute a tool and return its string result."""
        fn = self._tool_dispatch.get(tool_name)
        if not fn:
            raise KeyError(f"No dispatch entry for tool '{tool_name}'")
        return str(fn(**tool_args))

    async def _execute_turn(self, prompt_text: str) -> str:
        """Runs a single LLM turn with `prompt_text`, dispatching any tool calls
        the model makes, and returns the final text response.

        Shared by the normal action loop and the meeting (discuss/vote) turns.
        """

        env.log_event(event_type='Excute turn',agent_id=self.agent_id,payload={})

        # The game may have ended (win condition met) while this turn was queued.
        # Don't call the LLM or take any action once the game is over.
        if not env.game_active:
            return ""

        # Save each turn's prompt for diagnostics.
        self.prompt_history.append(prompt_text)

        # Wrap in ADK Content format.
        content = types.Content(role="user", parts=[types.Part(text=prompt_text)])
        final_response = ""

        #print(f"\nAGENT: runner {self.agent_id} \nExecuting agent via runner... \n{content}")

        async for event in self.runner.run_async(
            user_id=self.user_id,
            session_id=self.session_id,
            new_message=content
        ):
            # --- RAW EVENT DIAGNOSTICS ---
            fn_calls = event.get_function_calls()

            #print(f"AGENT: {self.agent_id} RAW EVENT author={event.author} "
            #      f"is_final={event.is_final_response()} "
            #      f"fn_calls_count={len(fn_calls)}")
            
            env.log_event(event_type='turn results',agent_id=self.agent_id,payload={'tools used':len(fn_calls), 'content':event.content})

            # Extract and stream the LLM's internal thinking/reasoning. ADK maps
            # a provider's `reasoning_content` (LiteLLM) and native Gemini thinking
            # into Part objects flagged `thought=True`, so this covers every backend.
            if event.content and event.content.parts:

                thinking_parts = [part.text for part in event.content.parts if part.thought and part.text]
                reasoning_text = f"\n\n".join(thinking_parts)
                #env.log_event(event_type='turn results reasoning content',agent_id=self.agent_id,payload={'reasoning content':reasoning_text})
                #env.log_event(event_type='thinking parts',agent_id=self.agent_id,payload={'thinking parts':thinking_parts})
             
                for thought in thinking_parts:
                    print(f"AGENT: {self.agent_id} THOUGHT: {thought}")
                    
                    #env.record_agent_thought(self.agent_id, thought, kind="thought")



            # If the game finished mid-stream, stop processing this turn so no
            # further actions (kills, moves, votes) are dispatched after game over.
            if not env.game_active:
                print(f"AGENT: {self.agent_id} game over — aborting turn.")
                break

            # --- STRUCTURED TOOL CALL DISPATCH ---
            # Path 1: ADK parsed a proper function call object (ideal).
            dispatched = False
            for call in fn_calls:
                dispatched = True
                self.events_history.append(f"Called tool '{call.name}' with args {call.args}")
                print(f"AGENT: {self.agent_id} >>> Dispatching (structured) '{call.name}' args={call.args}")
                env.record_agent_thought(self.agent_id, f"→ {call.name}({call.args})", kind="tool")
                try:
                    result = self._dispatch_tool(call.name, call.args)
                    print(f"AGENT: {self.agent_id} <<< '{call.name}' returned: {result}")
                    self.events_history.append(f"Tool '{call.name}' returned: {result}")
                    env.record_agent_thought(self.agent_id, f"   ↳ {result}", kind="tool")
                    await self._append_tool_response(call.name, result)
                except Exception as tool_err:
                    err_msg = f"error: {tool_err}"
                    print(f"AGENT: {self.agent_id} Tool dispatch error '{call.name}': {tool_err}")
                    env.record_agent_thought(self.agent_id, f"   ↳ {err_msg}", kind="error")
                    await self._append_tool_response(call.name, err_msg)




            # Path 2: Ollama/LiteLlm emitted the call as plain-text JSON — parse it manually.
            if not dispatched and event.content and event.content.parts:
                for part in event.content.parts:
                    raw_text = part.text or ""
                    try:
                        import re
                        for json_match in re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}', raw_text, re.DOTALL):
                            blob = json_match.group()
                            try:
                                parsed = json.loads(blob)
                            except json.JSONDecodeError:
                                continue

                            tool_name = None
                            tool_args = None
                            if "name" in parsed and "arguments" in parsed:
                                tool_name = parsed["name"]
                                tool_args = parsed["arguments"]
                            elif "function" in parsed and isinstance(parsed["function"], dict):
                                tool_name = parsed["function"].get("name")
                                tool_args = parsed["function"].get("arguments", {})

                            if tool_name and tool_name in self._tool_dispatch:
                                print(f"AGENT: {self.agent_id} >>> Dispatching (text-parsed) '{tool_name}' args={tool_args}")
                                self.events_history.append(f"Called tool '{tool_name}' with args {tool_args}")
                                env.record_agent_thought(self.agent_id, f"→ {tool_name}({tool_args})", kind="tool")
                                try:
                                    result = self._dispatch_tool(tool_name, tool_args or {})
                                    print(f"AGENT: {self.agent_id} <<< '{tool_name}' returned: {result}")
                                    self.events_history.append(f"Tool '{tool_name}' returned: {result}")
                                    env.record_agent_thought(self.agent_id, f"   ↳ {result}", kind="tool")
                                    await self._append_tool_response(tool_name, result)
                                except Exception as tool_err:
                                    err_msg = f"error: {tool_err}"
                                    print(f"[{self.agent_id}] Text-parse dispatch error '{tool_name}': {tool_err}")
                                    env.record_agent_thought(self.agent_id, f"   ↳ {err_msg}", kind="error")
                                    await self._append_tool_response(tool_name, err_msg)
                                break
                    except Exception as parse_err:
                        print(f"AGENT: {self.agent_id} Text-parse scan error: {parse_err}")

            # Log any tool response outputs (from native ADK execution, if any).
            for resp in event.get_function_responses():
                self.events_history.append(f"Tool '{resp.name}' returned: {resp.response}")

            if event.is_final_response():
                print(f"AGENT: {self.agent_id} *** FINAL RESPONSE RECEIVED ***")
                if event.content and event.content.parts and event.content.parts[0].text:
                    final_response = event.content.parts[0].text
                    self.events_history.append(f"Decided (Final Response): {final_response}")
                    env.record_agent_thought(self.agent_id, final_response, kind="final")
                break




        return final_response

    # --- Meeting participation ---

    async def _participate_in_meeting(self):
        """Drives this agent through the active meeting's discussion/voting."""
        m = env.meeting
        if not m:
            return
        phase = m.get("phase")
        if phase == "discussion":
            if self.agent_id in m["spoken"]:
                await asyncio.sleep(0.5)  # already spoke; wait for others
                return
            await self._meeting_discuss()
        elif phase == "voting":
            if self.agent_id in m["votes"]:
                await asyncio.sleep(0.5)  # already voted; wait for tally
                return
            await self._meeting_vote()
        else:  # results phase
            await asyncio.sleep(0.5)

    async def _meeting_discuss(self):
        """Generate one discussion statement (with a deterministic fallback)."""
        m = env.meeting
        if not m:
            return
        living = env.living_player_ids()
        role_hint = (
            "As the IMPOSTOR, deflect suspicion and act like an innocent crewmate. "
            "Cast subtle doubt on others. Never admit you are the impostor."
            if self.role == "impostor" else
            "As a CREWMATE, share any genuine suspicions to help identify the impostor."
        )
        round_no = m.get("round", 1)
        total_rounds = m.get("total_rounds", 1)
        round_hint = (
            "This is the first round — share your initial observations."
            if round_no == 1 else
            "This is a follow-up round — react to what others said and refine your case."
        )
        prompt = (
            f"An EMERGENCY MEETING is in session (called by {m['called_by']}; "
            f"reason: {m['reason'] or 'unspecified'}).\n"
            f"Discussion round {round_no} of {total_rounds}. {round_hint}\n"
            f"Discussion so far:\n{env.format_transcript()}\n\n"
            f"Players still alive: {living}.\n{role_hint}\n"
            f"Make ONE short statement to the group by calling the `speak` tool with "
            f"agent_id='{self.agent_id}' and message set to what you want to say."
        )
        env.record_agent_thought(self.agent_id, f"── Meeting: discussion round {round_no}/{total_rounds} ──", kind="cycle")
        try:
            final = await self._execute_turn(prompt)
        except Exception as e:
            print(f"AGENT: {self.agent_id} discuss turn error: {e}")
            final = ""
        # Fallback: if the model didn't call `speak`, use its text as the statement.
        if env.game_active and env.meeting and self.agent_id not in env.meeting["spoken"]:
            statement = (final or "").strip() or "I don't have anything to add right now."
            env.agent_speak(self.agent_id, statement)

    async def _meeting_vote(self):
        """Cast one vote (with a deterministic fallback)."""
        candidates = [pid for pid in env.living_player_ids() if pid != self.agent_id]
        role_hint = (
            "As the IMPOSTOR, vote to eject a CREWMATE (ideally whoever suspects you), "
            "or 'skip' if a vote would expose you."
            if self.role == "impostor" else
            "As a CREWMATE, vote for whoever you most suspect is the impostor, or 'skip' "
            "if you truly have no lead."
        )
        prompt = (
            f"VOTING PHASE of the emergency meeting.\n"
            f"Discussion transcript:\n{env.format_transcript()}\n\n"
            f"You may vote to eject one of these players: {candidates}, or 'skip'.\n{role_hint}\n"
            f"Cast your vote by calling the `vote` tool with agent_id='{self.agent_id}' and "
            f"target_id set to one of {candidates + ['skip']}."
        )
        
        env.record_agent_thought(self.agent_id, "── Meeting: voting turn ──", kind="cycle")

        try:
            final = await self._execute_turn(prompt)
        except Exception as e:
            print(f"AGENT: {self.agent_id} vote turn error: {e}")
            final = ""
        # Fallback: if the model didn't call `vote`, infer a target from its text.
        if env.game_active and env.meeting and self.agent_id not in env.meeting["votes"]:
            target = "skip"
            low = (final or "").lower()
            for pid in candidates:
                if pid.lower() in low:
                    target = pid
                    break
            env.agent_vote(self.agent_id, target)
