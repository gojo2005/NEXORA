"""Per-session run lifecycle. Only the Streamlit thread updates UI state."""

from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from threading import Thread
from time import perf_counter

from frontend.api_client import API
from frontend.config import BACKEND, DEFAULT_URL, base_url
from frontend.sse_client import APIError, TERMINAL


@dataclass
class Run:
    query: str
    research_id: str = ""
    stage: str = "Connecting"
    progress: float = 0
    answer: str = ""
    plan: dict = field(default_factory=dict)
    tasks: dict = field(default_factory=dict)
    result: dict | None = None
    error: str = ""
    request_seconds: float | None = None
    malformed: int = 0
    active: bool = True
    seen: set = field(default_factory=set)
    events: SimpleQueue = field(default_factory=SimpleQueue)

    def apply(self, event: dict) -> None:
        token = event.get("event_id")
        if not self.active or (token and token in self.seen):
            return
        if token:
            self.seen.add(token)
        kind = event["event_type"]
        data = event.get("data", {})
        uid = event.get("research_id")
        if uid:
            if self.research_id and self.research_id != uid:
                raise ValueError("Mismatched research ID")
            self.research_id = uid
        if kind == "malformed":
            self.malformed += 1
            return
        if event.get("progress") is not None:
            self.progress = max(self.progress, min(100, float(event["progress"])))
        labels = {
            "research_started": "Starting research", "cache_hit": "Loading cached research",
            "planning_started": "Planning", "plan_created": "Plan ready",
            "synthesis_started": "Synthesizing evidence", "answer_chunk": "Writing findings"
        }
        self.stage = labels.get(kind, self.stage)
        if kind == "plan_created":
            plan = data["plan"]
            self.plan = {"objective": plan["objective"], "tasks": plan["tasks"]}
            self.tasks = {task["task_id"]: {**task, "status": "planned"} for task in plan["tasks"]}
        elif kind.startswith("agent_"):
            self.stage = "Collecting evidence"
            key = event["task_id"]
            task = self.tasks.setdefault(key, {"task_id": key, "agent": event["agent"]})
            for name in ("objective", "query", "evidence_count", "execution_time_seconds", "errors", "warnings"):
                if name in data:
                    task[name] = data[name]
            task["status"] = data.get("status") or {
                "agent_started": "running", "agent_completed": "completed", "agent_failed": "failed"
            }[kind]
        elif kind == "answer_chunk" and isinstance(data.get("text"), str):
            self.answer += data["text"]
        elif kind in TERMINAL:
            result = data.get("response")
            if result and result["research_id"] == self.research_id:
                self.answer = result["answer"]
                self.result = result
                self.request_seconds = event.get("_request_seconds")
                self.stage = result["status"].title()
            else:
                self.error = "Research failed. Check the stored run in the library."
            self.active = False
            self.seen.clear()


def initialize(state):
    if "backend" not in state:
        try:
            state["backend"] = base_url(BACKEND)
        except ValueError as error:
            state["backend"] = DEFAULT_URL
            state["configuration_error"] = str(error)
    for name in ("workspace", "selected", "report_id", "run"):
        state.setdefault(name, None)
    state.setdefault("reads", {})


def _consume(api: API, payload: dict, events: SimpleQueue):
    try:
        started = perf_counter()
        for event in api.stream(payload):
            # Timestamp receipt before the UI polling interval adds any delay.
            if event.get("event_type") in TERMINAL:
                event = {**event, "_request_seconds": perf_counter() - started}
            events.put(event)
    except APIError as error:
        events.put(str(error))
    except Exception:
        events.put("Unable to read the research stream. Check research history.")
    finally:
        events.put(None)


def submit(state, api: API, payload: dict) -> bool:
    if state.get("run") and state["run"].active:
        return False
    run = Run(payload["query"])
    state["run"] = run
    Thread(target=_consume, args=(api, payload, run.events), daemon=True).start()
    return True


def poll(state) -> None:
    run = state["run"]
    if not run or not run.active:
        return
    while run.active:
        try:
            event = run.events.get_nowait()
        except Empty:
            return
        if not isinstance(event, dict):
            run.error = event or "Stream interrupted. Check the library for saved results."
            run.active = False
        else:
            try:
                run.apply(event)
            except (KeyError, TypeError, ValueError, AttributeError):
                run.malformed += 1
    state["reads"].clear()
