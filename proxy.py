"""
Reasoning Layer - FastAPI Proxy
--------------------------------
Sits between OpenClaw (or any agent) and the model APIs.
Exposes four endpoints:

  POST /route    - classify + suggest model for a prompt
  POST /log      - record outcome after a call completes
  POST /suggest  - dry-run model suggestion without logging
  POST /feedback - explicit quality override (quality_ok true/false)

Runs compressor on every incoming prompt before routing.
Logs everything to SQLite + ES.

Usage:
    cd ~/reasoning-layer
    docker compose up -d elasticsearch
    uvicorn proxy:app --reload --port 8000
"""

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
log = logging.getLogger("proxy")
from typing import Optional, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse
import anthropic as anthropic_sdk
from pydantic import BaseModel

from compressor import CompressorNode
from context_builder import classify_task, load_system_prompt, select_model
from reasoning_layer import ReasoningLogger, ReasoningEvent
import napper

load_dotenv()

# System prompt loaded once; nap context is injected fresh per-request
SYSTEM_PROMPT = load_system_prompt()

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
client = anthropic_sdk.AsyncAnthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None

# Models we explicitly request adaptive thinking on. (Opus 5.5 / Sonnet 5.5 /
# Haiku 5.5 all run adaptive by default; sending it explicitly documents intent.)
_THINKING_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}

# Approximate rates per 1M tokens (input, output) for cost logging
_RATES = {
    "claude-opus-5-5":   (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5":  (0.10,  0.50),   # <=100K-token prompts
    "claude-opus-4-8":   (5.00, 25.00),   # refusal fallback
    "claude-sonnet-5":   (2.00, 10.00),   # refusal fallback
}

# Where to retry when a model returns stop_reason="refusal" (safety classifier
# false positives). Haiku 5.5 has no fallback — a refusal there is returned as-is.
# Client-side because the pinned SDK predates the server-side `fallbacks` param.
_REFUSAL_FALLBACK = {
    "claude-opus-5-5":   "claude-opus-4-8",
    "claude-sonnet-5-5": "claude-sonnet-5",
}


def _tally_usage(tally: dict, model: str, resp) -> None:
    if not resp.usage:
        return
    i, o = resp.usage.input_tokens, resp.usage.output_tokens
    in_rate, out_rate = _RATES.get(model, (2.00, 10.00))
    tally["in"] += i
    tally["out"] += o
    tally["cost"] += (i * in_rate + o * out_rate) / 1_000_000
    tally["calls"] += 1

# ES layer is optional - if ES isn't running, routing still works via SQLite
try:
    from es_layer import ESMemoryNode as ESReasoningLayer
    os.environ.setdefault("ES_HOST", "http://localhost:9200")
    es = ESReasoningLayer()
    ES_AVAILABLE = True
except Exception as e:
    log.warning("Elasticsearch unavailable — routing will use SQLite only: %s", e)
    es = None
    ES_AVAILABLE = False


app = FastAPI(title="Reasoning Layer Proxy", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

compressor = CompressorNode()
logger = ReasoningLogger()


@app.on_event("startup")
async def _start_nap_watcher():
    consolidator = None
    try:
        from consolidator import Consolidator
        consolidator = Consolidator()
    except Exception:
        pass
    asyncio.create_task(napper.inactivity_watcher(client, consolidator))


# ---------------------------------------------------------------------------
# Cost tracker — in-memory, resets on restart
# ---------------------------------------------------------------------------

import collections as _collections

class _CostTracker:
    def __init__(self):
        self.total_cost   = 0.0
        self.total_calls  = 0
        self.by_model     = _collections.defaultdict(lambda: {"calls": 0, "cost": 0.0, "in": 0, "out": 0})
        self.by_task      = _collections.defaultdict(lambda: {"calls": 0, "cost": 0.0})
        self.recent       = []   # last 50 requests
        self._start       = time.time()

    def record(self, model: str, task: str, input_tokens: int, output_tokens: int, cost: float):
        self.total_cost  += cost
        self.total_calls += 1
        m = self.by_model[model]
        m["calls"] += 1; m["cost"] += cost; m["in"] += input_tokens; m["out"] += output_tokens
        t = self.by_task[task]
        t["calls"] += 1; t["cost"] += cost
        self.recent.append({
            "ts":    time.strftime("%H:%M:%S"),
            "model": model,
            "task":  task,
            "in":    input_tokens,
            "out":   output_tokens,
            "cost":  cost,
        })
        if len(self.recent) > 50:
            self.recent.pop(0)

    def uptime_hours(self) -> float:
        return (time.time() - self._start) / 3600

_cost = _CostTracker()


# ---------------------------------------------------------------------------
# Pending event store — Redis if available, in-memory fallback for local dev
# ---------------------------------------------------------------------------

_PENDING_TTL_SECS = 3600  # 1 hour


class _PendingStore:
    """
    Stores routing events between /route and /log calls.

    Redis mode  — shared across all proxy workers. Uses SETEX (atomic set+TTL)
                  and GETDEL (atomic get+delete). TTL auto-expires stale events,
                  no prune loop needed. Safe under concurrent writes.

    Fallback    — single in-memory dict. Fine for local dev. Breaks under
                  multiple workers or concurrent agents (use Redis in production).
    """

    def __init__(self, redis_url: str = None, ttl: int = _PENDING_TTL_SECS):
        self._ttl = ttl
        self._redis = None
        self._mem: dict[str, dict] = {}

        if redis_url:
            try:
                import redis as redis_lib
                client = redis_lib.Redis.from_url(redis_url, decode_responses=True)
                client.ping()
                self._redis = client
                log.info("Redis connected (%s) — pending events are shared across workers", redis_url)
            except Exception as e:
                log.warning("Redis unavailable (%s) — falling back to in-memory store (single-process only)", e)

    @property
    def backend(self) -> str:
        return "redis" if self._redis else "memory"

    def put(self, event_id: str, data: dict):
        """Store event. TTL starts now — if /log never comes, it auto-expires."""
        if self._redis:
            self._redis.setex(f"pending:{event_id}", self._ttl, json.dumps(data))
        else:
            self._mem[event_id] = {**data, "_started_at": time.time()}

    def pop(self, event_id: str) -> dict | None:
        """Atomically retrieve and delete. Returns None if expired or never existed."""
        if self._redis:
            raw = self._redis.getdel(f"pending:{event_id}")
            return json.loads(raw) if raw else None
        return self._mem.pop(event_id, None)

    def size(self) -> int:
        if self._redis:
            return len(self._redis.keys("pending:*"))
        return len(self._mem)

    def prune(self):
        """Prune stale entries. Only does work in memory fallback — Redis TTL handles it."""
        if self._redis:
            return
        cutoff = time.time() - self._ttl
        stale = [eid for eid, ev in self._mem.items() if ev.get("_started_at", 0) < cutoff]
        for eid in stale:
            log.warning("Pruning stale pending event %s (no /log within TTL)", eid)
            del self._mem[eid]


_pending = _PendingStore(redis_url=os.environ.get("REDIS_URL"))


# ---------------------------------------------------------------------------
# Conversation store — persists chat history across page refreshes
# ---------------------------------------------------------------------------

_SESSION_TTL_SECS = 30 * 24 * 3600   # 30 days
_SESSION_MAX_MSGS  = 200               # trim oldest messages beyond this

class _ConversationStore:
    """Redis-backed conversation history. Falls back to in-memory."""

    def __init__(self, redis_client=None):
        self._redis = redis_client
        self._mem: dict[str, list] = {}

    def get(self, session_id: str) -> list:
        if self._redis:
            raw = self._redis.get(f"session:{session_id}")
            return json.loads(raw) if raw else []
        return list(self._mem.get(session_id, []))

    def append(self, session_id: str, new_messages: list):
        history = self.get(session_id)
        history.extend(new_messages)
        history = history[-_SESSION_MAX_MSGS:]
        if self._redis:
            self._redis.setex(f"session:{session_id}", _SESSION_TTL_SECS, json.dumps(history))
        else:
            self._mem[session_id] = history

    def clear(self, session_id: str):
        if self._redis:
            self._redis.delete(f"session:{session_id}")
        else:
            self._mem.pop(session_id, None)


_conversations = _ConversationStore(
    redis_client=_pending._redis   # reuse the same Redis connection
)


def score_response_quality(
    response_text: str,
    output_tokens: Optional[int] = None,
    stop_reason: Optional[str] = None,
) -> float:
    """
    Heuristic quality score (0.0–1.0) based on observable response signals.
    Not ground truth — good enough to drive model routing decisions over time.
    """
    if not response_text or stop_reason == "refusal":
        return 0.0

    # Penalize very short responses (likely a refusal or error)
    length_score = 1.0 if len(response_text) >= 50 else 0.3

    # Penalize refusal / error language
    refusal_signals = ["i cannot", "i can't", "i'm unable", "i am unable", "i apologize",
                       "error occurred", "something went wrong"]
    refusal_score = 0.2 if any(s in response_text.lower() for s in refusal_signals) else 1.0

    # Penalize truncation — the API tells us directly via stop_reason
    truncation_score = 0.6 if stop_reason == "max_tokens" else 1.0

    return round(length_score * 0.3 + refusal_score * 0.5 + truncation_score * 0.2, 3)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class RouteRequest(BaseModel):
    prompt: str
    call_site: str = "default"

class RouteResponse(BaseModel):
    event_id: str
    model: str
    task_type: str
    reason: str
    compressed_prompt: str
    tokens_saved: int
    similar_past_decisions: list = []
    blocked: bool = False

class LogRequest(BaseModel):
    event_id: str
    quality_score: float
    latency_ms: int
    output_tokens: Optional[int] = None

class FeedbackRequest(BaseModel):
    event_id: str
    quality_ok: bool

class SuggestRequest(BaseModel):
    prompt: str

class SuggestResponse(BaseModel):
    model: str
    task_type: str
    confidence: float
    based_on: list = []

class RememberRequest(BaseModel):
    fact: str
    subject: Optional[str] = None
    confidence: float = 1.0

class RecallRequest(BaseModel):
    query: str
    top_k: int = 5


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/route", response_model=RouteResponse)
async def route_request(req: RouteRequest):
    """
    Main routing endpoint. Called by OpenClaw before every model call.
    1. Compress the prompt
    2. Classify the task type
    3. Query ES for similar past decisions
    4. Select the best model
    5. Return routing decision + compressed prompt
    """
    _pending.prune()

    # Step 1: compress
    compression = compressor.compress(
        text=req.prompt,
        call_site=req.call_site,
    )

    if compression.blocked:
        return RouteResponse(
            event_id="",
            model="",
            task_type="",
            reason=f"call_site '{req.call_site}' is blocked — skip this LLM call",
            compressed_prompt="",
            tokens_saved=compression.tokens_saved,
            blocked=True,
        )

    compressed = compression.compressed_text
    task_weights = classify_task(compressed)
    task_type = max(task_weights, key=task_weights.get)

    # Step 2: query ES for similar past decisions
    similar = []
    if ES_AVAILABLE:
        try:
            similar = es.find_similar(compressed, top_k=3)
        except Exception as e:
            log.warning("ES find_similar failed, falling back to SQLite routing: %s", e)

    # Step 3: select model
    model, reason = select_model(task_weights, similar)

    # Step 4: store pending event so /log can close the loop
    event_id = str(uuid.uuid4())[:8]
    _pending.put(event_id, {
        "call_site": req.call_site,
        "task_type": task_type,
        "model_selected": model,
        "routing_reason": reason,
        "input_tokens": compression.compressed_tokens,
        "request_text": compressed,
        "tokens_saved": compression.tokens_saved,
    })

    return RouteResponse(
        event_id=event_id,
        model=model,
        task_type=task_type,
        reason=reason,
        compressed_prompt=compressed,
        tokens_saved=compression.tokens_saved,
        similar_past_decisions=[
            {"task_type": s["task_type"], "model": s["model_selected"], "score": round(s["similarity_score"], 3)}
            for s in similar
        ],
    )


@app.post("/log")
async def log_outcome(req: LogRequest):
    """
    Close the feedback loop after a model call completes.
    Records outcome to SQLite and indexes to ES for future routing.
    """
    pending = _pending.pop(req.event_id)
    if not pending:
        raise HTTPException(status_code=404, detail=f"No pending event with id '{req.event_id}'")

    event = ReasoningEvent(
        call_site=pending["call_site"],
        task_type=pending["task_type"],
        model_selected=pending["model_selected"],
        routing_reason=pending["routing_reason"],
        input_tokens=pending["input_tokens"],
        output_tokens=req.output_tokens,
        latency_ms=req.latency_ms,
        quality_score=req.quality_score,
        request_text=pending["request_text"],
    )

    db_id = logger.log(event)

    # Index to ES if available
    if ES_AVAILABLE:
        try:
            es.index_event(
                event_id=req.event_id,
                request_text=pending["request_text"],
                task_type=pending["task_type"],
                model_selected=pending["model_selected"],
                quality_score=req.quality_score,
                latency_ms=req.latency_ms,
                # If the compressor discarded tokens, phosphorylate at index time so
                # the NREM consolidation pass extracts semantic/procedural value
                # before those episodic details are gone from the context window.
                phosphorylated=pending.get("tokens_saved", 0) > 0,
            )
        except Exception as e:
            log.error("ES index_event failed — event %s not indexed: %s", req.event_id, e)

    return {"ok": True, "db_id": db_id}


@app.post("/feedback")
async def record_feedback(req: FeedbackRequest):
    """
    Explicit user feedback on a completed response.
    Overrides the heuristic quality score with ground truth:
      quality_ok=true  → 1.0 (confirmed good)
      quality_ok=false → 0.1 (confirmed bad — low but not zero, preserves model info)
    """
    if not ES_AVAILABLE:
        raise HTTPException(status_code=503, detail="ES not available — feedback cannot be stored")

    score = 1.0 if req.quality_ok else 0.1
    try:
        es.update_feedback(event_id=req.event_id, quality_ok=req.quality_ok, quality_score=score)
    except Exception as e:
        log.error("ES update_feedback failed for event %s: %s", req.event_id, e)
        raise HTTPException(status_code=500, detail=f"Failed to record feedback: {e}")

    log.info("Feedback recorded: event=%s quality_ok=%s score=%s", req.event_id, req.quality_ok, score)
    return {"ok": True, "event_id": req.event_id, "quality_score": score}


@app.post("/suggest", response_model=SuggestResponse)
async def suggest_model(req: SuggestRequest):
    """
    Dry-run model suggestion. No logging, no side effects.
    Useful for pre-flight checks or UI previews.
    """
    task_weights = classify_task(req.prompt)
    task_type = max(task_weights, key=task_weights.get)

    similar = []
    suggestion = None
    confidence = 0.5

    if ES_AVAILABLE:
        try:
            candidates = es.find_similar(req.prompt, top_k=10)
            good = [e for e in candidates if (e.get("quality_score") or 0.5) >= 0.7]
            model_votes: dict[str, float] = {}
            for e in good:
                m = e.get("model_selected")
                if m:
                    model_votes[m] = model_votes.get(m, 0.0) + e.get("kline_score", 1.0)
            if model_votes:
                suggestion = max(model_votes, key=lambda m: model_votes[m])
                confidence = 0.85 if len(good) >= 3 else 0.65
            similar = candidates[:3]
        except Exception as e:
            log.warning("ES find_similar failed, falling back to task-type routing: %s", e)

    model, _ = select_model(task_weights, similar)
    if suggestion:
        model = suggestion

    return SuggestResponse(
        model=model,
        task_type=task_type,
        confidence=confidence,
        based_on=[
            {"task_type": s["task_type"], "model": s["model_selected"], "score": round(s["similarity_score"], 3)}
            for s in similar
        ],
    )


class Message(BaseModel):
    role: str
    content: str

class CompleteRequest(BaseModel):
    messages: List[Message]
    call_site: str = "default"
    stream: bool = False
    session_id: Optional[str] = None

def _prepare_messages(req: CompleteRequest, compressed_prompt: str) -> tuple[list, str]:
    """Split system message, inject compressed prompt, return (messages, system_prompt)."""
    system_msg = ""
    non_system = []
    for m in [m.dict() for m in req.messages]:
        if m["role"] == "system":
            system_msg = m["content"]
        else:
            non_system.append(m)

    if not system_msg:
        system_msg = SYSTEM_PROMPT

    for i in range(len(non_system) - 1, -1, -1):
        if non_system[i]["role"] == "user":
            non_system[i]["content"] = compressed_prompt
            break

    return non_system, system_msg


async def _stream_response(kwargs: dict, event_id: str, t0: float) -> StreamingResponse:
    async def _stream():
        chunks = []
        async with client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                chunks.append(text)
                yield f"data: {text}\n\n"
            final = await stream.get_final_message()
        full_text = "".join(chunks)
        output_tokens = final.usage.output_tokens if final.usage else None
        await log_outcome(LogRequest(
            event_id=event_id,
            quality_score=score_response_quality(full_text, output_tokens, final.stop_reason),
            latency_ms=int((time.time() - t0) * 1000),
            output_tokens=output_tokens,
        ))
        yield "data: [DONE]\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Filesystem + shell tools — available in every /complete call
# ---------------------------------------------------------------------------

import subprocess as _subprocess

# Support tools (prototype): off by default so the normal setup is unchanged.
# Turn on with SUPPORT_TOOLS=1 to give Astrid the ticket and log tools.
SUPPORT_TOOLS_ON = os.environ.get("SUPPORT_TOOLS") == "1"
if SUPPORT_TOOLS_ON:
    import support_tools

FILESYSTEM_TOOLS = [
    {
        "name": "read_file",
        "description": "Read the full contents of a file at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file, creating it (and any parent dirs) if needed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path":    {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "list_directory",
        "description": "List files and subdirectories at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "bash",
        "description": "Execute a bash command and return stdout + stderr. 30-second timeout.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
]


def _execute_tool(name: str, inputs: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (output, is_error)."""
    try:
        return _run_tool(name, inputs), False
    except Exception as e:
        return f"error: {e}", True


def _run_tool(name: str, inputs: dict) -> str:
    if name == "read_file":
        path = os.path.expanduser(inputs["path"])
        with open(path) as f:
            return f.read()
    elif name == "write_file":
        path = os.path.expanduser(inputs["path"])
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write(inputs["content"])
        return f"ok: wrote {len(inputs['content'])} chars to {path}"
    elif name == "list_directory":
        path = os.path.expanduser(inputs["path"])
        return "\n".join(sorted(os.listdir(path)))
    elif name == "bash":
        result = _subprocess.run(
            inputs["command"],
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=os.path.expanduser("~"),
        )
        out = (result.stdout + result.stderr).strip()[:8000] or "(no output)"
        if result.returncode != 0:
            out += f"\n(exit code {result.returncode})"
        return out
    elif SUPPORT_TOOLS_ON and name in support_tools.TOOL_NAMES | set(support_tools.NEVER):
        # Guardrails live in support_tools; a refusal raises and comes back is_error=True.
        return support_tools.execute(name, inputs)
    else:
        raise ValueError(f"unknown tool: {name}")


@app.post("/complete")
async def complete(req: CompleteRequest):
    """
    Full inference endpoint. Route + compress + call model + log outcome.
    Drop-in replacement for direct model API calls.
    """
    if client is None:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not set")

    user_msg = next(
        (m.content for m in reversed(req.messages) if m.role == "user"), ""
    )
    route = await route_request(RouteRequest(prompt=user_msg, call_site=req.call_site))
    messages, system_msg = _prepare_messages(req, route.compressed_prompt)

    # Phosphorylation (compressor discarded tokens) is applied when /log indexes
    # the event to ES — the episodic doc doesn't exist until then.

    # Inject fresh nap context into system message on each request
    nap_ctx = napper.load_nap_context()
    if nap_ctx:
        system_msg = system_msg + nap_ctx

    t0 = time.time()
    kwargs = dict(model=route.model, messages=messages, max_tokens=16000, system=system_msg)
    if route.model in _THINKING_MODELS:
        kwargs["thinking"] = {"type": "adaptive"}

    if req.stream:
        return await _stream_response(kwargs, route.event_id, t0)

    # Always offer tools — discipline enforced via system prompt, not keyword gating
    kwargs["tools"] = FILESYSTEM_TOOLS + (support_tools.TOOL_DEFS if SUPPORT_TOOLS_ON else [])

    # Every API call in this request (loop rounds, refusal retries, forced final)
    # is tallied — billing is per call, so cost must be summed, not read off the last one.
    tally = {"in": 0, "out": 0, "cost": 0.0, "calls": 0}

    async def _call():
        resp = await client.messages.create(**kwargs)
        _tally_usage(tally, kwargs["model"], resp)
        # Client-side refusal fallback: retry once on the fallback model, then
        # stay on it for the rest of this request (sticky).
        fb = _REFUSAL_FALLBACK.get(kwargs["model"])
        if resp.stop_reason == "refusal" and fb:
            log.warning("refusal on %s (event %s) — retrying on %s",
                        kwargs["model"], route.event_id, fb)
            kwargs["model"] = fb
            resp = await client.messages.create(**kwargs)
            _tally_usage(tally, kwargs["model"], resp)
        return resp

    # Agentic tool loop — runs until model stops calling tools (max 10 iterations)
    tool_messages = list(messages)
    response = None
    for _iter in range(10):
        kwargs["messages"] = tool_messages
        response = await _call()
        if response.stop_reason == "refusal":
            break
        tool_blocks = [b for b in response.content if b.type == "tool_use"]
        if not tool_blocks:
            break
        tool_results = []
        for b in tool_blocks:
            output, is_error = _execute_tool(b.name, b.input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": b.id,
                "content": output,
                "is_error": is_error,
            })
        tool_messages.append({"role": "assistant", "content": response.content})
        tool_messages.append({"role": "user",      "content": tool_results})

    content = next((b.text for b in response.content if b.type == "text"), "")

    if response.stop_reason == "refusal":
        content = content or "(declined by the model's safety filters)"
    elif not content:
        # Loop exhausted without producing text — force a final no-tools response
        kwargs["messages"] = tool_messages
        kwargs.pop("tools", None)
        response = await _call()
        content = next((b.text for b in response.content if b.type == "text"), "(no response)")

    served_model = kwargs["model"]
    log.info(
        "cost: $%.5f  model=%s  in=%d  out=%d  calls=%d  task=%s",
        tally["cost"], served_model, tally["in"], tally["out"], tally["calls"], route.task_type,
    )
    _cost.record(served_model, route.task_type, tally["in"], tally["out"], tally["cost"])

    await log_outcome(LogRequest(
        event_id=route.event_id,
        quality_score=score_response_quality(
            content,
            response.usage.output_tokens if response.usage else None,
            response.stop_reason,
        ),
        latency_ms=int((time.time() - t0) * 1000),
        output_tokens=tally["out"],
    ))

    if req.session_id:
        _conversations.append(req.session_id, [
            {"role": "user",      "content": user_msg},
            {"role": "assistant", "content": content},
        ])

    # Record activity and write micro nap snapshot in background
    napper.touch_active()
    nap_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if isinstance(m.get("content"), str)
    ]
    nap_messages.append({"role": "assistant", "content": content})
    if client:
        asyncio.create_task(napper.write_micro_nap(nap_messages, client))

    return {
        "content": content,
        "model": served_model,
        "tokens_saved": route.tokens_saved,
        "task_type": route.task_type,
    }


@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """Load conversation history for a session."""
    return {"session_id": session_id, "messages": _conversations.get(session_id)}


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear a session's conversation history."""
    _conversations.clear(session_id)
    return {"ok": True, "session_id": session_id}


@app.post("/consolidate")
async def consolidate(batch_size: int = 50):
    """
    Trigger the NREM consolidation pass on-demand.
    Reads phosphorylated episodic events, extracts semantic/procedural value,
    then runs tier decay across all memory stores.
    """
    if not ES_AVAILABLE:
        raise HTTPException(status_code=503, detail="Memory store unavailable — ES not running")
    if client is None:
        raise HTTPException(status_code=503, detail="Anthropic client not configured")
    try:
        from consolidator import Consolidator
        c = Consolidator(es=es, anthropic_client=anthropic_sdk.AsyncAnthropic(api_key=ANTHROPIC_API_KEY))
        result = await c.run(batch_size=batch_size)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Consolidation failed: {e}")


@app.post("/memory/remember")
async def memory_remember(req: RememberRequest):
    """
    Store a semantic fact in long-term memory.
    Persists across sessions — available to all agents that share this reasoning layer.
    """
    if not ES_AVAILABLE:
        raise HTTPException(status_code=503, detail="Memory store unavailable — ES not running")
    try:
        doc_id = es.store_semantic(
            fact_text=req.fact,
            subject=req.subject,
            confidence=req.confidence,
        )
        return {"ok": True, "id": doc_id, "fact": req.fact}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to store memory: {e}")


@app.post("/memory/recall")
async def memory_recall(req: RecallRequest):
    """
    Retrieve relevant memories across all stores (episodic, semantic, procedural).
    Returns results ranked by k-line score — recency × activation × similarity.
    """
    if not ES_AVAILABLE:
        raise HTTPException(status_code=503, detail="Memory store unavailable — ES not running")
    try:
        results = es.recall_all(req.query, top_k=req.top_k)
        return {
            "query": req.query,
            "results": [
                {
                    "memory_type": r.get("memory_type"),
                    "content": r.get("fact_text") or r.get("skill_description") or r.get("request_text", ""),
                    "subject": r.get("subject"),
                    "tier": r.get("tier"),
                    "kline_score": round(r.get("kline_score", 0), 4),
                    "similarity_score": round(r.get("similarity_score", 0), 4),
                }
                for r in results
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recall failed: {e}")


@app.get("/")
async def chat_ui():
    return FileResponse(Path(__file__).parent / "chat.html")


@app.get("/usage")
async def usage():
    return {
        "total_cost_usd":  round(_cost.total_cost, 6),
        "total_calls":     _cost.total_calls,
        "uptime_hours":    round(_cost.uptime_hours(), 2),
        "by_model":        {k: {**v, "cost": round(v["cost"], 6)} for k, v in _cost.by_model.items()},
        "by_task":         {k: {**v, "cost": round(v["cost"], 6)} for k, v in _cost.by_task.items()},
        "recent":          list(reversed(_cost.recent[-20:])),
    }


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    u = await usage()
    rows = "".join(
        f"<tr><td>{r['ts']}</td><td>{r['model'].replace('claude-','')}</td>"
        f"<td>{r['task']}</td><td>{r['in']}</td><td>{r['out']}</td>"
        f"<td>${r['cost']:.5f}</td></tr>"
        for r in u["recent"]
    )
    model_rows = "".join(
        f"<tr><td>{m.replace('claude-','')}</td><td>{v['calls']}</td>"
        f"<td>{v['in']:,}</td><td>{v['out']:,}</td><td>${v['cost']:.5f}</td></tr>"
        for m, v in u["by_model"].items()
    )
    task_rows = "".join(
        f"<tr><td>{t}</td><td>{v['calls']}</td><td>${v['cost']:.5f}</td></tr>"
        for t, v in u["by_task"].items()
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta http-equiv="refresh" content="10"/>
<title>Astrid — Usage</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
:root{{--orange:#C4521A;--bg:#0d0b09;--bg2:#141210;--bg3:#1c1916;--border:#2a2420;--text:#F0EDE8;--dim:#9a9088;--muted:#4a4038}}
body{{background:var(--bg);color:var(--text);font-family:-apple-system,sans-serif;font-size:14px;padding:32px;-webkit-font-smoothing:antialiased}}
.stripe{{height:3px;background:var(--orange);position:fixed;top:0;left:0;right:0}}
h1{{font-family:"Didot","Big Caslon",Georgia,serif;font-style:italic;font-weight:400;font-size:22px;letter-spacing:.1em;color:var(--text);margin-bottom:28px;margin-top:12px}}
.cards{{display:flex;gap:16px;margin-bottom:28px;flex-wrap:wrap}}
.card{{background:var(--bg2);border:1px solid var(--border);border-radius:4px;padding:20px 24px;min-width:160px}}
.card .val{{font-size:28px;font-weight:300;color:var(--orange);letter-spacing:-.02em;margin-bottom:4px}}
.card .lbl{{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em}}
h2{{font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);margin-bottom:10px;margin-top:24px}}
table{{width:100%;border-collapse:collapse;background:var(--bg2);border:1px solid var(--border);border-radius:4px;overflow:hidden;margin-bottom:24px}}
th{{text-align:left;padding:10px 14px;font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);border-bottom:1px solid var(--border);font-weight:400}}
td{{padding:9px 14px;border-bottom:1px solid var(--border);color:var(--text);font-size:13px}}
tr:last-child td{{border-bottom:none}}
tr:hover td{{background:var(--bg3)}}
.note{{font-size:11px;color:var(--muted);margin-top:8px}}
</style>
</head>
<body>
<div class="stripe"></div>
<h1>Astrid</h1>
<div class="cards">
  <div class="card"><div class="val">${u['total_cost_usd']:.4f}</div><div class="lbl">Session Cost</div></div>
  <div class="card"><div class="val">{u['total_calls']}</div><div class="lbl">Total Calls</div></div>
  <div class="card"><div class="val">{u['uptime_hours']:.1f}h</div><div class="lbl">Uptime</div></div>
</div>

<h2>By Model</h2>
<table><tr><th>Model</th><th>Calls</th><th>Input tokens</th><th>Output tokens</th><th>Cost</th></tr>{model_rows}</table>

<h2>By Task</h2>
<table><tr><th>Task</th><th>Calls</th><th>Cost</th></tr>{task_rows}</table>

<h2>Recent Requests</h2>
<table><tr><th>Time</th><th>Model</th><th>Task</th><th>In</th><th>Out</th><th>Cost</th></tr>{rows}</table>
<p class="note">Refreshes every 10 seconds. Resets on proxy restart.</p>
</body></html>"""
    return HTMLResponse(html)


@app.get("/health")
async def health():
    return {
        "ok": True,
        "anthropic_ready": client is not None,
        "es_available": ES_AVAILABLE,
        "pending_events": _pending.size(),
        "pending_store": _pending.backend,
    }


# ---------------------------------------------------------------------------
