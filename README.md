# Context Layer

A drop-in context layer for Claude-powered agents. Route smarter, compress aggressively, remember everything.

```
Agent → POST /complete → Context Layer → Claude API
                              ↓
                    compress · classify · route
                    log · score · remember
```

**Works with any agent.** Astrid (the agent this was built for), Claude Code through MCP, or your own pipeline: if it makes Claude calls, this layer makes them cheaper and smarter.

> Formerly *Reasoning Layer*. The project was renamed; module names (`reasoning_layer.py`) and environment variables (`REASONING_LAYER_*`) still use the old name.

---

## What it does

Most agent stacks route every call to the same model at full context. A memory filing task costs the same as a deep reasoning task. Context windows fill up with noise. Nothing is remembered between sessions.

The Context Layer fixes all three:

- **Routes** each task to the right model tier: Opus for planning, Sonnet for reasoning, Haiku for memory ops
- **Compresses** context before it hits the model: 88–98% token reduction on the heaviest background call sites
- **Remembers**: a four-store memory architecture (episodic, semantic, procedural, epigenomic) that persists and improves across sessions
- **Learns**: k-line scoring means routing decisions get smarter with every call
- **Supports support teams (prototype)**: ticket and log tools for a support-engineering agent, with permission levels enforced in code

---

## Architecture

```
                        ┌─────────────────────────────┐
                        │        Context Layer         │
                        │                              │
Agent / Astrid ────────▶│  /route   /complete  /log   │──────▶ Claude API
                        │  /suggest /feedback          │
                        │                              │
                        │  ┌──────────┐  ┌─────────┐  │
                        │  │Compressor│  │ Context │  │
                        │  │  Node    │  │ Builder │  │
                        │  └──────────┘  └─────────┘  │
                        │         ↓           ↓        │
                        │  ┌──────────────────────┐   │
                        │  │   Memory Layer (ES)   │   │
                        │  │  episodic · semantic  │   │
                        │  │  procedural · epigeno │   │
                        │  └──────────────────────┘   │
                        │         ↓                    │
                        │  ┌──────────────────────┐   │
                        │  │  Pending Event Store  │   │
                        │  │  Redis · in-memory    │   │
                        │  └──────────────────────┘   │
                        └──────────────┬──────────────┘
                                       │ SUPPORT_TOOLS=1
                        ┌──────────────▼──────────────┐
  Any agent via MCP ───▶│   Support tools (prototype)  │
  (support_mcp.py)      │ auto · human approves · never│
                        └─────────────────────────────┘
```

---

## Quick Start

```bash
git clone https://github.com/sarahkatebyte/context-layer
cd context-layer

# Start Elasticsearch + Redis
docker compose up -d

# Install dependencies
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Add your key
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env

# Run the proxy
uvicorn proxy:app --reload --port 8000

# Verify
curl http://localhost:8000/health
```

```json
{
  "ok": true,
  "anthropic_ready": true,
  "es_available": true,
  "pending_events": 0,
  "pending_store": "redis"
}
```

---

## Components

### `proxy.py` — The Inference Proxy

FastAPI server. Drop-in replacement for direct Anthropic API calls. Every request is compressed, routed, logged, and remembered automatically.

**Endpoints:**

| Method | Path | What it does |
|--------|------|--------------|
| `POST` | `/complete` | Route + compress + call model + log outcome |
| `POST` | `/route` | Classify and route without calling the model |
| `POST` | `/log` | Record outcome after an external model call |
| `POST` | `/suggest` | Dry-run model suggestion, no side effects |
| `POST` | `/feedback` | Explicit quality override (`quality_ok: true/false`) |
| `POST` | `/consolidate` | Run the NREM consolidation pass on demand |
| `POST` | `/memory/remember` | Store a semantic fact |
| `POST` | `/memory/recall` | Recall memories across all stores |
| `GET`  | `/session/{session_id}` | Chat history for a session (Redis) |
| `GET`  | `/usage` | Token and cost totals by model and task |
| `GET`  | `/dashboard` | Usage dashboard (HTML) |
| `GET`  | `/health` | Status of all subsystems |
| `GET`  | `/` | Chat UI |

**Cost is tracked per request.** Every Claude call in a request (tool-loop rounds, retries, the final call) is summed, so `/usage` reflects what was actually billed.

**Refusal fallback.** If Opus 5.5 or Sonnet 5.5 declines a request, the proxy retries once on a fallback model (`claude-opus-4-8` or `claude-sonnet-5`) and stays on it for the rest of that request.

**Adaptive thinking out of the box.** Opus and Sonnet calls automatically include `thinking: {type: "adaptive"}`. Haiku calls don't — it doesn't support it.

```python
# Before
response = anthropic.messages.create(model="claude-opus-5-5", messages=messages)

# After — routing, compression, memory, logging all happen automatically
response = requests.post("http://localhost:8000/complete", json={
    "messages": messages,
    "call_site": "my_agent"
})
```

---

### `context_builder.py` — Classifier + Router

Classifies prompts by task type and selects the right model tier. ES k-line scores override the rules when past data shows something better: a past decision is reused when its similarity is above 0.85 and its quality is at least 0.7. If that past decision used an older model, it's upgraded to the current model in the same family.

| Task type | Model | Why |
|-----------|-------|-----|
| `planning` | `claude-opus-5-5` | Multi-step planning needs the best judgment |
| `reasoning` | `claude-sonnet-5-5` | Strong reasoning, half the cost of Opus |
| `creative` | `claude-sonnet-5-5` | Creative tasks need nuance |
| `structured_output` | `claude-sonnet-5-5` | Reliable JSON and schema adherence |
| `memory_ops` | `claude-haiku-5-5` | Fast, cheap, good enough for retrieval |
| `simple_retrieval` | `claude-haiku-5-5` | Lookups don't need Opus |

---

### `compressor.py` — Context Compressor

Strips unnecessary context before it hits the model. Uses tiktoken for token counting when it's installed (`pip install tiktoken`), and falls back to a characters ÷ 4 estimate when it isn't.

Real numbers from production data:

| Call site | Avg input | Compressed | Savings |
|-----------|-----------|------------|---------|
| Conversation Summarization | 160,827 | 20,000 | 88% |
| Reply Suggestion | 125,077 | 0 | **BLOCKED** |
| Conversation Title | 91,816 | 2,000 | 98% |
| Notification Decision | 55,781 | 5,000 | 91% |
| Memory Consolidation | 25,041 | 3,000 | 88% |

**Strategies:**

| Strategy | Best for |
|----------|----------|
| `head_tail` | Title generation — keeps opening topic + recent turn |
| `notification` | Push decisions — keeps most recent context only |
| `memory_ops` | Filing/retrieval — strips personality sections |
| `reply_summary` | Summarization — 20% head + 80% tail |
| `truncate` | Everything else — hard cut at token limit |

Customise via YAML — no Python required:

```yaml
# compressor_config.yaml
call_sites:
  "My Title Generator":
    strategy: head_tail
  "My Reply Bot":
    blocked: true
  "My Memory Agent":
    strategy: memory_ops
    max_tokens: 3000
```

```python
compressor = CompressorNode.from_config("compressor_config.yaml")
```

---

### `es_layer.py` — Memory Layer

Four-store architecture. Every agent starts amnesiac. This one doesn't.

#### The four stores

**Episodic** — specific past events. Every routing decision, with quality scores and k-line activation. Gets smarter with every call.

**Semantic** — durable facts extracted from experience. `"This user prefers concise responses over detailed explanations"`. Survives long after the original episode is forgotten.

**Procedural** — skills and routines. `"always lead with the answer, details follow"`. The rule without the story.

**Epigenomic** — marks on the other three stores. Controls what gets recalled vs. suppressed. Not a store of memories — a gate on them.

#### The epigenomic layer

Inspired by histone modification in biology — the mechanism by which cells remember state without changing their DNA. Every document in every store carries epigenomic marks:

```
tier:           active | warm | backlog
phosphorylated: bool   — pending NREM consolidation
decay_rate:     float  — per-memory override
```

- `active` → surfaces in normal recall
- `warm` → accessible when queried directly, penalised in passive routing
- `backlog` → suppressed. "Haven't played viola in 15 years" — still there, just loses every competition

**Rich-gets-richer:** every access increments `activation_count` and resets the decay clock. Unused memories decay toward warm → backlog naturally. This is k-line reinforcement generalised across all memory types.

**Phosphorylation:** when the compressor truncates content, it flags the event `phosphorylated=True`. That's the signal for the NREM consolidation pass — extract semantic and procedural value before the episodic details are gone.

```python
from es_layer import ESMemoryLayer

es = ESMemoryLayer()

# Store a durable fact
es.store_semantic(
    "This user prefers concise bullet-point responses over prose",
    subject="user-123",
    confidence=0.95,
)

# Store a procedural rule
es.store_procedural(
    "lead-with-answer",
    "Always state the conclusion first, then supporting detail",
)

# Recall across all stores — merged by k-line score
results = es.recall_all("footwear preferences", top_k=5)

# Backlog an unused skill
es.set_tier(skill_id, "backlog")

# Check what's pending consolidation
pending = es.get_phosphorylated()
```

#### Decay rates by memory type

| Type | Half-life | Why |
|------|-----------|-----|
| Episodic | ~35 days | Specific events fade |
| Procedural | ~140 days | Skills decay without practice |
| Semantic | ~350 days | Facts outlast the events that taught them |

---

### `consolidator.py` — NREM Pass

Sleep-cycle-inspired consolidation. Episodic events get the `phosphorylated=True` marker when the compressor truncates them (biology metaphor for 'recently activated'). Without intervention, those details fade.

Two phases, one process:

1. **NREM pass** — extract semantic facts and procedural patterns from phosphorylated events, write them to their stores, clear the flag.
2. **Tier decay** — demote memories that haven't been activated within their type-specific threshold.

```bash
# Manual run
python3 consolidator.py [--batch-size 50] [--dry-run]

# Or on demand
curl -X POST http://localhost:8000/consolidate

# Cron (every hour)
0 * * * * cd /path/to/context-layer && .venv/bin/python3 consolidator.py
```

Uses `claude-haiku-5-5` for extraction, with thinking turned off since extraction is mechanical. That's the right cost/quality tradeoff for memory ops. The default batch size is 10 events.

---

### Pending Event Store — Redis

The `/route` → `/log` feedback loop stores events between calls. In a multi-agent environment (multiple agents, multiple uvicorn workers), an in-memory dict breaks — each process has its own copy.

Redis solves this with two atomic operations:
- `SETEX` — write event + 1-hour TTL in one call. No partial-write window.
- `GETDEL` — read and delete atomically. Two workers can't both process the same `/log`.

Set `REDIS_URL` to enable. Falls back gracefully to in-memory if unset (fine for local dev, not for production).

```bash
export REDIS_URL=redis://localhost:6379
```

---

### Filesystem + Shell Tools

Every `/complete` call gets access to four tools the agent can invoke natively:

| Tool | Purpose |
|------|---------|
| `read_file` | Read file contents at a path |
| `write_file` | Write content (creates parent dirs if needed) |
| `list_directory` | List entries at a path |
| `bash` | Run a shell command, 30-second timeout |

The tools run in a loop of up to 10 rounds. If the loop ends without a text answer, the proxy makes one last call with tools turned off, so the user still gets a summary of what happened. Failed tools come back flagged `is_error`, and `bash` reports the exit code, so the model knows it got an error rather than data.

`bash` runs with `cwd=~` and your full user permissions, and inherits your shell environment. That's a deliberate tradeoff for a personal tool on your own machine. Before anyone else uses it: run the tools in a sandbox, add a path and command allowlist, and require human approval for writes and shell commands. The support tools below show that allowlist pattern.

---

### `support_tools.py` + `support_mcp.py` — Support Tools (prototype)

Ticket and log tools for a support-engineering agent. The guardrails live in the module, not in a prompt, so every agent that uses the tools gets the same rules.

| Level | Tools | What happens |
|-------|-------|--------------|
| Auto | `get_ticket`, `search_past_tickets`, `search_api_logs` | Runs immediately. Read-only. |
| Human approves | `add_internal_note`, `draft_reply`, `change_priority` | Queued as a pending action in `support_pending.json`. Nothing is posted until a human approves. |
| Never | send reply, close ticket, delete ticket | Not tools at all. Asking for one is refused with the reason. |

Tickets are mock data, not a live Zendesk. Resolved tickets carry a short write-up (symptom, cause, fix), so the agent, and the people on the team, can learn from past fixes. `search_api_logs` reads a JSON-lines request log (`SUPPORT_LOG_PATH`).

Two front doors, one module:

```bash
# Any MCP client (e.g. Claude Code)
.mcp-venv/bin/python3 support_mcp.py

# Astrid, through the proxy. Off by default.
SUPPORT_TOOLS=1 uvicorn proxy:app --port 8000
```

Tests: `python3 tests/test_support_tools.py`

---

### `mcp_server.py` — Astrid over MCP

Exposes the proxy to Claude Code and other MCP clients: `chat`, `remember`, `recall`, `route`, `get_context` and `proxy_health`. Point it at the proxy with `REASONING_LAYER_URL`.

---

## Setup

### Environment variables

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
REDIS_URL=redis://localhost:6379
ES_HOST=http://localhost:9200
REASONING_LAYER_WORKSPACE=/path/to/agent-config   # optional — loads system_prompt.md
REASONING_LAYER_URL=http://localhost:8000          # MCP server target
SUPPORT_TOOLS=1                                    # optional: give Astrid the support tools
SUPPORT_LOG_PATH=/path/to/requests.log             # optional: log file for search_api_logs
```

### Docker Compose

```bash
docker compose up -d   # starts Elasticsearch on :9200 and Redis on :6379
```

### Running the proxy

```bash
# Development
uvicorn proxy:app --reload --port 8000

# Production — multiple workers are safe with Redis
uvicorn proxy:app --workers 4 --port 8000
```

---

## Wiring to your agent

```python
import requests

# Route a prompt — classify + suggest model, no model call
route = requests.post("http://localhost:8000/route", json={
    "prompt": "analyse the tradeoffs between these two approaches",
    "call_site": "main_agent"
}).json()

print(route["model"])        # claude-sonnet-5-5
print(route["task_type"])    # reasoning
print(route["tokens_saved"]) # tokens saved by compression

# Full inference — route + compress + call + log in one shot
response = requests.post("http://localhost:8000/complete", json={
    "messages": [{"role": "user", "content": "..."}],
    "call_site": "main_agent",
    "stream": False
}).json()

print(response["content"])
print(response["model"])
print(response["tokens_saved"])

# Explicit quality feedback — feeds the learning loop
requests.post("http://localhost:8000/feedback", json={
    "event_id": route["event_id"],
    "quality_ok": True
})
```

---

## Roadmap

- [x] Compressor node — tiktoken-accurate compression per call site
- [x] Classifier node — keyword heuristic task type detection
- [x] Router node — model selection with k-line ES override
- [x] Quality scorer — heuristic response quality (0.0–1.0)
- [x] Inference proxy — FastAPI `/complete` endpoint
- [x] Four-store memory — episodic, semantic, procedural, epigenomic
- [x] Epigenomic layer — tier gating, phosphorylation, per-type decay
- [x] Redis pending store — multi-agent safe, atomic SETEX/GETDEL
- [x] Adaptive thinking — auto-enabled for Opus and Sonnet
- [x] MCP server — Context Layer tools over MCP
- [x] NREM consolidation pass — episodic → semantic/procedural extraction via Haiku
- [x] Multi-label task classification — weight distribution instead of single label
- [x] Tier decay — demotes cold memories on every consolidation pass (schedule it with cron)
- [x] Claude 5.5 models, refusal fallback, per-request cost tracking
- [x] Support tools prototype — ticket and log tools with permission levels in code, over MCP
- [ ] Support tools on a real ticketing system (Zendesk), with write-ups generated automatically from resolved tickets
- [ ] Sandbox and allowlist for the filesystem and shell tools
- [ ] Multi-tenant memory — user_id/team_id scoping for team deployments
- [ ] GitHub Actions CI
- [ ] Postgres backend option

---

## Built with

- [Anthropic SDK](https://github.com/anthropics/anthropic-sdk-python) — Claude API
- [Elasticsearch](https://elastic.co) — semantic memory and k-line search
- [sentence-transformers](https://www.sbert.net/) — local embeddings, no API cost
- [Redis](https://redis.io) — multi-agent pending event store
- [FastAPI](https://fastapi.tiangolo.com) — inference proxy
- [MCP](https://modelcontextprotocol.io) — tools for any agent
- [tiktoken](https://github.com/openai/tiktoken) — token counting (optional)

---

*Built by Sarah Haddon.*
