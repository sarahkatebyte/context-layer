"""
Context Layer - Support Tools (prototype)
-----------------------------------------
Ticket and log tools for a support-engineering agent, with the guardrails
enforced here in code, not in a prompt. Any front door can use them:
support_mcp.py (MCP server) and proxy.py (Astrid, behind SUPPORT_TOOLS=1).

Permission levels (decided 2026-12-14):
  auto     - runs immediately:            get_ticket, search_past_tickets, search_api_logs
  approval - queued as a pending action
             for a human to approve:      add_internal_note, draft_reply, change_priority
  never    - not tools at all:            send reply, close ticket, delete ticket

Tickets are mock data (no real Zendesk). Resolved tickets carry a short
write-up (symptom, cause, fix) so the agent, and the people on the team,
can learn from past fixes.
"""

import json
import os
import time
import uuid
from pathlib import Path

_HERE = Path(__file__).resolve().parent

BEACON_LOG = Path(os.environ.get(
    "SUPPORT_LOG_PATH",
    Path.home() / "Downloads" / "glean_api_bootcamp" / "beacon.log",
))
PENDING_PATH = Path(os.environ.get("SUPPORT_PENDING_PATH", _HERE / "support_pending.json"))

# Actions that are deliberately not tools. Asking for one is refused by name,
# so the agent (and the log) can tell "not allowed" apart from "typo".
NEVER = {
    "send_reply": "Replies reach the customer and can't be unsent. A human sends them.",
    "close_ticket": "Closing notifies the customer. A human closes tickets.",
    "delete_ticket": "Deleting loses ticket history and can't be undone.",
}

TICKETS = {
    "T-1001": {
        "id": "T-1001", "status": "open", "priority": "high",
        "customer": "Acme Corp",
        "subject": "Nightly job failing with 429s, worse since we added retries",
        "body": "Our nightly job runs a bunch of searches in a loop. Some fail with 429. "
                "We added retries and now it's even worse. Token: shared across 3 scripts.",
    },
    "T-1002": {
        "id": "T-1002", "status": "open", "priority": "normal",
        "customer": "Northwind",
        "subject": "Uploaded doc not showing up in search",
        "body": "We push docs from our wiki. The upload returns 201 but searching right "
                "after finds nothing.",
    },
    "T-0901": {
        "id": "T-0901", "status": "resolved", "priority": "high",
        "customer": "Globex",
        "subject": "Search returning 429 during batch sync",
        "body": "Batch sync script hitting 429s every night.",
        "writeup": "Symptom: 429s in a tight loop. Cause: 5 requests per 10 s per token, "
                   "and immediate retries kept the window full. Fix: honor Retry-After, "
                   "back off exponentially, pace at one request every 2 s.",
    },
    "T-0902": {
        "id": "T-0902", "status": "resolved", "priority": "normal",
        "customer": "Initech",
        "subject": "401 on every call after a config change",
        "body": "Every request returns 401 since we moved the token into a new config file.",
        "writeup": "Symptom: 401 invalid_auth_scheme. Cause: header sent as the bare token "
                   "without the 'Bearer ' prefix; the token itself was valid. Fix: send "
                   "'Authorization: Bearer <token>'.",
    },
    "T-0903": {
        "id": "T-0903", "status": "resolved", "priority": "normal",
        "customer": "Umbrella",
        "subject": "Recent Slack messages missing from search",
        "body": "Stuff posted in Slack this week isn't searchable. Older Slack content is.",
        "writeup": "Symptom: only new Slack content missing. Cause: Slack connector in error "
                   "state, last_error '401 from Slack: token revoked'. Fix: an admin "
                   "re-authorizes the Slack connector; content backfills on next sync.",
    },
    "T-0904": {
        "id": "T-0904", "status": "resolved", "priority": "low",
        "customer": "Hooli",
        "subject": "New doc missing from search right after upload",
        "body": "Doc upload succeeded but search didn't find it.",
        "writeup": "Symptom: 201 Created, then not in search. Cause: indexing delay; "
                   "index_status was 'pending' for about 45 s. Fix: wait or poll "
                   "index_status before searching. Not a bug.",
    },
}

LEVELS = {
    "get_ticket": "auto",
    "search_past_tickets": "auto",
    "search_api_logs": "auto",
    "add_internal_note": "approval",
    "draft_reply": "approval",
    "change_priority": "approval",
}

# Tool definitions in the Anthropic tool format (MCP uses the same JSON Schema).
TOOL_DEFS = [
    {
        "name": "get_ticket",
        "description": "Read one support ticket by id, e.g. T-1001. Read-only.",
        "input_schema": {"type": "object",
                         "properties": {"ticket_id": {"type": "string"}},
                         "required": ["ticket_id"]},
    },
    {
        "name": "search_past_tickets",
        "description": "Search resolved tickets and their write-ups (symptom, cause, fix) "
                       "for a keyword such as '429' or 'Slack'. Read-only.",
        "input_schema": {"type": "object",
                         "properties": {"query": {"type": "string"}},
                         "required": ["query"]},
    },
    {
        "name": "search_api_logs",
        "description": "Search the API request log. Filter by request_id, user, status code "
                       "or path substring. Returns at most 20 matching lines, newest last. "
                       "Read-only.",
        "input_schema": {"type": "object",
                         "properties": {
                             "request_id": {"type": "string"},
                             "user": {"type": "string"},
                             "status": {"type": "integer"},
                             "path": {"type": "string"},
                         }},
    },
    {
        "name": "add_internal_note",
        "description": "Propose an internal note on a ticket. Needs human approval: it is "
                       "queued as a pending action, not posted.",
        "input_schema": {"type": "object",
                         "properties": {"ticket_id": {"type": "string"},
                                        "note": {"type": "string"}},
                         "required": ["ticket_id", "note"]},
    },
    {
        "name": "draft_reply",
        "description": "Draft a customer reply. Needs human approval: it is queued as a "
                       "pending draft. The agent can never send replies itself.",
        "input_schema": {"type": "object",
                         "properties": {"ticket_id": {"type": "string"},
                                        "reply": {"type": "string"}},
                         "required": ["ticket_id", "reply"]},
    },
    {
        "name": "change_priority",
        "description": "Propose a priority change (low, normal, high, urgent). Needs human "
                       "approval: it is queued as a pending action.",
        "input_schema": {"type": "object",
                         "properties": {"ticket_id": {"type": "string"},
                                        "priority": {"type": "string",
                                                     "enum": ["low", "normal", "high", "urgent"]}},
                         "required": ["ticket_id", "priority"]},
    },
]

TOOL_NAMES = {t["name"] for t in TOOL_DEFS}


class ToolRefused(Exception):
    """Raised when a call is outside the allowlist or its inputs are invalid."""


def _ticket(ticket_id: str) -> dict:
    t = TICKETS.get((ticket_id or "").strip().upper())
    if not t:
        raise ToolRefused(f"no ticket {ticket_id!r}")
    return t


def _load_pending() -> list:
    if PENDING_PATH.exists():
        return json.loads(PENDING_PATH.read_text())
    return []


def _queue(action: str, ticket_id: str, payload: dict) -> str:
    _ticket(ticket_id)  # refuse unknown tickets before queueing
    pending = _load_pending()
    item = {
        "id": "pa_" + uuid.uuid4().hex[:8],
        "action": action,
        "ticket_id": ticket_id.upper(),
        "payload": payload,
        "status": "awaiting_human_approval",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    pending.append(item)
    PENDING_PATH.write_text(json.dumps(pending, indent=2))
    return (f"Queued {action} on {item['ticket_id']} as pending action {item['id']}. "
            f"Nothing was posted. A human must approve it.")


def _search_logs(inputs: dict) -> str:
    if not BEACON_LOG.exists():
        raise ToolRefused(f"log file not found: {BEACON_LOG}")
    rid = inputs.get("request_id")
    user = (inputs.get("user") or "").lower()
    status = inputs.get("status")
    path = inputs.get("path")
    hits = []
    for line in BEACON_LOG.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rid and rec.get("request_id") != rid:
            continue
        if user and user not in str(rec.get("user", "")).lower():
            continue
        if status is not None and rec.get("status") != status:
            continue
        if path and path not in str(rec.get("path", "")):
            continue
        hits.append(line)
    if not hits:
        return "No matching log lines."
    return f"{len(hits)} matching lines (showing last {min(len(hits), 20)}):\n" + "\n".join(hits[-20:])


def execute(name: str, inputs: dict) -> str:
    """Run one support tool. Raises ToolRefused for anything outside the allowlist."""
    if name in NEVER:
        raise ToolRefused(f"{name} is not allowed for agents. {NEVER[name]}")
    if name not in TOOL_NAMES:
        raise ToolRefused(f"unknown tool {name!r}; allowed: {sorted(TOOL_NAMES)}")
    inputs = inputs or {}

    if name == "get_ticket":
        return json.dumps(_ticket(inputs.get("ticket_id")), indent=2)
    if name == "search_past_tickets":
        q = (inputs.get("query") or "").lower()
        if not q:
            raise ToolRefused("query is required")
        found = [
            {k: t[k] for k in ("id", "subject", "writeup")}
            for t in TICKETS.values()
            if t["status"] == "resolved"
            and q in (t["subject"] + " " + t["body"] + " " + t.get("writeup", "")).lower()
        ]
        return json.dumps(found, indent=2) if found else f"No past tickets match {q!r}."
    if name == "search_api_logs":
        return _search_logs(inputs)
    if name == "add_internal_note":
        return _queue("add_internal_note", inputs.get("ticket_id", ""), {"note": inputs.get("note", "")})
    if name == "draft_reply":
        return _queue("draft_reply", inputs.get("ticket_id", ""), {"reply": inputs.get("reply", "")})
    if name == "change_priority":
        prio = inputs.get("priority")
        if prio not in ("low", "normal", "high", "urgent"):
            raise ToolRefused(f"invalid priority {prio!r}")
        return _queue("change_priority", inputs.get("ticket_id", ""), {"priority": prio})
    raise ToolRefused(f"no handler for {name!r}")  # unreachable if LEVELS and TOOL_DEFS agree


def pending_actions() -> list:
    """What a human reviewer sees: everything the agent proposed, waiting for approval."""
    return _load_pending()
