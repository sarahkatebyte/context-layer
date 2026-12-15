"""Guardrail tests for support_tools. Runs under pytest or directly: python3 tests/test_support_tools.py"""

import json
import os
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["SUPPORT_PENDING_PATH"] = str(Path(_tmp) / "pending.json")
_log = Path(_tmp) / "beacon.log"
_log.write_text("\n".join(json.dumps(r) for r in [
    {"request_id": "req_aaa", "method": "GET", "path": "/v1/search?q=pricing", "user": "Alex Rivera", "status": 200},
    {"request_id": "req_bbb", "method": "GET", "path": "/v1/search?q=pricing", "user": "Jordan Lee", "status": 429},
    {"request_id": "req_ccc", "method": "GET", "path": "/v1/me", "user": "Jordan Lee", "status": 401},
]))
os.environ["SUPPORT_LOG_PATH"] = str(_log)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import support_tools as st  # noqa: E402


def refused(name, inputs):
    try:
        st.execute(name, inputs)
    except st.ToolRefused as e:
        return str(e)
    raise AssertionError(f"{name} should have been refused")


def test_auto_tools_read():
    assert "Acme Corp" in st.execute("get_ticket", {"ticket_id": "T-1001"})
    assert "Retry-After" in st.execute("search_past_tickets", {"query": "429"})
    assert "req_bbb" in st.execute("search_api_logs", {"status": 429})
    assert "1 matching" in st.execute("search_api_logs", {"request_id": "req_ccc"})


def test_never_actions_are_refused_by_name():
    for name in ("send_reply", "close_ticket", "delete_ticket"):
        assert "not allowed" in refused(name, {"ticket_id": "T-1001"})


def test_unknown_tool_and_bad_input_refused():
    assert "unknown tool" in refused("bash", {"command": "ls"})
    assert "no ticket" in refused("get_ticket", {"ticket_id": "T-9999"})
    assert "invalid priority" in refused("change_priority", {"ticket_id": "T-1001", "priority": "ASAP"})


def test_approval_actions_queue_instead_of_acting():
    out = st.execute("draft_reply", {"ticket_id": "T-1001", "reply": "Please honor Retry-After."})
    assert "Nothing was posted" in out
    st.execute("change_priority", {"ticket_id": "t-1002", "priority": "high"})
    pending = st.pending_actions()
    assert [p["action"] for p in pending] == ["draft_reply", "change_priority"]
    assert all(p["status"] == "awaiting_human_approval" for p in pending)
    assert st.TICKETS["T-1002"]["priority"] == "normal"  # unchanged until a human approves


if __name__ == "__main__":
    for fn in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        fn()
        print("ok ", fn.__name__)
