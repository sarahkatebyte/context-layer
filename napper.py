"""
Polyphasic sleep system for Astrid.

Three tiers based on inactivity duration:
  Micro (< 2hr):  dense working-state snapshot written after every turn
  Short (2-8hr):  micro nap is stale but still injected with age warning
  Core  (8hr+):   NREM consolidation + journal entry written by the watcher

The watcher runs every 15 min in the background.
context_builder.load_nap_context() injects nap.md into every system prompt.
"""

import asyncio
import logging
import time
from pathlib import Path

log = logging.getLogger("napper")

_ASTRID_DIR = Path.home() / ".astrid"
NAP_PATH    = _ASTRID_DIR / "nap.md"
ACTIVE_PATH = _ASTRID_DIR / "last_active"
JOURNAL_DIR = _ASTRID_DIR / "journal"

MICRO_SECS = 2 * 3600   # 2 hours
SHORT_SECS = 8 * 3600   # 8 hours
CHECK_SECS = 900         # watcher polls every 15 minutes


# ---------------------------------------------------------------------------
# Activity tracking
# ---------------------------------------------------------------------------

def touch_active() -> None:
    ACTIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_PATH.write_text(str(time.time()))


def elapsed_since_active() -> float:
    try:
        return time.time() - float(ACTIVE_PATH.read_text())
    except Exception:
        return float("inf")


def nap_age() -> float:
    try:
        return time.time() - NAP_PATH.stat().st_mtime
    except Exception:
        return float("inf")


# ---------------------------------------------------------------------------
# Nap context injection
# ---------------------------------------------------------------------------

def load_nap_context() -> str:
    """
    Return nap context for injection into the system prompt.
    Empty string if nap is missing or older than 8 hours.
    """
    age = nap_age()
    if age > SHORT_SECS:
        return ""
    try:
        content = NAP_PATH.read_text().strip()
        if not content:
            return ""
        if age < 3600:
            freshness = f"{age / 60:.0f}min ago"
        else:
            freshness = f"{age / 3600:.1f}hr ago - you may be picking up after a break"
        return f"\n\n---\n## Working State ({freshness})\n{content}\n---"
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Micro nap — runs after every /complete turn
# ---------------------------------------------------------------------------

_NAP_MIN_INTERVAL = 600   # don't write a new nap more than once per 10 minutes
_NAP_MIN_TURNS    = 5     # don't bother if fewer than 5 messages in the conversation


async def write_micro_nap(messages: list[dict], api_client) -> None:
    """
    Background task. Calls Haiku to compress recent conversation into a
    working-state snapshot and writes it to nap.md.
    Rate-limited: skips if last nap was < 10 min ago or conversation < 5 turns.
    """
    if len(messages) < _NAP_MIN_TURNS:
        return
    if nap_age() < _NAP_MIN_INTERVAL:
        return
    try:
        # Extract only text-content messages for the snapshot
        text_msgs = [
            f"{m['role'].upper()}: {str(m.get('content', ''))[:400]}"
            for m in messages[-12:]
            if isinstance(m.get("content"), str)
        ]
        if not text_msgs:
            return

        convo = "\n".join(text_msgs)
        prompt = (
            f"Conversation:\n{convo}\n\n"
            "Write a 150-word working-state snapshot. Cover: current task, "
            "open threads, key decisions, what comes next. "
            "Specific and dense. No headers, no preamble."
        )
        response = await api_client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=300,
            # Haiku 5.5 thinks by default and thinking counts toward max_tokens;
            # a 150-word snapshot doesn't need it.
            thinking={"type": "disabled"},
            messages=[{"role": "user", "content": prompt}],
        )
        snapshot = next((b.text for b in response.content if b.type == "text"), "")
        if snapshot:
            ts = time.strftime("%Y-%m-%d %H:%M")
            NAP_PATH.parent.mkdir(parents=True, exist_ok=True)
            NAP_PATH.write_text(f"_Written {ts}_\n\n{snapshot}\n")
            log.debug("micro nap written")
    except Exception as e:
        log.warning("micro nap failed: %s", e)


# ---------------------------------------------------------------------------
# Core sleep — triggered by the inactivity watcher after 8hr gap
# ---------------------------------------------------------------------------

async def run_core_sleep(api_client, consolidator=None) -> None:
    """
    Full sleep cycle:
    1. Run NREM consolidation (if ES available)
    2. Write a journal entry
    3. Update nap.md to reflect the completed sleep
    """
    try:
        ts       = time.strftime("%Y-%m-%d %H:%M")
        date_str = time.strftime("%Y-%m-%d")

        if consolidator:
            await consolidator.run()
            log.info("core sleep: NREM consolidation complete")

        journal_path = JOURNAL_DIR / f"{date_str}-core-sleep.md"
        JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
        if not journal_path.exists():
            journal_path.write_text(
                f"# Core Sleep — {ts}\n\n"
                "Automatic consolidation pass completed. "
                "Phosphorylated episodic events have been processed into semantic memory.\n"
            )

        NAP_PATH.write_text(
            f"_Core sleep completed at {ts}. Consolidation ran. Fresh start._\n"
        )
        log.info("core sleep complete")
    except Exception as e:
        log.warning("core sleep failed: %s", e)


# ---------------------------------------------------------------------------
# Inactivity watcher — background loop started at proxy startup
# ---------------------------------------------------------------------------

async def inactivity_watcher(api_client, consolidator=None) -> None:
    """
    Polls every 15 minutes. Triggers core sleep when inactive 8hr+
    and the nap file hasn't been updated since the gap started.
    """
    while True:
        await asyncio.sleep(CHECK_SECS)
        try:
            elapsed = elapsed_since_active()
            if elapsed < SHORT_SECS:
                continue  # not long enough for core sleep yet

            age = nap_age()
            if age < elapsed:
                continue  # already handled this inactivity window

            log.info("triggering core sleep (%.1fhr inactive)", elapsed / 3600)
            await run_core_sleep(api_client, consolidator)
        except Exception as e:
            log.warning("watcher tick error: %s", e)
