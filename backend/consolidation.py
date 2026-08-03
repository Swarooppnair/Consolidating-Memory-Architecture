import json
import sqlite3
import uuid
from datetime import datetime, timezone

from backend.config import FACTS_DB_PATH, CONSOLIDATION_BATCH_SIZE
from backend import ollama_client
from backend.memory import store

EXTRACTION_PROMPT = """\
You are a memory consolidation system. Given a sequence of conversation turns, \
extract durable facts about the user that would be useful to remember across \
future conversations.

Rules:
- Extract only facts that are likely to remain true over time (name, preferences, \
occupation, relationships, goals, etc).
- Do NOT extract transient details (what the user asked in a single turn, \
pleasantries, or the assistant's own statements).
- Each fact should be a single, self-contained sentence.
- If no durable facts can be extracted, return an empty list.
- Return ONLY valid JSON, no markdown fencing, no explanation.

Output format:
[
  {{"fact": "The user's name is ...", "category": "identity"}},
  {{"fact": "The user prefers ...", "category": "preference"}}
]

Valid categories: identity, preference, occupation, relationship, goal, skill, other

Conversation turns:
{episodes_block}

Extract durable facts as JSON:"""


def _init_db():
    conn = sqlite3.connect(str(FACTS_DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS facts (
            id TEXT PRIMARY KEY,
            fact TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'other',
            source_episode_ids TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            suppressed INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.commit()
    return conn


def _get_db():
    return sqlite3.connect(str(FACTS_DB_PATH))


def _format_episodes_for_prompt(episodes: list[dict]) -> str:
    lines = []
    for ep in episodes:
        ts = ep["timestamp"][:19]
        lines.append(f"[{ts}] {ep['role']}: {ep['content']}")
    return "\n".join(lines)


def _parse_facts_response(raw: str) -> list[dict]:
    """Best-effort extraction of JSON from the LLM response.

    The model sometimes wraps its output in markdown code fences
    or adds trailing commentary — strip that before parsing.
    """
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        return []

    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []


async def consolidate(batch_size: int = CONSOLIDATION_BATCH_SIZE) -> list[dict]:
    """Pull recent episodes, extract durable facts, store in SQLite.

    Returns the list of newly created facts.
    """
    all_episodes = store.list_episodes()
    if not all_episodes:
        return []

    # list_episodes returns newest-first; take the most recent batch
    batch = all_episodes[:batch_size]
    # Reverse to chronological order for the LLM prompt
    batch = list(reversed(batch))

    episodes_block = _format_episodes_for_prompt(batch)
    prompt = EXTRACTION_PROMPT.format(episodes_block=episodes_block)

    raw_response = await ollama_client.generate(prompt)
    extracted = _parse_facts_response(raw_response)

    if not extracted:
        return []

    source_ids = [ep["id"] for ep in batch]
    conn = _get_db()
    new_facts = []

    for item in extracted:
        fact_text = item.get("fact", "").strip()
        category = item.get("category", "other").strip().lower()
        if not fact_text:
            continue

        fact = {
            "id": str(uuid.uuid4()),
            "fact": fact_text,
            "category": category,
            "source_episode_ids": json.dumps(source_ids),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "suppressed": 0,
        }

        conn.execute(
            "INSERT INTO facts (id, fact, category, source_episode_ids, created_at, suppressed) "
            "VALUES (:id, :fact, :category, :source_episode_ids, :created_at, :suppressed)",
            fact,
        )
        new_facts.append(fact)

    conn.commit()
    conn.close()
    return new_facts


def list_facts(include_suppressed: bool = False) -> list[dict]:
    conn = _get_db()
    conn.row_factory = sqlite3.Row
    query = "SELECT * FROM facts"
    if not include_suppressed:
        query += " WHERE suppressed = 0"
    query += " ORDER BY created_at DESC"
    rows = conn.execute(query).fetchall()
    conn.close()
    return [dict(row) for row in rows]


# Initialize the database on module import
_init_db()
