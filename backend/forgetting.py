import sqlite3

from backend.config import FACTS_DB_PATH
from backend.memory import store


def suppress_episode(episode_id: str) -> bool:
    for ep in store.episodes:
        if ep["id"] == episode_id:
            ep["suppressed"] = True
            store._rebuild_bm25()
            store.save()
            return True
    return False


def unsuppress_episode(episode_id: str) -> bool:
    for ep in store.episodes:
        if ep["id"] == episode_id:
            ep["suppressed"] = False
            store._rebuild_bm25()
            store.save()
            return True
    return False


def suppress_fact(fact_id: str) -> bool:
    conn = sqlite3.connect(str(FACTS_DB_PATH))
    cursor = conn.execute(
        "UPDATE facts SET suppressed = 1 WHERE id = ? AND suppressed = 0",
        (fact_id,),
    )
    conn.commit()
    changed = cursor.rowcount > 0
    conn.close()
    return changed


def unsuppress_fact(fact_id: str) -> bool:
    conn = sqlite3.connect(str(FACTS_DB_PATH))
    cursor = conn.execute(
        "UPDATE facts SET suppressed = 0 WHERE id = ? AND suppressed = 1",
        (fact_id,),
    )
    conn.commit()
    changed = cursor.rowcount > 0
    conn.close()
    return changed
