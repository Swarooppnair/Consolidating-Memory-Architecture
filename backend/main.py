from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.chat import handle_chat
from backend.consolidation import consolidate, list_facts
from backend.forgetting import (
    suppress_episode,
    unsuppress_episode,
    suppress_fact,
    unsuppress_fact,
)
from backend.memory import store


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.load()
    yield


app = FastAPI(title="CMA", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
async def chat(request: ChatRequest):
    response = await handle_chat(request.message)
    return {"response": response}


@app.get("/episodes")
async def list_episodes():
    return store.list_episodes()


@app.get("/search")
async def search_episodes(q: str, top_k: int = 5):
    results = await store.search(q, top_k=top_k)
    return results


@app.post("/consolidate")
async def trigger_consolidation(batch_size: int = 20):
    new_facts = await consolidate(batch_size=batch_size)
    return {"new_facts": new_facts, "count": len(new_facts)}


@app.get("/facts")
async def get_facts():
    return list_facts()


@app.delete("/episodes/{episode_id}")
async def delete_episode(episode_id: str):
    if suppress_episode(episode_id):
        return {"status": "suppressed", "id": episode_id}
    return {"status": "not_found", "id": episode_id}


@app.post("/episodes/{episode_id}/restore")
async def restore_episode(episode_id: str):
    if unsuppress_episode(episode_id):
        return {"status": "restored", "id": episode_id}
    return {"status": "not_found", "id": episode_id}


@app.delete("/facts/{fact_id}")
async def delete_fact(fact_id: str):
    if suppress_fact(fact_id):
        return {"status": "suppressed", "id": fact_id}
    return {"status": "not_found", "id": fact_id}


@app.post("/facts/{fact_id}/restore")
async def restore_fact(fact_id: str):
    if unsuppress_fact(fact_id):
        return {"status": "restored", "id": fact_id}
    return {"status": "not_found", "id": fact_id}
