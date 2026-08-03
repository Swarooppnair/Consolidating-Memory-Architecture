"""
Test script for CMA backend.

Equivalent curl commands:

    # Send a chat message
    curl -X POST http://localhost:8000/chat \
         -H "Content-Type: application/json" \
         -d '{"message": "My name is Swaroop and I study computer science."}'

    # List all episodes
    curl http://localhost:8000/episodes

    # Search episodes
    curl "http://localhost:8000/search?q=name"

Start the server first:
    cd cma
    uvicorn backend.main:app --reload
"""

import httpx
import time

BASE = "http://localhost:8000"


def chat(message: str) -> str:
    r = httpx.post(f"{BASE}/chat", json={"message": message}, timeout=120.0)
    r.raise_for_status()
    data = r.json()
    print(f"User: {message}")
    print(f"Assistant: {data['response']}\n")
    return data["response"]


def list_episodes():
    r = httpx.get(f"{BASE}/episodes", timeout=10.0)
    r.raise_for_status()
    episodes = r.json()
    print(f"--- {len(episodes)} episodes ---")
    for ep in episodes:
        ts = ep["timestamp"][:19]
        print(f"  [{ts}] {ep['role']}: {ep['content'][:80]}")
    print()


def search(query: str):
    r = httpx.get(f"{BASE}/search", params={"q": query}, timeout=120.0)
    r.raise_for_status()
    results = r.json()
    print(f"--- Search results for '{query}' ---")
    for ep in results:
        ts = ep["timestamp"][:19]
        print(f"  [{ts}] {ep['role']}: {ep['content'][:80]}")
    print()


if __name__ == "__main__":
    print("=== CMA Backend Test ===\n")

    chat("My name is Swaroop and I study computer science at university.")
    time.sleep(1)

    chat("I'm particularly interested in memory systems for AI agents.")
    time.sleep(1)

    chat("What's my name and what do I study?")

    print("\n=== Listing all episodes ===\n")
    list_episodes()

    print("=== Searching for 'computer science' ===\n")
    search("computer science")

    print("=== Searching for 'memory' ===\n")
    search("memory")

    print("Done.")
