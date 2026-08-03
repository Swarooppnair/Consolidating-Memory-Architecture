import httpx
from backend.config import OLLAMA_BASE_URL, CHAT_MODEL, EMBED_MODEL

_client = httpx.AsyncClient(base_url=OLLAMA_BASE_URL, timeout=120.0)


async def generate(prompt: str, system: str | None = None) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = await _client.post(
        "/api/chat",
        json={"model": CHAT_MODEL, "messages": messages, "stream": False},
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


async def embed(text: str) -> list[float]:
    response = await _client.post(
        "/api/embed",
        json={"model": EMBED_MODEL, "input": text},
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]
